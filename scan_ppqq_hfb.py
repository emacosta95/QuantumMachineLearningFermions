"""Scan intrinsic HFB and maximum Gaussian overlap for a PP+QQ interaction.

Run from the QuantumMachineLearningFermions checkout with the schematic
interaction loader and intrinsic J² helper, or pass its path as --repository.
See --help for the model and optimizer settings. The NPZ can be loaded with
np.load(path, allow_pickle=False). All per-point arrays share the `chi` axis.
The saved tensors reconstruct H(chi) as (h_one_body, v_pp + chi * v_qq).
Rebuild a vacuum as HFBState(hfb_U[i], hfb_V[i]) or with gaussian_U/V.
Each vacuum includes the mean, second moment and variance of the valence
particle numbers, in neutron, proton order.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, help="New output NPZ path")
    parser.add_argument("--shell", choices=("sd", "p"), default="sd")
    parser.add_argument("--neutrons", type=int, default=2, help="Valence neutrons")
    parser.add_argument("--protons", type=int, default=2, help="Valence protons")
    parser.add_argument("--chi-min", type=float, default=0.0)
    parser.add_argument("--chi-max", type=float, default=2.0)
    parser.add_argument("--chi-points", type=int, default=11, help="Inclusive grid size")
    parser.add_argument("--chi-values", type=float, nargs="+", help="Explicit chi values")
    parser.add_argument("--pairing-strength", type=float, default=1.0, help="PP multiplier")
    parser.add_argument("--pairing-file", type=Path,
                        help="Coupled PP table, defaults to data/pp.<shell> if present")
    gaussian = parser.add_mutually_exclusive_group()
    gaussian.add_argument("--gaussian", dest="gaussian", action="store_true", default=True)
    gaussian.add_argument("--no-gaussian", dest="gaussian", action="store_false")
    parser.add_argument("--real-bogoliubov", action="store_true", help="Restrict both fits to real parameters")
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--hfb-starts", type=int, default=4)
    parser.add_argument("--hfb-maxiter", type=int, default=350)
    parser.add_argument("--hfb-tolerance", type=float, default=1e-8)
    parser.add_argument("--hfb-gradient-tolerance", type=float, default=1e-3)
    parser.add_argument("--hfb-step-size", type=float, default=0.05)
    parser.add_argument("--hfb-momentum", type=float, default=0.3)
    parser.add_argument("--hfb-constraint-iterations", type=int, default=12)
    parser.add_argument("--gaussian-starts", type=int, default=4,
                        help="Starts per family, including an HFB-derived seed when available")
    parser.add_argument("--gaussian-maxiter", type=int, default=300)
    parser.add_argument("--gaussian-gradient-tolerance", type=float, default=2e-6)
    args = parser.parse_args()

    if args.chi_values is None:
        if args.chi_points < 1 or args.chi_max < args.chi_min:
            parser.error("Require a positive grid size and chi-max >= chi-min")
        if not np.isfinite([args.chi_min, args.chi_max]).all():
            parser.error("Chi bounds must be finite")
        args.chi_values = np.linspace(args.chi_min, args.chi_max, args.chi_points).tolist()
    if not np.isfinite(args.chi_values).all() or len(set(args.chi_values)) != len(args.chi_values):
        parser.error("Chi values must be finite and distinct")
    if args.seed < 0 or not np.isfinite(args.pairing_strength):
        parser.error("Require a nonnegative seed and finite pairing strength")
    capacity = {"p": 6, "sd": 12}[args.shell]
    if not all(0 <= count <= capacity for count in (args.neutrons, args.protons)):
        parser.error(f"Each valence count must be between 0 and {capacity}")
    if (args.neutrons + args.protons) % 2:
        parser.error("The unblocked HFB solver requires even total valence number")
    return args


def load_pairing_table(workflow, path, space):
    """Use the repository's coupled-table decoder in the common mode order."""
    table_space = type(space)(str(path))
    if set(table_space.state_encoding) != set(space.state_encoding):
        raise ValueError(f"{path} does not match the selected shell")
    namespace = dict(vars(workflow), trange=range)
    workflow._legacy_definitions(
        "cg_utils.py",
        ["CG", "ClebschGordan", "SelectCG", "CreateInitialCGList", "CalcInitialValues", "DivCalc", "CgJM"],
        namespace,
    )
    workflow._legacy_definitions(
        "nuclear_physics_utils.py",
        ["krond", "scattering_matrix_reader", "compute_nuclear_twobody_matrix"],
        namespace,
    )
    channels, values = namespace["scattering_matrix_reader"](str(path))
    return namespace["compute_nuclear_twobody_matrix"](space, channels, values)


def load_model(workflow, args, repository):
    base = {"p": "cki", "sd": "usdb"}[args.shell]
    qq, eps, space, mean_field_path = workflow.load_nuclear_interaction(
        base, repository_root=repository, quadrupole_strength=1.0,
    )
    qq_path = repository / "data" / f"qq.{args.shell}"
    pairing_path = args.pairing_file or repository / "data" / f"pp.{args.shell}"
    if args.pairing_file is not None or pairing_path.is_file():
        pp = load_pairing_table(workflow, pairing_path, space)
        pairing_source = str(pairing_path.resolve())
    else:
        pp, _, pp_space, _ = workflow.load_nuclear_interaction(
            base, repository_root=repository, pairing_strength=1.0,
        )
        if tuple(pp_space.state_encoding) != tuple(space.state_encoding):
            raise RuntimeError("PP and QQ use different mode ordering")
        pairing_source = "generated J=0, T=1 monopole pairing in nuclear_workflow"
    pp = {key: args.pairing_strength * value for key, value in pp.items()}
    return pp, qq, np.asarray(eps), space, {
        "mean_field_source": str(mean_field_path),
        "pairing_source": pairing_source,
        "quadrupole_source": str(qq_path),
        "two_body_mass_scaling": False,
    }


def save_checkpoint(path, model, records):
    arrays = {key: np.asarray([row[key] for row in records]) for key in records[0]}
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, **model, **arrays)
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def particle_number_moments(U, V, neutron_modes):
    """Return mean, second moment and variance in valence (N, Z) order."""
    proton_modes = np.setdiff1d(np.arange(len(U)), neutron_modes)
    means = np.empty(2)
    variances = np.empty(2)
    for i, modes in enumerate((neutron_modes, proton_modes)):
        u_species = U[modes]
        v_species = V[modes]
        means[i] = np.vdot(v_species, v_species).real
        # The centered species number operator acting on the vacuum creates
        # two quasiparticles. Its squared norm is the number variance.
        pair_creation = u_species.conj().T @ v_species.conj()
        antisymmetric = pair_creation - pair_creation.T
        variances[i] = 0.5 * np.vdot(antisymmetric, antisymmetric).real
    return means, means**2 + variances, variances


def record_vacuum(prefix, state, generators, neutron_modes, occupations, ground_state):
    from angular_momentum import hfb_j_squared

    canonical_error = state.canonical_error()
    if not np.isfinite(canonical_error) or canonical_error > 1e-7:
        raise RuntimeError(f"{prefix} vacuum violates canonical relations: {canonical_error}")
    means, second_moments, variances = particle_number_moments(state.U, state.V, neutron_modes)
    try:
        amplitudes = state.stable_normalized_occupation_amplitudes(occupations)
    except AssertionError:
        # PFAPACK can reject roundoff in a nearly singular particle chart.
        # The repository's reference chart explicitly enforces skew symmetry.
        amplitudes = state._reference_chart_amplitudes(occupations)
    return {
        f"{prefix}_U": state.U,
        f"{prefix}_V": state.V,
        f"{prefix}_j2": hfb_j_squared(state, generators),
        f"{prefix}_numbers_N_Z": means,
        f"{prefix}_numbers_squared_N_Z": second_moments,
        f"{prefix}_number_variances_N_Z": variances,
        f"{prefix}_fidelity": abs(np.vdot(ground_state, amplitudes)) ** 2,
        f"{prefix}_pairing_norm": np.linalg.norm(state.kappa),
        f"{prefix}_canonical_error": canonical_error,
    }


def gaussian_initial_conditions(exact, exact_state, vacuum, real_parameters):
    """Use a converged or best-found energy vacuum as an overlap-search seed."""
    from gaussian_fidelity import GaussianFidelityObjective

    if np.linalg.cond(vacuum.U) < 1e5:
        objective = GaussianFidelityObjective(exact, exact_state, real_parameters=real_parameters)
        try:
            return {"initial_bogoliubov_parameters": objective.pack(vacuum.thouless_matrix)}
        except ValueError:
            pass
    try:
        return {"initial_hartree_fock_orbitals": vacuum.slater_orbitals}
    except ValueError:
        return {}


def run_scan(args):
    repository = args.repository.resolve()
    library = repository / "src" / "NSMFermions"
    if not (library / "nuclear_workflow.py").is_file():
        raise ValueError("Pass --repository pointing to QuantumMachineLearningFermions")
    sys.path.insert(0, str(library))

    import nuclear_workflow as workflow
    if "pairing_strength" not in inspect.signature(workflow.load_nuclear_interaction).parameters:
        raise ValueError("Use the project checkout with the schematic PP+QQ interaction loader")

    from angular_momentum import single_particle_angular_momentum
    from fermionic_antiflatness import fermionic_antiflatness
    from gaussian_fidelity import maximize_best_gaussian_fidelity
    from hfb import HFBHamiltonian, solve_hfb
    from number_projection import exact_ground_state

    targets = (args.neutrons, args.protons)
    output = args.output or Path("results") / f"ppqq_{args.shell}_n{targets[0]}_z{targets[1]}.npz"
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new --output path. Already exists: {output}")

    pp, qq, eps, space, sources = load_model(workflow, args, repository)
    encoding = np.asarray(space.state_encoding)
    # Repository convention: the first block is protons (tz=+1/2).
    neutron_modes = np.flatnonzero(encoding[:, -1] == -0.5)
    generators = single_particle_angular_momentum(encoding)
    h_one_body = np.diag(eps)
    v_pp = HFBHamiltonian(h_one_body, pp).v.real.copy()
    v_qq = HFBHamiltonian(np.zeros_like(h_one_body), qq).v.real.copy()

    symmetry = [space.total_M_zero]
    exact = workflow.build_fermionic_hamiltonian(pp, eps, targets, symmetries=symmetry)
    exact_qq = workflow.build_fermionic_hamiltonian(qq, np.zeros_like(eps), targets, symmetries=symmetry)
    occupations = tuple(exact.occupations)
    if not occupations or occupations != tuple(exact_qq.occupations):
        raise RuntimeError("PP and QQ need the same nonempty exact determinant basis")
    exact_mf_pp_matrix = exact.matrix
    exact_qq_matrix = exact_qq.matrix

    metadata = {
        "format_version": 2,
        "settings": vars(args),
        "repository": str(repository),
        **sources,
        "mode_labels": ["n", "l", "j", "m", "t", "tz"],
        "exact_sector": "fixed N,Z,M=0",
        "vacuum_convention": "beta = U^dagger c + V^dagger c^dagger",
        "j2_units": "hbar^2",
        "particle_number_columns": ["valence_neutrons", "valence_protons"],
        "gaussian_objective": "raw squared overlap with exact ground state in full Fock space",
    }
    model = {
        "metadata_json": np.asarray(json.dumps(metadata, default=str)),
        "requested_chi": np.asarray(args.chi_values),
        "targets_N_Z": np.asarray(targets),
        "state_encoding": encoding,
        "neutron_modes": neutron_modes,
        "h_one_body": h_one_body,
        "v_pp": v_pp,
        "v_qq": v_qq,
        "exact_occupations": np.asarray(occupations, dtype=int),
        "antiflatness_order": np.asarray(2),
    }

    records = []
    print(f"PP: {sources['pairing_source']} | M=0 dimension: {len(occupations)}", flush=True)
    for index, chi in enumerate(args.chi_values):
        print(f"[{index + 1}/{len(args.chi_values)}] chi={chi:g}", flush=True)
        hamiltonian = HFBHamiltonian(h_one_body, v_pp + chi * v_qq)
        exact.hamiltonian = exact_mf_pp_matrix + chi * exact_qq_matrix
        exact_energy, exact_state = exact_ground_state(exact)
        faf = fermionic_antiflatness(exact_state, occupations, len(encoding), order=2)

        variational = solve_hfb(
            hamiltonian, neutron_modes, targets, starts=args.hfb_starts,
            seed=args.seed, maxiter=args.hfb_maxiter, tolerance=args.hfb_tolerance,
            real_bogoliubov=args.real_bogoliubov, step_size=args.hfb_step_size,
            momentum=args.hfb_momentum, constraint_iterations=args.hfb_constraint_iterations,
            gradient_tolerance=args.hfb_gradient_tolerance,
        )
        row = {
            "chi": chi,
            "exact_energy": exact_energy,
            "exact_ground_state": exact_state,
            "exact_antiflatness": faf.value,
            "exact_antiflatness_per_mode": faf.value_per_mode,
            "hfb_energy": variational.energy,
            "hfb_converged": variational.converged,
            "hfb_stationarity_error": variational.stationarity_error,
        }
        row.update(record_vacuum("hfb", variational.state, generators, neutron_modes,
                                 occupations, exact_state))

        if args.gaussian:
            initial = gaussian_initial_conditions(exact, exact_state, variational.state,
                                                  args.real_bogoliubov)
            closest = maximize_best_gaussian_fidelity(
                exact, exact_state, bogoliubov_starts=args.gaussian_starts,
                hartree_fock_starts=args.gaussian_starts, seed=args.seed + 1000,
                bogoliubov_maxiter=args.gaussian_maxiter,
                hartree_fock_maxiter=args.gaussian_maxiter,
                gradient_tolerance=args.gaussian_gradient_tolerance,
                real_parameters=args.real_bogoliubov, **initial,
            )
            gaussian = record_vacuum("gaussian", closest.state, generators, neutron_modes,
                                     occupations, exact_state)
            if gaussian["gaussian_fidelity"] + 1e-12 < row["hfb_fidelity"]:
                state = variational.state
                family, converged, gradient = "hfb_candidate", False, np.nan
                gaussian = record_vacuum("gaussian", state, generators, neutron_modes,
                                         occupations, exact_state)
            else:
                state = closest.state
                family, converged, gradient = closest.family, closest.converged, closest.gradient_norm
            row.update(gaussian, gaussian_family=family, gaussian_converged=converged,
                       gaussian_gradient_norm=gradient, gaussian_energy=hamiltonian.energy(state))

        records.append(row)
        if index == 0:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.touch(exist_ok=False)
        save_checkpoint(output, model, records)
        message = (f"  E0={exact_energy:.8f}  J2_HFB={row['hfb_j2']:.6g}  "
                   f"FAF={faf.value:.6g}  HFB converged={variational.converged}")
        mean_n, mean_z = row["hfb_numbers_N_Z"]
        var_n, var_z = row["hfb_number_variances_N_Z"]
        message += f"  <N>={mean_n:.8g}  <Z>={mean_z:.8g}  Var(N)={var_n:.6g}  Var(Z)={var_z:.6g}"
        if args.gaussian:
            message += (f"  F_G={row['gaussian_fidelity']:.6g}  J2_G={row['gaussian_j2']:.6g}"
                        f"  Gaussian converged={row['gaussian_converged']}")
        print(message, flush=True)
    print(f"Saved {len(records)} points to {output}", flush=True)


if __name__ == "__main__":
    run_scan(parse_args())
