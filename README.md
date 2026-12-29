# 2D phase-field fracture: fixed-stress weight experiments

This deposit contains the solver, configurations, tests, manuscript figures, and the result directories used to check the manuscript.
`RESULTS.md` lists which directories the manuscript uses.

This directory schedules one solve per process. JSON configurations override recursively, and a failed combination does not stop the later combinations. Adaptive meshes, adaptive time steps, and inclusion examples are not included. Crack-free consolidation (V1), Mandel (V2), the prefabricated crack (V3), the Sneddon aperture (V4), the injected Sneddon crack (V4b), and KGD growth (V5) are implemented.

## Environment

V1 and V2 need FEniCSx 0.10 (`dolfinx`) and PETSc. On this machine the solver is in Ubuntu, not in the Windows Python. The recorded versions are in `VERSIONS.md`. `--dry-run`, configuration checks, analytical tests, and `postprocess.py` do not import `dolfinx`. An unknown `case` still raises `NotImplementedError`.

From this directory in Ubuntu, run:

```bash
python3 tests/test_config.py
python3 tests/test_terzaghi.py
python3 tests/test_mandel.py
python3 tests/test_weights.py
python3 tests/test_kgd.py
python3 tests/test_axes.py
python3 run_v1.py --dry-run
python3 run_v2.py --dry-run
python3 run_v3.py --dry-run
python3 run_v3_mono.py --dry-run
```

V1 is crack-free consolidation, with three couplings and the weight fixed at `L0`. The column length of 15 m and the compressive traction of 2 MPa on the drained end come from Section 4.1 of the You–Yoshioka 2023 preprint. The transverse height of 1 m is used only to constrain the lateral displacement. The time step is `dt = 1 s`, as in the preprint, and the run ends at 400 s. Change the time step or the mesh in `configs/v1_consolidation.json`.

V2 is the crack-free Mandel problem, with three couplings and the weight still fixed at `L0`. The specimen is the quarter `[0, 1] × [0, 1]` m, and the force on the half plate is `F = 2e6` N/m. The settlement of the rigid plate uses the analytical solution as the Dirichlet condition on `y = b`. The side `x = a` is drained and traction-free. `dt = 0.02` s, and the run ends at 2 s. The geometry and the time step are in `configs/v2_mandel.json`. Each task also writes `history.csv`, with the center pressure and the plate reaction. The reaction should be close to `-F`.

V3 is the prefabricated crack. The fixed-stress scan runs consolidation and injection for each of eight weights. The fully coupled comparison is launched separately by `run_v3_mono.py`. Its results go to `results/v3_mono/` and do not overwrite `results/v3/`. The geometry follows Figures 1 and 4 of ARMA 25-498: width 30 m, height 15 m, and a centered horizontal crack of length 6 m. In consolidation the base is fixed, and the top has `p = 0` and a pressure of 2 MPa. In injection all four edges are on rollers and have `p = 0`, `Q = 0.1 m²/s`, the initial aperture is `0.001 m`, and `G_c = 1e12` is used to prevent growth. Nodes of the one-element crack core are set to `v = 0`, so `g = 0` at the quadrature points. `mechanics_floor = 1e-2` enters the mechanical stiffness only, and it does not enter `L_loc`. V4 and V5 still use `1e-4`. `dt = 1 s` and 100 steps match the step count of the figures. The paper does not give `Δt`, `ℓ`, or the element size. The storage modulus is the constant `M = 1/(φ c_f)`. Reaching the iteration cap of 300 is recorded and the run continues. A reproduced capped step is not treated as a task failure. The scanline is the vertical line through the center, and `x` is measured downward from the top. `--kappa` runs only the solver-axis `κ` scan: the four `Lkappa` floors and `Lstar`, 10 tasks over the two scenarios, written under new `run_id` values.

V4 is the stationary Sneddon crack of Section 4.3. The domain of Figure 7 is 90 m×60 m, all four edges are on rollers, and the centered crack is 2.2 m long. `E = 1.7e10 Pa`, `ν = 0.2`, `α_m = 0`, and `φ = 0`. The pressure `1e5 Pa` is applied only on the crack-core nodes with `v = 0`, and the flow problem is not solved. The phase field stays on the initial crack. Each weight solves the mechanics once, and `n_iter` is recorded as 1. `L0` and `Lloc` use the same momentum coefficients. The effective half-length uses equation (68). `c_n` is the value `1/2` of this model with `n = 2`, not the AT1 value used in their figures. The mesh `h = 0.1 m` is refined to `0.05 m`, and `ℓ/h` is 4, 2, and 1. The fine mesh is 1800×1200, and `--max-runs 24` runs only the coarse mesh. This machine does not have enough memory for an in-core factorization of that mesh, so the fine level uses an out-of-core MUMPS factorization, with the factors written to `/tmp/v4-mumps`.

V4b is the injected Sneddon crack, configured in `configs/v4b_sneddon_injection.json`. The geometry, material, injection, and mesh are the same as V5, except that `G_c` is set to `1e12` to prevent growth. The run stops at 0.5 s (14 steps, before breakdown). The mouth pressure is compared with the volume-balance solution `p = Q t E'/(2π a_eff²)`. The opening profile reports two errors: `opening_shape_l2` uses the Sneddon ellipse formed with the numerical mouth pressure and checks the shape only; `opening_balance_l2` uses the volume-balance pressure and includes leak-off and the volume outside the tip. The same calculation gives both the iteration count and the aperture, and the main paper figure is drawn from V4b. `run_v4b.py` runs `L0`, `Lloc`, the four `Lkappa` floors, `Lstar`, and `Lk` with `k = 1e-2, 1e-3`, 9 tasks in all. `run_v4b_mono.py` runs the no-storage fully coupled reference. `run_v4b_dt.py` halves the time step.

The storage injection uses `configs/v4b_storage.json`: the geometry and mesh match V4b, with `α_m=1`, `φ_m=0.3`, and `c_f=1e-9`. The permeability normal is fixed to `e_y`, and the stiffness floor is `3e-3`. The no-storage V4b run still uses the principal-strain normal and `1e-4`. `run_v4b_storage.py` runs 7 fixed-stress tasks, and `--mono` adds one fully coupled reference. Results go to `results/v4b_storage/` and `results/v4b_storage_mono/`.

V4b and V5 depart from You–Yoshioka 2023 in two places, both recorded in the configuration `source` fields. `initial_aperture = 1e-4 m` enters the permeability only, and it does not enter the mechanics or the crack volume. Without it, a crack core of zero aperture has no conductivity, and the fluid can enter only a few elements at the mouth. `alpha_closure = false` turns off the closure test in `α`. When `α_m = 0`, that test stretches only one of the two soft crack-core rows at the mid-line, the stored volume counts only that row, and the mouth pressure and the opening are only about 1% of the volume-balance values.

V5 is the toughness-dominated KGD case of Section 4.4. The half-model is 45 m×120 m, the initial crack is 2 m long, and fluid is injected at the mouth at `Q/2`. `E = 17e9 Pa`, `ν = 0.2`, `α_m = 0`, `φ = 0`, `c_f = 0`, `μ = 1e-8 Pa·s`, `G_c = 300 N/m`, and `ξ = 10`. `Km = 1e-18 m²`, the same value as the mesh comparison of Figures 12–14(a). A two-step screen at `1e-19 m²` already produced a zero pivot and iteration oscillation. The configuration keeps the literature time steps: `Δt = 0.01 s` for the first 10 steps, then `Δt = 0.1 s`, out to 10 s. The mesh is band-refined: a coarse mesh of 56×150 (`h ≈ 0.8 m`), refined three times to `h = 0.1 m` inside `x ≤ 16 m` and `|y - 60| ≤ 2 m` (`a0/h = 20`, `ℓ/h = 4`), about 31,000 elements. The weights are chosen by V4b: only a weight that converges within the iteration cap at every step and has `opening_shape_l2 ≤ 0.1` is passed to V5. `python3 run_v5.py` runs each of those weights to 0.5 s (before breakdown) and prints the residual every 10 iterations. `python3 run_v5.py --propagate` runs to 2 s, past breakdown at about 0.8 s. `python3 run_v5.py --full` follows the configuration to 10 s, 109 steps. `history.csv` also has the pre-breakdown reference columns `pressure_sneddon` and `opening_sneddon`, and the wall time `wall_s` of each step. When `solver.freeze_in_step` is on, the aperture in the permeability and the opening test in `α` use the displacement of the previous time step. The default is off. The analytical half-length starts from 0, and the initial crack on the mesh is 2 m. In V5 the pressure and opening columns of `steps.csv` are the mouth values relative to the analytical solution. The time histories are in `history.csv`.

In V3–V5 the mechanics matrix is assembled and factorized once after a phase-field update (`solver/linear.py`). Fixed-stress iterations at the same phase field rebuild only the right-hand side. The pressure matrix depends on the previous displacement and is still rebuilt at every iteration. `solver.reuse_mechanics = false` returns to rebuilding every time, for checking.

## Comparison axes

Material parameters are in `configs/base.json` and do not change with the weight or the coupling. The V1 column length and load are in `configs/v1_consolidation.json`. The V3 geometry is in `configs/v3_prefracture.json`. The V4 material and geometry are in `configs/v4_sneddon.json`, and they do not use Table 1 with `E = 3e8 Pa`. The V5 material and geometry are in `configs/v5_kgd.json`, from Table 3 of Section 4.4, not from Table 1.

- `weight` has two axes.
  - The solver axis changes only the stabilization term of the pressure equation and leaves the momentum equation unchanged: `L0`, `Lloc`, `Lkappa` (`kappa = 1e-1, 1e-2, 1e-3, 1e-4`, weight `α²/(max(g, κ) K_dr)`), and `Lstar` (`κ* = E' h_e/(4 a K_dr)`; on V5 the half-length of equation (70) updates it at every step). `κ = 1` returns `L0`, and `κ → 0` returns `Lloc`. `κ*` is a magnitude estimate, not a convergence theorem.
  - The constitutive axis changes the momentum equation and is judged only by the aperture: `Lk` (`k = 1e-1, 1e-2, 1e-3, 1e-4`) and `Lmatch` (`b = 0, 1`).
- `coupling`: V1 and V2 compare `one_pass`, `fixed_stress`, and `monolithic`. There is no fixed-strain coupling. V2 also runs only these three, with the weight fixed at `L0`. The V3 fixed-stress scan still runs only `fixed_stress`. `run_v3_mono.py` by default runs one fully coupled consolidation and one fully coupled injection with the solver-axis constitutive law. `--constitutive-only` also runs the same-constitutive injection comparisons for `Lk` (`k = 1e-2`) and `Lmatch` (`b = 0`). A solver-axis task writes the weight field `Lloc` only so that it uses the same momentum equation as `L0`, `Lkappa`, and `Lstar`. The fully coupled pressure block does not use a stabilization weight.

The reduced plane-strain modulus is written `K_dr = lambda+mu`. The phase-field convention is `v = 1` intact, and irreversibility uses a history field. All three fields are P1, and the time discretization is backward Euler. The relative tolerance for pressure and displacement is `1e-6`, and the iteration cap is `300`.

## Run order

If V1 consolidation does not pass, V3 is not run. If the Sneddon aperture does not pass, V5 is not run. If V4b has no acceptable weight, V5 is not run.

```bash
python3 run_v1.py --dry-run
python3 run_v2.py --dry-run
python3 run_v3.py --dry-run
python3 run_v3.py --kappa --dry-run
python3 run_v3_mono.py --dry-run
python3 run_v3_mono.py --constitutive-only --dry-run
python3 run_v3_mono.py --relax-diag --dry-run
python3 run_v3_mono.py --split-diag --dry-run
python3 run_v3_mono.py --newton-diag --dry-run
python3 run_v3_mono.py --newton-jac-diag --dry-run
python3 run_v3_mono.py --newton-homotopy-diag --dry-run
python3 run_v3_mono.py --dt-diag --dry-run
python3 run_v3_mono.py --relax-strong-diag --dry-run
python3 run_v3_mono.py --aitken-diag --dry-run
python3 run_v3_mono.py --anderson-diag --dry-run
python3 run_v3_mono.py --picard-homotopy-diag --dry-run
python3 run_v3_mono.py --smooth-max-diag --dry-run
python3 run_v4.py --dry-run
python3 run_v4b.py --dry-run
python3 run_v4b_storage.py --mono --dry-run
python3 run_v5.py --dry-run
python3 run_v5.py --propagate --dry-run
python3 run_v5.py --full --dry-run
```

`run_v1.py` runs the three couplings on crack-free consolidation, with the weight fixed at `L0`.
`run_v2.py` runs the same three couplings on Mandel.
`run_v3.py` runs eight weights on prefabricated-crack consolidation and injection, with the coupling kept as iterated fixed stress.
`run_v3_mono.py` runs the fully coupled comparison with the same V3 configuration. The output is in `results/v3_mono/`.
`--relax-diag` runs only the first 5 consolidation steps and applies a relaxation factor of 0.5 to the displacement that updates the permeability. The results go to `results/v3_mono_relax/`. This is a convergence diagnostic, not a reference for the paper.
`--split-diag` runs only the first 5 consolidation steps and holds either the aperture or the principal direction at the displacement of the previous time step. The results go to `results/v3_mono_split/`. This is also a convergence diagnostic, not a reference for the paper.
`--newton-diag` runs only the first 5 consolidation steps. The permeability in the residual uses the current displacement, and the system is solved with SNES. The results go to `results/v3_mono_newton/`. The original Picard fully coupled solve still uses `results/v3_mono/`.
`--newton-jac-diag` keeps the original \(K\) in the residual and smooths only the aperture kink or the principal-direction kink in the Jacobian. The results go to `results/v3_mono_newton_jac/`. This does not change the discrete problem, and it is not a reference for the paper.
`--newton-homotopy-diag` runs only the first 5 consolidation steps and continues from the frozen \(K(\mathbf{u}_n)\) to \(K(\mathbf{u})\). The residual and the Jacobian use the same \(K\), and the default line-search step cap is removed. If a step does not converge, later time steps stop. The results go to `results/v3_mono_newton_homotopy/`. Convergence checks both the displacement-block residual and the pressure-block residual. If the initial residual of one block is 0, the combined residual is the reference. This is also a convergence diagnostic, not a reference for the paper.
`--dt-diag` runs only consolidation step 1 and reduces \(\Delta t\) to \(0.5\,\mathrm{s}\) and to \(0.1\,\mathrm{s}\). The tolerance and the iteration cap are unchanged. The results go to `results/v3_mono_dt/`. This is also a convergence diagnostic, not a reference for the paper.
`--relax-strong-diag` runs only consolidation step 1 and sets the permeability-displacement relaxation factor to 0.2 and to 0.1. The tolerance and the iteration cap are unchanged. The results go to `results/v3_mono_relax_strong/`. This is also a convergence diagnostic, not a reference for the paper.
`--aitken-diag` runs only consolidation step 1 and updates the permeability-displacement relaxation factor with the Aitken formula. The tolerance and the iteration cap are unchanged. The results go to `results/v3_mono_aitken/`. This is also a convergence diagnostic, not a reference for the paper.
`--anderson-diag` runs only consolidation step 1 and updates the permeability displacement with Anderson mixing. The tolerance and the iteration cap are unchanged. The results go to `results/v3_mono_anderson/`. This is also a convergence diagnostic, not a reference for the paper.
`--picard-homotopy-diag` runs only consolidation step 1 and continues from the frozen \(K(\mathbf{u}_n)\) to the \(K\) given by the lagged displacement. \(\theta=1\) returns the original Picard iteration. Pressures at intermediate \(\theta\) are not written into the paper. The results go to `results/v3_mono_picard_homotopy/`. This is also a convergence diagnostic, not a reference for the paper.
`--smooth-max-diag` runs only consolidation step 1 and replaces \(\max(w,0)\) in the residual by \(\frac12\bigl(x+\sqrt{x^2+\varepsilon^2}\bigr)\), with default \(\varepsilon=10^{-8}\,\mathrm{m}\). The principal-direction formula is unchanged. This changes the discrete equation. The results go to `results/v3_mono_smooth_max/` and are not a reference for the paper.
`run_v4.py` runs eight weights, three values of `ℓ/h`, and two meshes, 48 tasks in all.
`run_v4b.py` runs the injected Sneddon crack for 9 weights.
`run_v4b_storage.py` runs the 7 fixed-stress tasks of the storage injection. `--mono` also adds the fully coupled reference.
`run_v5.py` by default runs the weights accepted by V4b up to breakdown. `--propagate` runs to 2 s, and `--full` runs to 10 s.
`history.csv` contains the mouth pressure, the opening, and the half-length, together with the corresponding analytical values.

A `run_id` that has finished and is recorded in `results/summary.csv` is skipped. Add `--force` to recompute. The effective configuration of each task is written to `results/<study>/<run_id>/effective_config.json`.

## Result tables

The columns of `steps.csv` are:

`step, time, n_iter, pressure_l2, aperture_u_plus_l2, aperture_opening_l2`

`aperture_u_plus_l2` is the error of the one-sided normal displacement relative to `u+`.
`aperture_opening_l2` is the error of the displacement jump between the upper and lower faces relative to `2u+`. The two columns are not added.

```bash
python postprocess.py
```

It writes the last step of the existing `steps.csv` files back into `results/summary.csv` and does not delete the schedule records.
Paper curves are drawn from the existing result directories:

```bash
python3 plot_results.py
```

The model schematics used by the manuscript are already in `figures/`.
The directory map is in `RESULTS.md`.
