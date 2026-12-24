# Neural Quantum State Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Rust variational Monte Carlo trainer whose 120-complex-parameter RBM learns the 10-spin critical transverse-field Ising ground state from energy minimization alone, reaching <= 0.004% energy error and >= 99.97% overlap near step 390 with 1000 samples per step.

**Architecture:** A standalone Cargo library plus CLI. The RBM evaluates `log psi(s)`, log-derivatives `O_k(s)`, and local energies `E_loc(s)`. Metropolis chains draw 1000 samples per step; stochastic reconfiguration solves `(Q + lambda I) delta = F` for complex parameter updates. Sparse Lanczos computes the exact ground state once for diagnostics only.

**Tech Stack:** Rust (edition 2024), `num-complex = "0.4"`, `rand = "0.8"`, `rayon = "1"` for row-parallel tensor assembly, Cargo test/clippy/fmt/doc.

---

### Task 1: Crate scaffold and RBM module

**Files:**
- Create: `Cargo.toml`, `src/lib.rs`, `src/rbm.rs`

- [ ] **Step 1: Scaffold Cargo.toml and empty module tree, write failing RBM tests**

`Cargo.toml` defines package `neural-quantum-state` (edition `2024`) with dependencies `num-complex = "0.4"`, `rand = "0.8"`, `rayon = "1"`, and `[lints.rust] unsafe_code = "forbid"`.

Tests in `src/rbm.rs` (`#[cfg(test)] mod tests`):
- `parameter_count_is_120_for_10_by_10`: `Rbm::new(10, 10, &mut StdRng::seed_from_u64(1))` has `parameter_count() == 120`, `visible_bias.len() == 10`, `hidden_bias.len() == 10`, `weights.len() == 100`, and `parameters().len() == 120`.
- `parameter_roundtrip_and_log_derivative_match_finite_difference`: for several basis states, perturb each flattened parameter `p_k` by `eps = 1e-6` and assert `(log_psi(state) at p_k+eps - at p_k-eps)/(2 eps)` matches `log_derivatives(state)[k]` within `1e-7`. This simultaneously checks parameter ordering `[a (10), b (10), W (100)]` and analytic `O` formulas.

Planned RBM API:
- `pub struct Rbm { n_visible: usize, n_hidden: usize, visible_bias: Vec<Complex64>, hidden_bias: Vec<Complex64>, weights: Vec<Complex64> }`
- `Rbm::new(n_visible, n_hidden, rng) -> Self` initializes real and imaginary parts uniform in `[-0.05, 0.05]`.
- `parameter_count()`, `n_visible()`, `n_hidden()`, `parameters() -> Vec<Complex64>`, `set_parameters(&mut self, params: &[Complex64])` (asserts exact length with message).
- `log_psi(&self, state: usize) -> Complex64`: `sum_i a_i s_i + sum_j log(2 cosh(theta_j))` using `s_i = +1` for bit 1 and `-1` for bit 0.
- `log_psi_spins(&self, spins: &[f64]) -> Complex64` for slice-based tests.
- `log_derivatives(&self, state: usize) -> Vec<Complex64>` in flattened order: `s_i` for `a_i`, `t_j = tanh(theta_j)` for `b_j`, `s_i * t_j` for `W_ij` (row-major visible-major).

- [ ] **Step 2: Run `cargo test rbm` and confirm compile failure (missing RBM)**
- [ ] **Step 3: Implement `Rbm` and exports, rerun `cargo test rbm` until green**
- [ ] **Step 4: Commit `feat: add complex restricted Boltzmann machine`**

### Task 2: Ising Hamiltonian and local energies

**Files:**
- Create: `src/ising.rs`, modify `src/lib.rs`

- [ ] **Step 1: Write failing tests in `src/ising.rs`**

Ising API:
- `pub struct Ising { n: usize, field: f64, periodic: bool }`
- `Ising::new(n, field, periodic) -> Result<Self, IsingError>` (rejects `n == 0` or `n > 20`, non-finite or negative field).
- `n()`, `dim()` (`1 << n`), `spin(state, site) -> f64` (bit set = `+1.0`, else `-1.0`), `diagonal(state) -> f64` (`-sum Z_i Z_j` over chain bonds), `bonds() -> Vec<(usize, usize)>` (9 bonds when open, 10 when periodic for n=10), `flipped(state, site) -> usize` (`state ^ (1 << site)`).
- `apply(&self, psi: &[f64]) -> Vec<f64>`: full sparse real matrix-vector product `y[s] = diag(s) psi[s] + sum_j (-field) psi[s ^ (1 << j)]`.
- `local_energy(&self, rbm: &Rbm, state: usize) -> Complex64`: `diag(s) + sum_j (-field) * exp(rbm.log_psi(flipped(s, j)) - log_psi_s)`.

Tests:
- `n2_analytic_hamiltonian_matches_explicit_matrix`: build dense 4x4 matrix from Pauli action for `n = 2` and compare `apply` on basis vectors and random vectors.
- `local_energy_matches_apply_over_psi`: on small RBM (`n = 4, m = 3`), compute `psi` amplitudes `exp(log_psi)` and `(H psi)[s] / psi[s]` via `apply`, compare against `local_energy` within `1e-10` for all 16 states.

- [ ] **Step 2: Run `cargo test ising` and confirm failure**
- [ ] **Step 3: Implement `ising.rs`, rerun tests until green**
- [ ] **Step 4: Commit `feat: add transverse-field Ising Hamiltonian and local energy`**

### Task 3: Complex linear solver and sparse Lanczos exact ground state

**Files:**
- Create: `src/linalg.rs`, `src/exact.rs`, modify `src/lib.rs`

- [ ] **Step 1: Write failing tests for complex solver and Lanczos**

Linear solver (`src/linalg.rs`):
- `pub fn solve_complex(matrix: &[Complex64], n: usize, rhs: &[Complex64]) -> Result<Vec<Complex64>, LinalgError>` (flat row-major `n*n`, partial pivoting Gaussian elimination with scaled pivot tolerance `1e-14`, rejects dimension mismatch and singular matrices).
- Tests: 3x3 complex system with known solution recovered to `< 1e-12` residual; singular matrix returns `Err`.

Lanczos (`src/exact.rs`):
- `pub struct ExactGround { pub energy: f64, pub state: Vec<f64>, pub residual: f64, pub iterations: usize }` and `pub fn ground_state(ising: &Ising, max_iter: usize, tol: f64) -> Result<ExactGround, ExactError>`.
- Runs Lanczos on real-symmetric H with normalized positive uniform start vector (nonzero overlap with positive ground state), full reorthogonalization against stored Krylov vectors, and symmetric Jacobi eigendecomposition of the small tridiagonal matrix to get lowest Ritz pair at checkpoints. Stops when `||H v - E v|| / max(1, |E|) < tol` (or absolute `< tol` once converged). Returns error if `max_iter` reached without convergence.
- Tests: `n = 4` periodic TFIM (`J = 1`, `h = 1`) ground energy and `||H psi - E psi||` verified against direct `apply` residual and known nondegenerate positive ground state (`state.iter().all(|x| *x > 0.0)` for positive overlaps); large transverse field limit `h = 10` gives energy near `-n * field` (within 0.05 per site) and state near all `+x` product state overlap > 0.99; `n = 10` default chain converges with residual `< 1e-11`.

- [ ] **Step 2: Run `cargo test linalg exact` (individually) and confirm failures**
- [ ] **Step 3: Implement `linalg.rs` and `exact.rs`, rerun tests until green**
- [ ] **Step 4: Commit `feat: add complex solver and Lanczos ground state reference`**

### Task 4: Metropolis sampler and exact variational diagnostics

**Files:**
- Create: `src/sampler.rs`, `src/diagnostics.rs`, modify `src/lib.rs`

- [ ] **Step 1: Write failing tests**

Sampler API (`src/sampler.rs`):
- `pub struct MetropolisSampler { chains: Vec<usize>, rng: StdRng, chain_count: usize, sweeps_per_sample: usize }`
- `MetropolisSampler::new(chain_count: usize, sweeps_per_sample: usize, seed: u64, n: usize) -> Result<Self, SamplerError>` initializes chains uniformly from `[0, 1 << n)`, performs 10 burn-in sweeps lazily or on construction (construction cannot call RBM without arg, so burn in first `sample` call via `initialized: bool`).
- `sample(&mut self, rbm: &Rbm) -> Vec<usize>`: each sweep proposes `site = rng.gen_range(0..n)` (or systematic random site permutation per sweep; random site index is valid Metropolis) and accepts flip with probability `min(1, exp(2 * (log_psi_new - log_psi_old).re))`. Returns `chain_count` states after `sweeps_per_sample` sweeps; caller batches across chains to gather target sample count (or sampler `sample_batch(&mut self, rbm, count)` loops until `count` collected and truncates). Use `sample_batch(&mut self, rbm, count: usize) -> Vec<usize>` as single public sampling method.

Tests:
- `sampled_histogram_matches_boltzmann_weights`: for `n = 4` RBM, draw 40,000 samples, estimate probabilities from histogram, compute total variation distance from `|psi(s)|^2 / Z` and assert TV `< 0.03` (seeded deterministic RNG so non-flaky).
- `chain_count_must_be_positive` and `count` edge cases (`count = 0` returns empty vec).

Diagnostics API (`src/diagnostics.rs`):
- `pub struct StateMetrics { pub exact_energy: f64, pub relative_error: f64, pub overlap: f64 }`
- `pub fn evaluate_exact(rbm: &Rbm, ising: &Ising, ground: &ExactGround) -> StateMetrics`: computes `log_psi` over all `1 << n` states, shifts by max real part before `exp` for stability, forms normalized complex amplitudes, computes `<psi|H|psi>/<psi|psi>` via `ising.apply` on real? Since `psi` complex and H real, compute real/imag parts separately with `ising.apply` on `re` and `im` slices, then `E = (re . Hre + im . Him) / norm`, overlap `|sum psi_s.conj() * ground.state[s]|^2 / norm`, and `relative_error = (exact_energy - ground.energy).abs() / ground.energy.abs()` (note variational theorem ensures `exact_energy >= ground.energy` up to rounding; use `(exact_energy - ground.energy) / ground.energy.abs()` max 0 or signed? Report `(E - E0)/|E0|` directly and test it is >= -1e-12).
- Test: at RBM amplitudes matching ground state (can test `StateMetrics` math via helper or random RBM energy >= ground energy and overlap in `[0, 1]`).

- [ ] **Step 2: Run tests, confirm failures**
- [ ] **Step 3: Implement sampler and diagnostics, run tests until green**
- [ ] **Step 4: Commit `feat: add Metropolis sampling and exact state metrics`**

### Task 5: Stochastic reconfiguration training loop and convergence tuning

**Files:**
- Create: `src/train.rs`, modify `src/lib.rs`

- [ ] **Step 1: Write failing tests for one SR step and short training**

Train API:
- `pub struct TrainConfig { pub steps: usize, pub samples: usize, pub chains: usize, pub sweeps_per_sample: usize, pub learning_rate: f64, pub diagonal_shift: f64, pub seed: u64, pub field: f64, pub periodic: bool, pub report_every: usize }` with `Default` (`steps: 390, samples: 1000, chains: 50, sweeps_per_sample: 1, learning_rate: 0.05 (tuned), diagonal_shift: 0.01 (tuned), seed: 42, field: 1.0, periodic: true, report_every: 10`).
- `pub struct StepReport { pub step: usize, pub sampled_energy: f64, pub metrics: StateMetrics }`
- `pub struct TrainingResult { pub rbm: Rbm, pub ground: ExactGround, pub history: Vec<StepReport>, pub final_metrics: StateMetrics, pub final_step: usize }`
- `pub fn train(config: &TrainConfig) -> Result<TrainingResult, TrainError>` and `pub fn train_with_callback(config: &TrainConfig, on_report: impl FnMut(&StepReport)) -> Result<TrainingResult, TrainError>` so the CLI prints progress live. `train` delegates with no-op callback.
- SR math per step:
  - Draw `samples` configurations with `sampler.sample_batch(&rbm, samples)`.
  - For each sample compute `o = rbm.log_derivatives(s)` and `e_loc = ising.local_energy(&rbm, s)`.
  - `mean_e = mean(e_loc)`; `mean_o_conj[k] = mean(o_k.conj())`.
  - `f[k] = mean(o_k.conj() * e_loc) - mean_o_conj[k] * mean_e`.
  - Parallelize Hermitian Q rows with rayon: `q[k, l] = mean(o_k.conj() * o_l) - mean_o_conj[k] * mean(o_l)` for `l >= k`, mirror `q[l, k] = q[k, l].conj()`. Use precomputed flat conjugate matrix `oc` (`samples * p`) so inner loop is slice multiplication.
  - Add `diagonal_shift` to `q[k, k]` (shifted to real `q[k,k].re + shift`), solve `solve_complex(&q, p, &f)` -> `delta`, update `params[k] -= learning_rate * delta[k]`, `rbm.set_parameters(&params)`.
  - Track sampled mean energy `.re` and exact metrics at `step == 1`, multiples of `report_every`, and `step == steps`. `final_step` = number of completed steps (`config.steps`, or `0` handled cleanly by returning initial metrics). Test default `steps = 390` and step numbering: if user says "after 390 steps", history final entry has `step == 390` and training performed 390 updates. Loop `for step in 1..=config.steps` (empty when `steps == 0`).

Tests:
- `sr_reduces_energy_quickly_on_small_chain`: `n = 4`, 25 steps, exact energy drops and relative error `< 0.02`.
- `default_length_config_reports_requested_steps`: small `steps = 5, report_every = 2` gives last `StepReport.step == 5` and updates happened 5 times.
- `converges_to_ground_state_at_390_steps` marked `#[ignore]` (run via `cargo test --release -- --ignored converges`): default config meets `relative_error <= 0.00004` and `overlap >= 0.9997` at step 390 (or earlier if final still meets; assert exact step 390 values meet). Tune `learning_rate`, `diagonal_shift`, optional schedule, sampler sweeps, and seed (keep seed fixed in Default once chosen) on real `--release` runs until robust. Also verify no NaN / divergence.

- [ ] **Step 2: Run non-ignored train tests and confirm failure, implement `train.rs`, run until green**
- [ ] **Step 3: Run ignored convergence test in release; tune SR hyperparameters/schedule until target passes**
- [ ] **Step 4: Commit `feat: add stochastic reconfiguration trainer and convergence test`**

### Task 6: CLI binary, docs, and final verification

**Files:**
- Create: `src/main.rs`
- Modify: `src/lib.rs` crate docs

- [ ] **Step 1: Write CLI test or help smoke test**
- Test `--help` output via integration test using `env!("CARGO_BIN_EXE_neural-quantum-state")` and `std::process::Command` asserting success and flags listed.
- CLI flags parsed without extra deps: `--steps`, `--samples`, `--chains`, `--sweeps`, `--lr`, `--shift`, `--seed`, `--field`, `--open`, `--report-every`, `--help`. Invalid or missing values return a nonzero exit code with a clear stderr message (no panic). Prints compact progress table and final summary:
  - complex parameter count (`120`), exact ground energy, Lanczos residual
  - final step, exact variational energy, relative error in percent, overlap in percent, target check pass/fail.
- [ ] **Step 2: Run integration test failing before binary exists, then implement `main.rs` and make it pass**
- [ ] **Step 3: Run full verification suite**

Commands (all must pass):
- `cargo fmt -- --check`
- `cargo clippy --all-targets --all-features -- -D warnings`
- `cargo test`
- `cargo doc --no-deps`
- `cargo test --release -- --ignored converges --nocapture`
- `cargo run --release --` and record actual step-390 energy relative error and overlap in final report to user.

- [ ] **Step 4: Commit `feat: add neural quantum state CLI` and clean working tree**
