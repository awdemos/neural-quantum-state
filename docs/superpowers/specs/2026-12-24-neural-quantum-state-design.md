# Neural Quantum State in Rust: Design

## Goal

Build a standalone Rust crate that finds the ground state of a 10-spin transverse-field Ising chain from random complex weights using variational Monte Carlo. The network is a restricted Boltzmann machine (RBM) with exactly 120 complex parameters and never sees exact amplitudes during training. At step 390 it uses 1000 sampled spin configurations per step and targets an energy within about 0.004% of exact ground-state energy and overlap at least 99.97% with the exact ground state.

## Model and Hamiltonian

- Spins: `N = 10`, computational basis states indexed by `0..1024`, spin values `s_i in {-1, +1}`.
- Hamiltonian: periodic transverse-field Ising chain `H = -J sum_i Z_i Z_{i+1} - h sum_i X_i` with `J = 1`, `h = 1` (bond `(9, 0)` included). The CLI exposes `--field` (default `1.0`) and `--open` (open boundary chain flag, default off).
- Wavefunction: complex RBM with 10 visible units, 10 hidden units, hidden biases, and visible biases: `log psi(s) = sum_i a_i s_i + sum_j log(2 cosh(b_j + sum_i s_i W_ij))`. Parameter count: `100` weights + `10` hidden biases + `10` visible biases = `120` complex numbers.
- Initialization: small random complex parameters from a deterministic seeded RNG so runs are reproducible.

## Training (the only teacher is energy)

- Sampler: Metropolis single-spin-flip Markov chains sampling `|psi(s)|^2`, producing 1000 spin configurations per step after burn-in and thinning sweeps.
- Local energy: `E_loc(s) = E_diag(s) + sum_j (-h) psi(s^j) / psi(s)` computed from RBM ratios and the Ising diagonal, with no reference to the exact eigenvector.
- Log-derivatives: `O_{W_ij} = s_i tanh(theta_j)`, `O_{b_j} = tanh(theta_j)`, `O_{a_i} = s_i`, where `theta_j = b_j + sum_i s_i W_ij`.
- Stochastic reconfiguration (natural gradient): form the 120x120 complex Hermitian quantum geometric tensor `Q_kl = <O_k* O_l> - <O_k*><O_l>` plus a small diagonal shift `lambda`, form `F_k = <O_k* E_loc> - <O_k*><E_loc>`, solve `(Q + lambda I) delta = -lr * F` with complex Gaussian elimination and partial pivoting, and apply the parameter update.
- Learning rate and diagonal shift schedule may be tuned to reliably hit the step-390 target with the default seed. Defaults are CLI-configurable.

## Exact reference (diagnostics only)

- Sparse Lanczos on the 1024-dimensional real-symmetric Hamiltonian computes the exact ground-state energy `E_0` and eigenvector once before training (with residual norm verified below a tight tolerance).
- After chosen steps, compute exact variational diagnostics over all 1024 basis states: exact expectation `<psi|H|psi>/<psi|psi>`, relative error `(E - E_0)/|E_0|`, and overlap `|<psi_exact|psi>|^2 / (<psi|psi> <psi_exact|psi_exact>)`.
- Exact amplitudes are never used by the sampler, gradient, or optimizer.

## Crate layout

- `src/lib.rs`: public exports and documentation.
- `src/ising.rs`: basis encoding, spin flip indices, diagonal energies, local energy and exact expectation helpers.
- `src/rbm.rs`: `Rbm` struct with 120 complex parameters, `log_psi`, `log_ratio`, and log-derivative evaluation.
- `src/sampler.rs`: seeded Metropolis sampler for independent chains.
- `src/linalg.rs`: complex dense linear solver with partial pivoting and matrix-vector helpers.
- `src/exact.rs`: sparse Lanczos ground-state solver and residual check.
- `src/train.rs`: training loop, SR step, progress samples, and final exact report.
- `src/main.rs`: CLI binary (`--steps`, `--samples`, `--lr`, `--seed`, etc.), human-readable step table, and final summary.

## Error handling and dependencies

- Dependencies: `num-complex` and `rand` (plus `rand_distr` if needed). No deep-learning framework.
- Fallible public constructors/operations return `Result` with typed or well-described errors; no `unwrap()` in library paths.
- No `unsafe` code.

## Testing and verification

- TDD: write and run failing tests before each implementation unit.
- Unit/integration tests: 120 complex parameter count; RBM gradient via finite differences against `log_psi`; local energy vs explicit Hamiltonian matrix action on a state; Lanczos ground energy and residual accuracy vs known limits or small-system analytic checks; linear solver residual; Metropolis chain acceptance and energy convergence; a fast non-ignored test showing energy drops from random initialization; and an `#[ignore]` end-to-end convergence test asserting energy relative error <= 0.004% and overlap >= 99.97% at step 390 with the default seed and 1000 samples (run explicitly in release during verification).
- Commands before completion: `cargo fmt -- --check`, `cargo clippy --all-targets --all-features -- -D warnings`, `cargo test`, `cargo doc --no-deps`, and `cargo run --release` verifying the actual step-390 report.
