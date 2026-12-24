//! Variational Monte Carlo ground-state search with a complex neural quantum state.
//!
//! A complex restricted Boltzmann machine ([`rbm::Rbm`]) with 10 visible spins and
//! 10 hidden units represents 1024 amplitudes with exactly 120 complex numbers:
//! 100 complex weights, 10 visible biases, and 10 hidden biases.
//!
//! Training uses only variational Monte Carlo energy minimization on the 10-spin
//! transverse-field Ising Hamiltonian (`-J sum Z_i Z_{i+1} - h sum X_i`, `J = h = 1`):
//!
//! 1. Metropolis chains sample 1000 spin configurations from `|psi(s)|^2`.
//! 2. Local energies `E_loc(s) = <s|H|psi> / <s|psi>` and log-derivatives `O_k(s)` are evaluated.
//! 3. Stochastic reconfiguration solves `(Q + lambda I) delta = F` and updates the weights.
//!
//! Exact Lanczos diagonalization runs once before training solely to report energy
//! error and wavefunction overlap. Exact amplitudes never enter the gradients.
//!
//! # Examples
//!
//! ```no_run
//! use neural_quantum_state::train::{TrainConfig, train};
//!
//! # fn main() -> Result<(), neural_quantum_state::train::TrainError> {
//! let result = train(&TrainConfig::default())?;
//! println!("overlap: {}", result.final_metrics.overlap);
//! # Ok(())
//! # }
//! ```

pub mod diagnostics;
pub mod exact;
pub mod ising;
pub mod linalg;
pub mod rbm;
pub mod sampler;
pub mod train;

pub use num_complex::Complex64;
