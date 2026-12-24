//! Exact variational metrics used only to report training quality.

use crate::{exact::ExactGround, ising::Ising, rbm::Rbm};
use num_complex::Complex64;

/// Exact diagnostics of an RBM wavefunction against the true ground state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StateMetrics {
    /// Exact expectation `<psi|H|psi> / <psi|psi>` of the current network.
    pub exact_energy: f64,
    /// Fractional excess energy `(E - E_0) / |E_0|`.
    pub relative_error: f64,
    /// Squared wavefunction overlap `|<psi_0|psi>|^2 / (<psi_0|psi_0> <psi|psi>)`.
    pub overlap: f64,
}

/// Evaluates exact variational energy and overlap over all `2^n` basis states.
pub fn evaluate_exact(rbm: &Rbm, ising: &Ising, ground: &ExactGround) -> StateMetrics {
    let dim = ising.dim();
    let logs: Vec<Complex64> = (0..dim).map(|s| rbm.log_psi(s)).collect();
    let max_re = logs.iter().map(|z| z.re).fold(f64::NEG_INFINITY, f64::max);
    let psi: Vec<Complex64> = logs.iter().map(|z| (*z - max_re).exp()).collect();
    let norm: f64 = psi.iter().map(|z| z.norm_sqr()).sum();

    let re: Vec<f64> = psi.iter().map(|z| z.re).collect();
    let im: Vec<f64> = psi.iter().map(|z| z.im).collect();
    let h_re = ising.apply(&re);
    let h_im = ising.apply(&im);
    let exact_energy = (0..dim)
        .map(|s| re[s] * h_re[s] + im[s] * h_im[s])
        .sum::<f64>()
        / norm;

    let amplitude_overlap: Complex64 = psi
        .iter()
        .zip(&ground.state)
        .fold(Complex64::new(0.0, 0.0), |acc, (&z, &g)| acc + z.conj() * g);
    let ground_norm: f64 = ground.state.iter().map(|g| g * g).sum();
    let overlap = amplitude_overlap.norm_sqr() / (norm * ground_norm);
    let relative_error = (exact_energy - ground.energy) / ground.energy.abs();

    StateMetrics {
        exact_energy,
        relative_error,
        overlap,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{exact::ground_state, ising::Ising, rbm::Rbm};
    use num_complex::Complex64;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn exact_energy_satisfies_variational_bound_and_overlap_bounds() {
        let ising = Ising::new(5, 1.0, true).expect("valid Ising");
        let ground = ground_state(&ising, 100, 1e-12).expect("lanczos");
        let mut rng = StdRng::seed_from_u64(21);
        let rbm = Rbm::new(5, 4, &mut rng);

        let metrics = evaluate_exact(&rbm, &ising, &ground);
        assert!(metrics.exact_energy >= ground.energy - 1e-10, "{metrics:?}");
        assert!(metrics.relative_error >= -1e-12, "{metrics:?}");
        assert!(
            metrics.overlap > 0.0 && metrics.overlap <= 1.0 + 1e-12,
            "{metrics:?}"
        );
    }

    #[test]
    fn near_uniform_wavefunction_overlaps_strong_field_ground_state() {
        let ising = Ising::new(5, 100.0, true).expect("valid Ising");
        let ground = ground_state(&ising, 100, 1e-12).expect("lanczos");
        let mut rng = StdRng::seed_from_u64(3);
        let mut rbm = Rbm::new(5, 3, &mut rng);
        rbm.set_parameters(&vec![Complex64::new(0.0, 0.0); rbm.parameter_count()]);

        let metrics = evaluate_exact(&rbm, &ising, &ground);
        assert!(metrics.overlap > 0.99, "overlap {}", metrics.overlap);
        assert!(
            metrics.relative_error < 0.01,
            "rel err {}",
            metrics.relative_error
        );
    }
}
