//! Complex restricted Boltzmann machine wavefunction.

use num_complex::Complex64;
use rand::Rng;

/// Holomorphic complex RBM parameterization of a spin wavefunction.
///
/// Parameters are ordered as visible biases `a`, hidden biases `b`, then
/// row-major weights `W` (visible index outer, hidden index inner).
#[derive(Debug, Clone)]
pub struct Rbm {
    n_visible: usize,
    n_hidden: usize,
    visible_bias: Vec<Complex64>,
    hidden_bias: Vec<Complex64>,
    weights: Vec<Complex64>,
}

impl Rbm {
    /// Creates an RBM with small random complex parameters drawn from `rng`.
    pub fn new(n_visible: usize, n_hidden: usize, rng: &mut impl Rng) -> Self {
        assert!(n_visible > 0, "visible unit count must be positive");
        assert!(n_hidden > 0, "hidden unit count must be positive");
        fn random_param<R: Rng + ?Sized>(rng: &mut R) -> Complex64 {
            Complex64::new(
                rng.gen_range(-0.05_f64..0.05),
                rng.gen_range(-0.05_f64..0.05),
            )
        }
        Self {
            n_visible,
            n_hidden,
            visible_bias: (0..n_visible).map(|_| random_param(rng)).collect(),
            hidden_bias: (0..n_hidden).map(|_| random_param(rng)).collect(),
            weights: (0..n_visible * n_hidden)
                .map(|_| random_param(rng))
                .collect(),
        }
    }

    /// Number of visible spin units.
    pub fn n_visible(&self) -> usize {
        self.n_visible
    }

    /// Number of hidden units.
    pub fn n_hidden(&self) -> usize {
        self.n_hidden
    }

    /// Total number of complex parameters (`n_visible * n_hidden + n_visible + n_hidden`).
    pub fn parameter_count(&self) -> usize {
        self.weights.len() + self.visible_bias.len() + self.hidden_bias.len()
    }

    /// Returns a flat copy of all complex parameters in canonical order.
    pub fn parameters(&self) -> Vec<Complex64> {
        let mut out = Vec::with_capacity(self.parameter_count());
        out.extend_from_slice(&self.visible_bias);
        out.extend_from_slice(&self.hidden_bias);
        out.extend_from_slice(&self.weights);
        out
    }

    /// Replaces parameters from a flat slice in canonical order.
    ///
    /// # Panics
    ///
    /// Panics if `params.len() != self.parameter_count()`.
    pub fn set_parameters(&mut self, params: &[Complex64]) {
        let expected = self.parameter_count();
        assert_eq!(
            params.len(),
            expected,
            "parameter slice length must equal {expected}, got {}",
            params.len()
        );
        let a_end = self.n_visible;
        let b_end = a_end + self.n_hidden;
        self.visible_bias.copy_from_slice(&params[..a_end]);
        self.hidden_bias.copy_from_slice(&params[a_end..b_end]);
        self.weights.copy_from_slice(&params[b_end..]);
    }

    /// Returns `log psi(s)` for basis state bits encoding `s_i = +1` (bit 1) or `-1` (bit 0).
    pub fn log_psi(&self, state: usize) -> Complex64 {
        let mut visible_term = Complex64::new(0.0, 0.0);
        let mut fields = vec![Complex64::new(0.0, 0.0); self.n_hidden];
        for (i, &bias) in self.visible_bias.iter().enumerate() {
            let w_row = &self.weights[i * self.n_hidden..(i + 1) * self.n_hidden];
            if (state >> i) & 1 == 1 {
                visible_term += bias;
                for (field, &w) in fields.iter_mut().zip(w_row) {
                    *field += w;
                }
            } else {
                visible_term -= bias;
                for (field, &w) in fields.iter_mut().zip(w_row) {
                    *field -= w;
                }
            }
        }

        let mut sum = visible_term;
        for (j, field) in fields.into_iter().enumerate() {
            let theta = self.hidden_bias[j] + field;
            sum += (theta.cosh() * 2.0).ln();
        }
        sum
    }

    /// Returns complex derivatives `d log psi / d theta_k` in canonical parameter order.
    pub fn log_derivatives(&self, state: usize) -> Vec<Complex64> {
        let mut out = Vec::with_capacity(self.parameter_count());
        let mut fields = self.hidden_bias.clone();
        for i in 0..self.n_visible {
            let sign = if (state >> i) & 1 == 1 { 1.0 } else { -1.0 };
            out.push(Complex64::new(sign, 0.0));
            for (field, &w) in fields
                .iter_mut()
                .zip(&self.weights[i * self.n_hidden..(i + 1) * self.n_hidden])
            {
                *field += sign * w;
            }
        }

        let tanh_fields: Vec<Complex64> = fields.into_iter().map(|theta| theta.tanh()).collect();
        out.extend_from_slice(&tanh_fields);
        for i in 0..self.n_visible {
            let sign = if (state >> i) & 1 == 1 { 1.0 } else { -1.0 };
            for &t in &tanh_fields {
                out.push(sign * t);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn parameter_count_is_120_for_10_by_10() {
        let mut rng = StdRng::seed_from_u64(1);
        let rbm = Rbm::new(10, 10, &mut rng);
        assert_eq!(rbm.n_visible(), 10);
        assert_eq!(rbm.n_hidden(), 10);
        assert_eq!(rbm.parameter_count(), 120);
        assert_eq!(rbm.parameters().len(), 120);
        assert_eq!(rbm.visible_bias.len(), 10);
        assert_eq!(rbm.hidden_bias.len(), 10);
        assert_eq!(rbm.weights.len(), 100);
    }

    #[test]
    fn log_derivatives_match_finite_differences() {
        let mut rng = StdRng::seed_from_u64(7);
        let rbm = Rbm::new(4, 3, &mut rng);
        let eps = 1e-6;
        let base_params = rbm.parameters();

        for state in [0usize, 1, 3, 5, 7, 11, 15] {
            let derivatives = rbm.log_derivatives(state);
            assert_eq!(derivatives.len(), rbm.parameter_count());

            for k in 0..base_params.len() {
                let mut plus = base_params.clone();
                plus[k] += Complex64::new(eps, 0.0);
                let mut minus = base_params.clone();
                minus[k] -= Complex64::new(eps, 0.0);

                let mut plus_rbm = rbm.clone();
                plus_rbm.set_parameters(&plus);
                let mut minus_rbm = rbm.clone();
                minus_rbm.set_parameters(&minus);

                let numeric = (plus_rbm.log_psi(state) - minus_rbm.log_psi(state)) / (2.0 * eps);
                let analytic = derivatives[k];
                assert!(
                    (numeric - analytic).norm() < 1e-7,
                    "parameter {k}, state {state}: numeric {numeric}, analytic {analytic}"
                );
            }
        }
    }

    #[test]
    fn spin_convention_maps_bits_to_plus_minus_one() {
        let mut rng = StdRng::seed_from_u64(3);
        let mut rbm = Rbm::new(3, 2, &mut rng);
        rbm.set_parameters(&vec![Complex64::new(0.0, 0.0); rbm.parameter_count()]);
        let expected = 4.0_f64.ln();
        for state in 0..8 {
            assert!((rbm.log_psi(state).re - expected).abs() < 1e-12);
            assert_eq!(rbm.log_psi(state).im, 0.0);
        }

        let mut params = vec![Complex64::new(0.0, 0.0); rbm.parameter_count()];
        params[0] = Complex64::new(0.7, -0.2);
        params[2] = Complex64::new(-0.3, 0.1);
        rbm.set_parameters(&params);
        let expected = Complex64::new(0.7 - 0.3, -0.2 + 0.1) + Complex64::new(4.0_f64.ln(), 0.0);
        assert!((rbm.log_psi(0b101) - expected).norm() < 1e-12);
    }
}
