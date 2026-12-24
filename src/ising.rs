//! Transverse-field Ising chain in the Pauli-Z computational basis.

use crate::rbm::Rbm;
use num_complex::Complex64;
use std::fmt;

/// Error returned when constructing an invalid Ising model.
#[derive(Debug, Clone, PartialEq)]
pub enum IsingError {
    /// Spin count is outside `1..=20`.
    InvalidSpinCount(usize),
    /// Transverse field is negative or not finite.
    InvalidField(f64),
}

impl fmt::Display for IsingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSpinCount(n) => write!(f, "spin count must be in 1..=20, got {n}"),
            Self::InvalidField(h) => write!(
                f,
                "transverse field must be finite and non-negative, got {h}"
            ),
        }
    }
}

impl std::error::Error for IsingError {}

/// Transverse-field Ising Hamiltonian `H = -sum Z_i Z_j - field * sum X_i`.
#[derive(Debug, Clone)]
pub struct Ising {
    n: usize,
    field: f64,
    periodic: bool,
    bonds: Vec<(usize, usize)>,
}

impl Ising {
    /// Builds a chain Hamiltonian on `n` spins.
    ///
    /// # Errors
    ///
    /// Returns [`IsingError`] if `n` is outside `1..=20` or `field` is invalid.
    pub fn new(n: usize, field: f64, periodic: bool) -> Result<Self, IsingError> {
        if !(1..=20).contains(&n) {
            return Err(IsingError::InvalidSpinCount(n));
        }
        if !field.is_finite() || field < 0.0 {
            return Err(IsingError::InvalidField(field));
        }
        let mut bonds: Vec<(usize, usize)> = (0..n.saturating_sub(1)).map(|i| (i, i + 1)).collect();
        if periodic && n > 1 {
            bonds.push((n - 1, 0));
        }
        Ok(Self {
            n,
            field,
            periodic,
            bonds,
        })
    }

    /// Number of spins.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Whether periodic boundary conditions are used.
    pub fn is_periodic(&self) -> bool {
        self.periodic
    }

    /// Hilbert space dimension `2^n`.
    pub fn dim(&self) -> usize {
        1 << self.n
    }

    /// Returns `+1.0` for bit `site` set and `-1.0` otherwise.
    ///
    /// # Panics
    ///
    /// Panics if `site >= self.n()`.
    pub fn spin(&self, state: usize, site: usize) -> f64 {
        assert!(
            site < self.n,
            "site {site} out of range for {} spins",
            self.n
        );
        if (state >> site) & 1 == 1 { 1.0 } else { -1.0 }
    }

    /// Returns the list of `(i, j)` `Z_i Z_j` bonds.
    pub fn bonds(&self) -> Vec<(usize, usize)> {
        self.bonds.clone()
    }

    /// Diagonal energy `-sum_bonds Z_i Z_j` in basis state `state`.
    pub fn diagonal(&self, state: usize) -> f64 {
        let mut energy = 0.0;
        for &(i, j) in &self.bonds {
            energy -= self.spin(state, i) * self.spin(state, j);
        }
        energy
    }

    /// Basis state index after flipping spin `site`.
    pub fn flipped(&self, state: usize, site: usize) -> usize {
        state ^ (1usize << site)
    }

    /// Applies the real symmetric Hamiltonian matrix to a full real vector.
    ///
    /// # Panics
    ///
    /// Panics if `psi.len() != self.dim()`.
    pub fn apply(&self, psi: &[f64]) -> Vec<f64> {
        assert_eq!(psi.len(), self.dim(), "state vector length mismatch");
        let mut out = vec![0.0; self.dim()];
        for s in 0..self.dim() {
            let mut value = self.diagonal(s) * psi[s];
            for site in 0..self.n {
                value -= self.field * psi[self.flipped(s, site)];
            }
            out[s] = value;
        }
        out
    }

    /// Local energy `E_loc(s) = <s|H|psi> / <s|psi>` for the RBM wavefunction.
    pub fn local_energy(&self, rbm: &Rbm, state: usize) -> Complex64 {
        let log_psi_s = rbm.log_psi(state);
        let mut off_diagonal = Complex64::new(0.0, 0.0);
        for site in 0..self.n {
            let flipped_log_psi = rbm.log_psi(self.flipped(state, site));
            off_diagonal += (flipped_log_psi - log_psi_s).exp();
        }
        Complex64::new(self.diagonal(state), 0.0) + off_diagonal * -self.field
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rbm::Rbm;
    use num_complex::Complex64;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn n2_matches_explicit_pauli_matrix() {
        let field = 0.8;
        let ising = Ising::new(2, field, false).expect("valid 2-spin Ising model");
        assert_eq!(ising.dim(), 4);
        assert_eq!(ising.bonds(), vec![(0, 1)]);
        assert_eq!(Ising::new(4, field, true).unwrap().bonds().len(), 4);

        let mut dense = [[0.0_f64; 4]; 4];
        for s in 0..4 {
            let s0 = if s & 1 == 1 { 1.0 } else { -1.0 };
            let s1 = if s & 2 != 0 { 1.0 } else { -1.0 };
            dense[s][s] -= s0 * s1;
            dense[s ^ 1][s] -= field;
            dense[s ^ 2][s] -= field;
        }

        for state in 0..4 {
            let mut basis = vec![0.0; 4];
            basis[state] = 1.0;
            let got = ising.apply(&basis);
            for row in 0..4 {
                assert!(
                    (got[row] - dense[row][state]).abs() < 1e-12,
                    "state {state}, row {row}: got {got:?}, dense row {row} = {:?}",
                    dense[row]
                );
            }
        }

        let vector = vec![0.3, -0.7, 1.1, 0.2];
        let got = ising.apply(&vector);
        for row in 0..4 {
            let want: f64 = (0..4).map(|col| dense[row][col] * vector[col]).sum();
            assert!((got[row] - want).abs() < 1e-12);
        }
    }

    #[test]
    fn local_energy_matches_full_hamiltonian_ratio() {
        let field = 1.0;
        let ising = Ising::new(4, field, false).expect("valid 4-spin open Ising model");
        assert_eq!(ising.bonds().len(), 3);

        let mut rng = StdRng::seed_from_u64(11);
        let rbm = Rbm::new(4, 3, &mut rng);
        let psi: Vec<Complex64> = (0..ising.dim()).map(|s| rbm.log_psi(s).exp()).collect();
        let re: Vec<f64> = psi.iter().map(|z| z.re).collect();
        let im: Vec<f64> = psi.iter().map(|z| z.im).collect();
        let h_re = ising.apply(&re);
        let h_im = ising.apply(&im);

        for s in 0..ising.dim() {
            let h_psi = Complex64::new(h_re[s], h_im[s]);
            let ratio = h_psi / psi[s];
            let local = ising.local_energy(&rbm, s);
            assert!(
                (ratio - local).norm() < 1e-10,
                "state {s}: {ratio} vs {local}"
            );
        }
    }

    #[test]
    fn constructor_validates_inputs() {
        assert!(Ising::new(0, 1.0, true).is_err());
        assert!(Ising::new(21, 1.0, true).is_err());
        assert!(Ising::new(10, -1.0, true).is_err());
        assert!(Ising::new(10, f64::NAN, true).is_err());
    }
}
