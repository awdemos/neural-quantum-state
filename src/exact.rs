//! Exact ground-state reference via Lanczos with full reorthogonalization.

use crate::ising::Ising;
use std::fmt;

/// Exact ground-state energy and normalized real eigenvector.
#[derive(Debug, Clone)]
pub struct ExactGround {
    /// Ground-state energy eigenvalue.
    pub energy: f64,
    /// Normalized ground-state amplitudes in computational basis order.
    pub state: Vec<f64>,
    /// Euclidean norm of `H v - E v` at termination.
    pub residual: f64,
    /// Number of Lanczos iterations used.
    pub iterations: usize,
}

/// Error returned when the Lanczos ground-state solver does not converge.
#[derive(Debug, Clone, PartialEq)]
pub enum ExactError {
    /// Lanczos reached its iteration budget without reaching tolerance.
    NotConverged {
        /// Iterations attempted.
        iterations: usize,
        /// Best residual observed before giving up.
        best_residual: f64,
    },
    /// Internal symmetric tridiagonal eigendecomposition failed to converge.
    JacobiNotConverged,
}

impl fmt::Display for ExactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotConverged {
                iterations,
                best_residual,
            } => write!(
                f,
                "lanczos did not converge after {iterations} iterations (best residual {best_residual:.3e})"
            ),
            Self::JacobiNotConverged => write!(f, "jacobi eigenvalue iteration did not converge"),
        }
    }
}

impl std::error::Error for ExactError {}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Computes the exact ground state for diagnostics only (never used by training gradients).
///
/// # Errors
///
/// Returns [`ExactError`] if `max_iter` is reached before the Ritz residual drops below `tol`.
pub fn ground_state(ising: &Ising, max_iter: usize, tol: f64) -> Result<ExactGround, ExactError> {
    let dim = ising.dim();
    if max_iter == 0 {
        return Err(ExactError::NotConverged {
            iterations: 0,
            best_residual: f64::INFINITY,
        });
    }

    let q0_scale = 1.0 / (dim as f64).sqrt();
    let mut basis = vec![vec![q0_scale; dim]];
    let mut alphas: Vec<f64> = Vec::with_capacity(max_iter);
    let mut betas: Vec<f64> = Vec::with_capacity(max_iter);
    let mut best_residual = f64::INFINITY;

    let build_candidate = |m: usize, alphas: &[f64], betas: &[f64], basis: &[Vec<f64>]| {
        let mut tri = vec![0.0; m * m];
        for i in 0..m {
            tri[i * m + i] = alphas[i];
        }
        for i in 0..m.saturating_sub(1) {
            tri[i * m + i + 1] = betas[i];
            tri[(i + 1) * m + i] = betas[i];
        }
        let (_, u) = symmetric_lowest_eigenpair(&tri, m)?;
        let mut v = vec![0.0; dim];
        for (k, basis_vec) in basis.iter().take(m).enumerate() {
            for (acc, &q) in v.iter_mut().zip(basis_vec) {
                *acc += u[k] * q;
            }
        }
        let norm = dot(&v, &v).sqrt();
        for x in &mut v {
            *x /= norm;
        }
        let hv = ising.apply(&v);
        let energy = dot(&v, &hv);
        let residual = hv
            .iter()
            .zip(&v)
            .map(|(a, b)| (a - energy * b).powi(2))
            .sum::<f64>()
            .sqrt();
        Ok((energy, v, residual))
    };

    for j in 0..max_iter {
        let mut w = ising.apply(&basis[j]);
        let alpha = dot(&basis[j], &w);
        alphas.push(alpha);
        for k in 0..dim {
            w[k] -= alpha * basis[j][k];
        }
        if j > 0 {
            let beta_prev = betas[j - 1];
            for k in 0..dim {
                w[k] -= beta_prev * basis[j - 1][k];
            }
        }

        for _ in 0..2 {
            for prev in basis.iter().take(j + 1) {
                let proj = dot(prev, &w);
                for (x, &q) in w.iter_mut().zip(prev) {
                    *x -= proj * q;
                }
            }
        }

        let beta = dot(&w, &w).sqrt();
        betas.push(beta);
        let m = j + 1;

        if m >= 2 && (m % 8 == 0 || beta < 1e-12 || m == max_iter) {
            let (energy, v, residual) = build_candidate(m, &alphas, &betas, &basis)?;
            best_residual = best_residual.min(residual);
            if residual < tol || beta < 1e-13 {
                return Ok(ExactGround {
                    energy,
                    state: v,
                    residual,
                    iterations: m,
                });
            }
        }

        if beta < 1e-14 {
            break;
        }
        let next: Vec<f64> = w.into_iter().map(|x| x / beta).collect();
        basis.push(next);
    }

    let m = alphas.len();
    let (energy, v, residual) = build_candidate(m, &alphas, &betas, &basis)?;
    best_residual = best_residual.min(residual);
    if residual < tol {
        Ok(ExactGround {
            energy,
            state: v,
            residual,
            iterations: m,
        })
    } else {
        Err(ExactError::NotConverged {
            iterations: m,
            best_residual,
        })
    }
}

pub(crate) fn symmetric_lowest_eigenpair(
    matrix: &[f64],
    n: usize,
) -> Result<(f64, Vec<f64>), ExactError> {
    let mut a = matrix.to_vec();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    let mut converged = n <= 1;
    for _ in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|i| ((i + 1)..n).map(move |j| (i, j)))
            .map(|(i, j)| a[i * n + j] * a[i * n + j])
            .sum::<f64>()
            .sqrt();
        if off < 1e-13 {
            converged = true;
            break;
        }

        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-16 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for k in 0..n {
                    if k != p && k != q {
                        let akp = a[k * n + p];
                        let akq = a[k * n + q];
                        let new_kp = c * akp - s * akq;
                        let new_kq = s * akp + c * akq;
                        a[k * n + p] = new_kp;
                        a[p * n + k] = new_kp;
                        a[k * n + q] = new_kq;
                        a[q * n + k] = new_kq;
                    }
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }

    if !converged {
        return Err(ExactError::JacobiNotConverged);
    }
    let min_idx = (0..n)
        .min_by(|&i, &j| a[i * n + i].total_cmp(&a[j * n + j]))
        .ok_or(ExactError::JacobiNotConverged)?;
    let eigenvector: Vec<f64> = (0..n).map(|i| v[i * n + min_idx]).collect();
    Ok((a[min_idx * n + min_idx], eigenvector))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ising::Ising;

    #[test]
    fn lanczos_matches_full_dense_jacobi_on_small_chain() {
        let ising = Ising::new(5, 1.0, true).expect("valid Ising");
        let dim = ising.dim();
        let mut dense = vec![0.0; dim * dim];
        for col in 0..dim {
            let mut basis = vec![0.0; dim];
            basis[col] = 1.0;
            let col_vec = ising.apply(&basis);
            for row in 0..dim {
                dense[row * dim + col] = col_vec[row];
            }
        }
        let (dense_e, _) = symmetric_lowest_eigenpair(&dense, dim).expect("jacobi converges");

        let ground = ground_state(&ising, 80, 1e-12).expect("lanczos converges");
        assert!(
            (ground.energy - dense_e).abs() < 1e-10,
            "{ground:?} vs {dense_e}"
        );
        assert!(ground.residual < 1e-11, "residual {}", ground.residual);
        let h_psi = ising.apply(&ground.state);
        let residual_norm: f64 = h_psi
            .iter()
            .zip(&ground.state)
            .map(|(a, b)| (a - ground.energy * b).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(residual_norm < 1e-11);
    }

    #[test]
    fn ten_spin_critical_ground_state_is_positive_and_normalized() {
        let ising = Ising::new(10, 1.0, true).expect("valid Ising");
        let ground = ground_state(&ising, 200, 1e-11).expect("lanczos converges");
        assert!(
            ground.energy < -12.0 && ground.energy > -14.0,
            "E0 = {}",
            ground.energy
        );
        assert!(ground.residual < 1e-11);
        assert!(ground.state.len() == 1024);
        assert!(ground.state.iter().all(|x| *x > 0.0));
        let norm: f64 = ground.state.iter().map(|x| x * x).sum();
        assert!((norm - 1.0).abs() < 1e-12);
    }

    #[test]
    fn strong_field_limit_matches_polarized_x_state() {
        let field = 20.0;
        let ising = Ising::new(4, field, true).expect("valid Ising");
        let ground = ground_state(&ising, 100, 1e-11).expect("lanczos converges");
        assert!(
            (ground.energy - (-80.05)).abs() < 0.01,
            "E0 = {}",
            ground.energy
        );
        let uniform_overlap: f64 = ground.state.iter().sum::<f64>() / (16.0_f64).sqrt();
        assert!(uniform_overlap.abs() > 0.999, "overlap {uniform_overlap}");
    }
}
