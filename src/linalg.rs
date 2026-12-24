//! Dense complex linear algebra helpers.

use num_complex::Complex64;
use std::fmt;

/// Error from the complex linear solver.
#[derive(Debug, Clone, PartialEq)]
pub enum LinalgError {
    /// Matrix or right-hand side slice length does not match `n`.
    DimensionMismatch,
    /// Matrix is singular to numerical precision.
    SingularMatrix,
}

impl fmt::Display for LinalgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch => write!(f, "matrix or rhs dimensions do not match n"),
            Self::SingularMatrix => write!(f, "linear system matrix is singular"),
        }
    }
}

impl std::error::Error for LinalgError {}

/// Solves `A x = b` for a flat row-major complex `n x n` matrix using Gaussian elimination.
///
/// # Errors
///
/// Returns [`LinalgError::DimensionMismatch`] for inconsistent slice lengths or
/// [`LinalgError::SingularMatrix`] when a pivot is numerically zero.
pub fn solve_complex(
    matrix: &[Complex64],
    n: usize,
    rhs: &[Complex64],
) -> Result<Vec<Complex64>, LinalgError> {
    if matrix.len() != n * n || rhs.len() != n {
        return Err(LinalgError::DimensionMismatch);
    }
    if n == 0 {
        return Ok(Vec::new());
    }

    let mut a = matrix.to_vec();
    let mut b = rhs.to_vec();
    let scale = a.iter().map(|z| z.norm()).fold(0.0_f64, f64::max).max(1.0);
    let tol = 1e-13 * scale;

    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_norm = a[col * n + col].norm();
        for r in (col + 1)..n {
            let candidate = a[r * n + col].norm();
            if candidate > pivot_norm {
                pivot_norm = candidate;
                pivot_row = r;
            }
        }
        if pivot_norm < tol {
            return Err(LinalgError::SingularMatrix);
        }
        if pivot_row != col {
            for k in col..n {
                a.swap(col * n + k, pivot_row * n + k);
            }
            b.swap(col, pivot_row);
        }

        let pivot = a[col * n + col];
        let b_pivot = b[col];
        for r in (col + 1)..n {
            let factor = a[r * n + col] / pivot;
            if factor.norm_sqr() == 0.0 {
                continue;
            }
            let (above, below) = a.split_at_mut(r * n);
            let pivot_slice = &above[col * n..(col + 1) * n];
            let target = &mut below[..n];
            target[col] = Complex64::new(0.0, 0.0);
            for k in (col + 1)..n {
                target[k] -= factor * pivot_slice[k];
            }
            b[r] -= factor * b_pivot;
        }
    }

    let mut x = vec![Complex64::new(0.0, 0.0); n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for k in (i + 1)..n {
            sum -= a[i * n + k] * x[k];
        }
        x[i] = sum / a[i * n + i];
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex64 as C;

    #[test]
    fn solves_complex_3x3_system() {
        let matrix = [
            C::new(2.0, 1.0),
            C::new(-1.0, 0.5),
            C::new(0.3, -0.2),
            C::new(0.0, -1.0),
            C::new(1.5, 0.0),
            C::new(2.0, 2.0),
            C::new(-0.4, 0.1),
            C::new(0.2, 0.7),
            C::new(3.0, -1.0),
        ];
        let expected = vec![C::new(1.0, 1.0), C::new(-2.0, 0.5), C::new(0.3, -0.7)];
        let rhs: Vec<C> = (0..3)
            .map(|r| {
                (0..3).fold(C::new(0.0, 0.0), |acc, c| {
                    acc + matrix[r * 3 + c] * expected[c]
                })
            })
            .collect();

        let got = solve_complex(&matrix, 3, &rhs).expect("nonsingular system");
        for k in 0..3 {
            assert!((got[k] - expected[k]).norm() < 1e-12, "index {k}: {got:?}");
        }
    }

    #[test]
    fn rejects_singular_and_bad_dimensions() {
        let singular = [
            C::new(1.0, 0.0),
            C::new(2.0, 0.0),
            C::new(2.0, 0.0),
            C::new(4.0, 0.0),
        ];
        let rhs = [C::new(1.0, 0.0), C::new(2.0, 0.0)];
        assert!(solve_complex(&singular, 2, &rhs).is_err());
        assert!(solve_complex(&singular, 3, &rhs).is_err());
    }
}
