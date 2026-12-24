//! Variational Monte Carlo training with complex stochastic reconfiguration.

use crate::{
    diagnostics::{StateMetrics, evaluate_exact},
    exact::{ExactError, ExactGround, ground_state},
    ising::{Ising, IsingError},
    linalg::{LinalgError, solve_complex},
    rbm::Rbm,
    sampler::{MetropolisSampler, SamplerError},
};
use num_complex::Complex64;
use rand::{SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use std::fmt;

/// Configuration for a variational Monte Carlo training run.
#[derive(Debug, Clone)]
pub struct TrainConfig {
    /// Number of weight-update steps (default 390).
    pub steps: usize,
    /// Spin configurations sampled per step (default 1000).
    pub samples: usize,
    /// Parallel Metropolis chains (default 50).
    pub chains: usize,
    /// Sweeps between sample batches (default 2).
    pub sweeps_per_sample: usize,
    /// Initial stochastic reconfiguration step size.
    pub learning_rate: f64,
    /// Final stochastic reconfiguration step size (linear interpolation across steps).
    pub final_learning_rate: f64,
    /// Initial diagonal regularization added to the quantum geometric tensor.
    pub diagonal_shift: f64,
    /// Final diagonal regularization (linear interpolation across steps).
    pub final_diagonal_shift: f64,
    /// Seed for both RBM initialization and Markov chains.
    pub seed: u64,
    /// Transverse field strength `h` (default 1.0).
    pub field: f64,
    /// Periodic boundary conditions when true (default true).
    pub periodic: bool,
    /// Exact report interval in steps (default 10); final step always reported.
    pub report_every: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            steps: 390,
            samples: 1000,
            chains: 50,
            sweeps_per_sample: 2,
            learning_rate: 0.1,
            final_learning_rate: 0.005,
            diagonal_shift: 0.003,
            final_diagonal_shift: 0.001,
            seed: 42,
            field: 1.0,
            periodic: true,
            report_every: 10,
        }
    }
}

/// Progress snapshot at a reported training step.
#[derive(Debug, Clone)]
pub struct StepReport {
    /// Completed update count (1-indexed).
    pub step: usize,
    /// Mean Monte Carlo local energy for this step's samples.
    pub sampled_energy: f64,
    /// Exact variational energy, relative error, and overlap.
    pub metrics: StateMetrics,
}

/// Final output of a training run.
#[derive(Debug, Clone)]
pub struct TrainingResult {
    /// Trained complex RBM.
    pub rbm: Rbm,
    /// Exact ground-state reference computed before training.
    pub ground: ExactGround,
    /// Progress reports at the configured reporting steps.
    pub history: Vec<StepReport>,
    /// Exact metrics of `rbm` after all updates.
    pub final_metrics: StateMetrics,
    /// Number of weight updates performed (`config.steps`).
    pub final_step: usize,
}

/// Error returned when training setup or an SR linear solve fails.
#[derive(Debug)]
pub enum TrainError {
    /// Invalid training hyperparameter.
    InvalidConfig(&'static str),
    /// Hamiltonian construction error.
    Ising(IsingError),
    /// Sampler construction error.
    Sampler(SamplerError),
    /// Exact ground-state solver error.
    Exact(ExactError),
    /// Linear solver error in stochastic reconfiguration.
    Linalg(LinalgError),
}

impl fmt::Display for TrainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid training configuration: {msg}"),
            Self::Ising(e) => write!(f, "ising model error: {e}"),
            Self::Sampler(e) => write!(f, "sampler error: {e}"),
            Self::Exact(e) => write!(f, "exact reference error: {e}"),
            Self::Linalg(e) => write!(f, "sr linear solve error: {e}"),
        }
    }
}

impl std::error::Error for TrainError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidConfig(_) => None,
            Self::Ising(e) => Some(e),
            Self::Sampler(e) => Some(e),
            Self::Exact(e) => Some(e),
            Self::Linalg(e) => Some(e),
        }
    }
}

impl From<IsingError> for TrainError {
    fn from(e: IsingError) -> Self {
        Self::Ising(e)
    }
}

impl From<SamplerError> for TrainError {
    fn from(e: SamplerError) -> Self {
        Self::Sampler(e)
    }
}

impl From<ExactError> for TrainError {
    fn from(e: ExactError) -> Self {
        Self::Exact(e)
    }
}

impl From<LinalgError> for TrainError {
    fn from(e: LinalgError) -> Self {
        Self::Linalg(e)
    }
}

/// Runs training without callbacks.
///
/// # Errors
///
/// Returns [`TrainError`] on invalid settings or solver failures.
pub fn train(config: &TrainConfig) -> Result<TrainingResult, TrainError> {
    train_with_callback(config, |_| {})
}

/// Runs variational Monte Carlo training, calling `on_report` at reported steps.
///
/// Gradients use only sampled local energies and log-derivatives. Exact ground-state
/// amplitudes are used solely by `evaluate_exact` to build progress diagnostics.
///
/// # Errors
///
/// Returns [`TrainError`] on invalid settings, non-converged exact reference, or
/// singular SR matrices.
pub fn train_with_callback(
    config: &TrainConfig,
    mut on_report: impl FnMut(&StepReport),
) -> Result<TrainingResult, TrainError> {
    if config.samples == 0 {
        return Err(TrainError::InvalidConfig("samples must be positive"));
    }
    if config.chains == 0 || config.sweeps_per_sample == 0 {
        return Err(TrainError::InvalidConfig(
            "chains and sweeps_per_sample must be positive",
        ));
    }
    if !config.learning_rate.is_finite()
        || config.learning_rate <= 0.0
        || !config.final_learning_rate.is_finite()
        || config.final_learning_rate <= 0.0
    {
        return Err(TrainError::InvalidConfig(
            "learning rates must be finite and positive",
        ));
    }
    if !config.diagonal_shift.is_finite()
        || config.diagonal_shift < 0.0
        || !config.final_diagonal_shift.is_finite()
        || config.final_diagonal_shift < 0.0
    {
        return Err(TrainError::InvalidConfig(
            "diagonal shifts must be finite and non-negative",
        ));
    }

    let ising = Ising::new(10, config.field, config.periodic)?;
    let ground = ground_state(&ising, 200, 1e-12)?;
    let mut rng = StdRng::seed_from_u64(config.seed);
    let mut rbm = Rbm::new(10, 10, &mut rng);
    let p = rbm.parameter_count();
    let mut sampler = MetropolisSampler::new(
        config.chains,
        config.sweeps_per_sample,
        config.seed ^ 0x9E37_79B9_7F4A_7C15,
        10,
    )?;

    let mut history = Vec::new();
    let mut final_metrics = evaluate_exact(&rbm, &ising, &ground);

    for step in 1..=config.steps {
        let fraction = if config.steps > 1 {
            (step - 1) as f64 / (config.steps - 1) as f64
        } else {
            1.0
        };
        let learning_rate =
            config.learning_rate + (config.final_learning_rate - config.learning_rate) * fraction;
        let diagonal_shift = config.diagonal_shift
            + (config.final_diagonal_shift - config.diagonal_shift) * fraction;

        let sampled_states = sampler.sample_batch(&rbm, config.samples);
        let m = sampled_states.len();
        let m_f64 = m as f64;

        let mut energies = Vec::with_capacity(m);
        let mut o_major = vec![Complex64::new(0.0, 0.0); p * m];
        let mut oc_major = vec![Complex64::new(0.0, 0.0); p * m];

        for (s_idx, &state) in sampled_states.iter().enumerate() {
            energies.push(ising.local_energy(&rbm, state));
            let derivs = rbm.log_derivatives(state);
            for k in 0..p {
                o_major[k * m + s_idx] = derivs[k];
                oc_major[k * m + s_idx] = derivs[k].conj();
            }
        }

        let mean_e: Complex64 = energies.iter().sum::<Complex64>() / m_f64;
        let mean_o: Vec<Complex64> = (0..p)
            .map(|k| {
                o_major[k * m..(k + 1) * m]
                    .iter()
                    .sum::<Complex64>()
                    / m_f64
            })
            .collect();
        let mean_o_conj: Vec<Complex64> = mean_o.iter().map(|z| z.conj()).collect();

        let force: Vec<Complex64> = (0..p)
            .into_par_iter()
            .map(|k| {
                let oc_row = &oc_major[k * m..(k + 1) * m];
                let cross: Complex64 = oc_row
                    .iter()
                    .zip(&energies)
                    .map(|(&o, &e)| o * e)
                    .sum();
                cross / m_f64 - mean_o_conj[k] * mean_e
            })
            .collect();

        let rows: Vec<Vec<Complex64>> = (0..p)
            .into_par_iter()
            .map(|k| {
                let oc_row = &oc_major[k * m..(k + 1) * m];
                let mut row = vec![Complex64::new(0.0, 0.0); p];
                for l in k..p {
                    let o_row = &o_major[l * m..(l + 1) * m];
                    let dot: Complex64 = oc_row
                        .iter()
                        .zip(o_row)
                        .map(|(&a, &b)| a * b)
                        .sum();
                    row[l] = dot / m_f64 - mean_o_conj[k] * mean_o[l];
                }
                row
            })
            .collect();

        let mut q = vec![Complex64::new(0.0, 0.0); p * p];
        for k in 0..p {
            for l in k..p {
                q[k * p + l] = rows[k][l];
                q[l * p + k] = rows[k][l].conj();
            }
            q[k * p + k] += diagonal_shift;
        }

        let delta = solve_complex(&q, p, &force)?;
        let mut params = rbm.parameters();
        for k in 0..p {
            params[k] -= delta[k] * learning_rate;
        }
        rbm.set_parameters(&params);

        let should_report = (config.report_every > 0 && step % config.report_every == 0)
            || step == config.steps;
        if should_report {
            let metrics = evaluate_exact(&rbm, &ising, &ground);
            let report = StepReport {
                step,
                sampled_energy: mean_e.re,
                metrics,
            };
            if step == config.steps {
                final_metrics = metrics;
            }
            on_report(&report);
            history.push(report);
        }
    }

    Ok(TrainingResult {
        rbm,
        ground,
        history,
        final_metrics,
        final_step: config.steps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sr_reduces_energy_quickly_on_small_chain() {
        let config = TrainConfig {
            steps: 30,
            samples: 600,
            chains: 20,
            sweeps_per_sample: 1,
            field: 1.0,
            periodic: true,
            report_every: 5,
            ..TrainConfig::default()
        };
        let initial = {
            let mut cfg0 = config.clone();
            cfg0.steps = 0;
            train(&cfg0).expect("initial state evaluation")
        };
        let result = train(&config).expect("short training run");
        assert_eq!(result.final_step, 30);
        assert_eq!(result.history.last().map(|r| r.step), Some(30));
        assert!(
            result.final_metrics.exact_energy < initial.final_metrics.exact_energy,
            "initial {} -> final {}",
            initial.final_metrics.exact_energy,
            result.final_metrics.exact_energy
        );
        assert!(
            result.final_metrics.relative_error < 0.01,
            "{:?}",
            result.final_metrics
        );
    }

    #[test]
    fn report_steps_and_parameter_count_are_correct() {
        let config = TrainConfig {
            steps: 5,
            samples: 200,
            chains: 10,
            sweeps_per_sample: 1,
            report_every: 2,
            ..TrainConfig::default()
        };
        let result = train(&config).expect("training run");
        assert_eq!(result.rbm.parameter_count(), 120);
        assert_eq!(
            result.history.iter().map(|r| r.step).collect::<Vec<_>>(),
            vec![2, 4, 5]
        );
        assert_eq!(result.final_step, 5);
    }

    #[test]
    #[ignore = "full 390-step convergence benchmark"]
    fn converges_to_ground_state_at_390_steps() {
        let result = train(&TrainConfig::default()).expect("default training converges");
        let m = result.final_metrics;
        println!(
            "E0 = {:.12}, E = {:.12}, rel_err_pct = {:.6}%, overlap_pct = {:.6}%",
            result.ground.energy,
            m.exact_energy,
            m.relative_error * 100.0,
            m.overlap * 100.0
        );
        assert!(
            m.relative_error <= 0.00004,
            "relative error {} exceeds 0.004%",
            m.relative_error
        );
        assert!(m.overlap >= 0.9997, "overlap {} below 99.97%", m.overlap);
    }
}
