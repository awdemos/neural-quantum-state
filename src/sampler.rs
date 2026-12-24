//! Metropolis Markov-chain sampler for Born probabilities `|psi(s)|^2`.

use crate::rbm::Rbm;
use num_complex::Complex64;
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::fmt;

/// Error from constructing a Metropolis sampler.
#[derive(Debug, Clone, PartialEq)]
pub enum SamplerError {
    /// Chain count must be positive.
    InvalidChainCount(usize),
    /// Sweeps per sample batch must be positive.
    InvalidSweeps(usize),
    /// Spin count must be in `1..=20`.
    InvalidSpinCount(usize),
}

impl fmt::Display for SamplerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidChainCount(n) => write!(f, "chain count must be positive, got {n}"),
            Self::InvalidSweeps(n) => write!(f, "sweeps per sample must be positive, got {n}"),
            Self::InvalidSpinCount(n) => write!(f, "spin count must be in 1..=20, got {n}"),
        }
    }
}

impl std::error::Error for SamplerError {}

/// Parallel Metropolis chains with single-spin-flip proposals.
#[derive(Debug)]
pub struct MetropolisSampler {
    n: usize,
    chains: Vec<usize>,
    rng: StdRng,
    sweeps_per_sample: usize,
    burned_in: bool,
}

impl MetropolisSampler {
    /// Creates seeded parallel chains over `n` spins.
    ///
    /// # Errors
    ///
    /// Returns [`SamplerError`] for non-positive chain/sweep counts or invalid `n`.
    pub fn new(
        chain_count: usize,
        sweeps_per_sample: usize,
        seed: u64,
        n: usize,
    ) -> Result<Self, SamplerError> {
        if chain_count == 0 {
            return Err(SamplerError::InvalidChainCount(chain_count));
        }
        if sweeps_per_sample == 0 {
            return Err(SamplerError::InvalidSweeps(sweeps_per_sample));
        }
        if !(1..=20).contains(&n) {
            return Err(SamplerError::InvalidSpinCount(n));
        }
        let mut rng = StdRng::seed_from_u64(seed);
        let dim = 1usize << n;
        let chains = (0..chain_count).map(|_| rng.gen_range(0..dim)).collect();
        Ok(Self {
            n,
            chains,
            rng,
            sweeps_per_sample,
            burned_in: false,
        })
    }

    /// Draws `count` spin configurations from the current RBM's Born distribution.
    pub fn sample_batch(&mut self, rbm: &Rbm, count: usize) -> Vec<usize> {
        if count == 0 {
            return Vec::new();
        }
        assert_eq!(
            rbm.n_visible(),
            self.n,
            "RBM visible count must match sampler spin count"
        );

        if !self.burned_in {
            self.run_sweeps(rbm, 10);
            self.burned_in = true;
        }

        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            self.run_sweeps(rbm, self.sweeps_per_sample);
            for &state in &self.chains {
                if out.len() == count {
                    break;
                }
                out.push(state);
            }
        }
        out
    }

    fn run_sweeps(&mut self, rbm: &Rbm, sweeps: usize) {
        let mut log_psis: Vec<Complex64> = self.chains.iter().map(|&s| rbm.log_psi(s)).collect();
        let proposals_per_sweep = self.n * self.chains.len();

        for _ in 0..sweeps {
            for _ in 0..proposals_per_sweep {
                let chain = self.rng.gen_range(0..self.chains.len());
                let site = self.rng.gen_range(0..self.n);
                let current = self.chains[chain];
                let candidate = current ^ (1usize << site);
                let log_psi_candidate = rbm.log_psi(candidate);
                let log_ratio_sq = 2.0 * (log_psi_candidate - log_psis[chain]).re;
                if log_ratio_sq >= 0.0
                    || self.rng.gen_range(0.0_f64..1.0).ln() < log_ratio_sq
                {
                    self.chains[chain] = candidate;
                    log_psis[chain] = log_psi_candidate;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex64;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn sample_histogram_tracks_born_distribution() {
        let n = 4;
        let mut rng = StdRng::seed_from_u64(99);
        let mut rbm = Rbm::new(n, 3, &mut rng);
        let mut params: Vec<Complex64> = (0..rbm.parameter_count())
            .map(|k| Complex64::new(0.25 * ((k % 7) as f64 - 3.0), 0.0))
            .collect();
        params[0] = Complex64::new(0.6, 0.0);
        rbm.set_parameters(&params);

        let dim = 1usize << n;
        let logs: Vec<f64> = (0..dim).map(|s| rbm.log_psi(s).re).collect();
        let weights: Vec<f64> = logs.iter().map(|&l| (2.0 * l).exp()).collect();
        let z: f64 = weights.iter().sum();
        let target: Vec<f64> = weights.iter().map(|w| w / z).collect();

        let mut sampler = MetropolisSampler::new(40, 2, 1234, n).expect("valid sampler");
        let samples = sampler.sample_batch(&rbm, 40_000);
        assert_eq!(samples.len(), 40_000);

        let mut counts = vec![0usize; dim];
        for s in samples {
            counts[s] += 1;
        }
        let tv: f64 = counts
            .iter()
            .zip(&target)
            .map(|(&c, &p)| (c as f64 / 40_000.0 - p).abs())
            .sum::<f64>()
            * 0.5;
        assert!(tv < 0.03, "total variation distance too large: {tv}");
    }

    #[test]
    fn sampler_validates_arguments_and_zero_count() {
        assert!(MetropolisSampler::new(0, 1, 1, 4).is_err());
        assert!(MetropolisSampler::new(4, 0, 1, 4).is_err());
        assert!(MetropolisSampler::new(4, 1, 1, 0).is_err());
        let mut rng = StdRng::seed_from_u64(5);
        let rbm = Rbm::new(4, 2, &mut rng);
        let mut sampler = MetropolisSampler::new(4, 1, 1, 4).unwrap();
        assert!(sampler.sample_batch(&rbm, 0).is_empty());
    }
}
