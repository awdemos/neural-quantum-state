use neural_quantum_state::{
    exact::ground_state,
    ising::Ising,
    train::{TrainConfig, train_with_callback},
};
use std::{env, process, str::FromStr};

const USAGE: &str = "Find the 10-spin Ising ground state with a 120-parameter complex RBM.

Usage: neural-quantum-state [OPTIONS]

Options:
  --steps N          Weight updates (default: 390)
  --samples N        Spin configurations sampled per step (default: 1000)
  --chains N         Parallel Metropolis chains (default: 50)
  --sweeps N         Sweeps between sample batches (default: 2)
  --lr X             Initial SR learning rate (default: 0.1)
  --final-lr X       Final SR learning rate (default: 0.005)
  --shift X          Initial SR diagonal shift (default: 0.003)
  --final-shift X    Final SR diagonal shift (default: 0.001)
  --seed N           Random seed (default: 42)
  --field X          Transverse field h with J = 1 (default: 1.0)
  --open             Use open boundary chain instead of periodic ring
  --report-every N   Progress report interval (default: 10)
  -h, --help         Print this help
";

fn next_value(iter: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    iter.next()
        .ok_or_else(|| format!("missing value for {flag}\n\n{USAGE}"))
}

fn parse_value<T: FromStr>(raw: &str, flag: &str) -> Result<T, String> {
    raw.parse::<T>()
        .map_err(|_| format!("invalid value '{raw}' for {flag}"))
}

fn run() -> Result<(), String> {
    let mut config = TrainConfig::default();
    let mut args = env::args().skip(1);

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            "--steps" => {
                let v = next_value(&mut args, "--steps")?;
                config.steps = parse_value(&v, "--steps")?;
            }
            "--samples" => {
                let v = next_value(&mut args, "--samples")?;
                config.samples = parse_value(&v, "--samples")?;
            }
            "--chains" => {
                let v = next_value(&mut args, "--chains")?;
                config.chains = parse_value(&v, "--chains")?;
            }
            "--sweeps" => {
                let v = next_value(&mut args, "--sweeps")?;
                config.sweeps_per_sample = parse_value(&v, "--sweeps")?;
            }
            "--lr" => {
                let v = next_value(&mut args, "--lr")?;
                config.learning_rate = parse_value(&v, "--lr")?;
            }
            "--final-lr" => {
                let v = next_value(&mut args, "--final-lr")?;
                config.final_learning_rate = parse_value(&v, "--final-lr")?;
            }
            "--shift" => {
                let v = next_value(&mut args, "--shift")?;
                config.diagonal_shift = parse_value(&v, "--shift")?;
            }
            "--final-shift" => {
                let v = next_value(&mut args, "--final-shift")?;
                config.final_diagonal_shift = parse_value(&v, "--final-shift")?;
            }
            "--seed" => {
                let v = next_value(&mut args, "--seed")?;
                config.seed = parse_value(&v, "--seed")?;
            }
            "--field" => {
                let v = next_value(&mut args, "--field")?;
                config.field = parse_value(&v, "--field")?;
            }
            "--open" => config.periodic = false,
            "--report-every" => {
                let v = next_value(&mut args, "--report-every")?;
                config.report_every = parse_value(&v, "--report-every")?;
            }
            _ => return Err(format!("unknown argument '{arg}'\n\n{USAGE}")),
        }
    }

    let ising = Ising::new(10, config.field, config.periodic).map_err(|e| e.to_string())?;
    let ground = ground_state(&ising, 200, 1e-12).map_err(|e| e.to_string())?;
    let topology = if config.periodic {
        "periodic ring"
    } else {
        "open chain"
    };
    println!(
        "Hamiltonian: 10-spin transverse-field Ising ({topology}, J = 1, h = {})",
        config.field
    );
    println!(
        "Model: complex RBM, 10 visible x 10 hidden = 100 weights + 10 visible biases + 10 hidden biases"
    );
    println!("Complex parameters: 120");
    println!(
        "Sampling: {} configurations per step from {} Metropolis chains",
        config.samples, config.chains
    );
    println!(
        "Exact ground energy E0 = {:.12} (Lanczos reference, diagnostics only)",
        ground.energy
    );
    println!("\nstep | sampled E_loc    | exact E          | excess energy % | overlap %");
    println!("-----+------------------+------------------+-----------------+-----------");

    let result = train_with_callback(&config, |report| {
        println!(
            "{:>4} | {:>16.8} | {:>16.8} | {:>15.6} | {:>9.6}",
            report.step,
            report.sampled_energy,
            report.metrics.exact_energy,
            report.metrics.relative_error * 100.0,
            report.metrics.overlap * 100.0
        );
    })
    .map_err(|e| e.to_string())?;

    let m = result.final_metrics;
    let energy_target_met = m.relative_error <= 0.00004;
    let overlap_target_met = m.overlap >= 0.9997;
    println!(
        "\nFinal report after {} updates from random weights:",
        result.final_step
    );
    println!("  Exact ground energy:       {:.12}", result.ground.energy);
    println!("  Network exact energy:      {:.12}", m.exact_energy);
    println!(
        "  Energy above exact:        {:.6}%  (target <= 0.004%)",
        m.relative_error * 100.0
    );
    println!(
        "  Overlap with exact state:  {:.6}%  (target >= 99.97%)",
        m.overlap * 100.0
    );
    println!(
        "  Benchmark targets met:     {}",
        if energy_target_met && overlap_target_met {
            "YES"
        } else {
            "NO"
        }
    );
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        process::exit(2);
    }
}
