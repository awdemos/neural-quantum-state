use std::process::Command;

#[test]
fn help_lists_core_flags() {
    let output = Command::new(env!("CARGO_BIN_EXE_neural-quantum-state"))
        .arg("--help")
        .output()
        .expect("run binary");
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    for flag in [
        "--steps",
        "--samples",
        "--lr",
        "--seed",
        "--field",
        "--open",
    ] {
        assert!(stdout.contains(flag), "help missing {flag}:\n{stdout}");
    }
}

#[test]
fn invalid_flag_value_exits_nonzero() {
    let output = Command::new(env!("CARGO_BIN_EXE_neural-quantum-state"))
        .args(["--steps", "not-a-number"])
        .output()
        .expect("run binary");
    assert!(!output.status.success());
    assert!(!String::from_utf8_lossy(&output.stderr).is_empty());
}

#[test]
fn short_run_reports_120_parameters_and_final_step() {
    let output = Command::new(env!("CARGO_BIN_EXE_neural-quantum-state"))
        .args([
            "--steps",
            "2",
            "--samples",
            "100",
            "--chains",
            "10",
            "--report-every",
            "1",
        ])
        .output()
        .expect("run binary");
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("120"), "missing parameter count:\n{stdout}");
    assert!(stdout.contains("step"), "missing step table:\n{stdout}");
}
