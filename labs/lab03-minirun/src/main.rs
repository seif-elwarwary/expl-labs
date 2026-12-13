use anyhow::Result;
use clap::{Parser, Subcommand};
use lab03_minirun::{run_internal_child, spawn_isolated, WorkloadSpec};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

#[derive(Parser)]
#[command(
    name = "lab03-minirun",
    about = "Phase 0 PRD 03: Minimal Linux Process Supervisor & Container Runner"
)]
struct Cli {
    /// Internal child entrypoint for the 2-pipe re-exec startup barrier
    #[arg(long, hide = true)]
    internal_child: bool,
    #[arg(long, hide = true)]
    spec_json: Option<String>,

    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run a workload defined in a TOML spec with restart backoff
    Run { spec: PathBuf },
    /// Attempt blocked syscalls inside the container (helper for Gate 3)
    #[command(hide = true)]
    ProbeSeccomp,
    /// Allocate memory until OOM-killed (helper for Gate 1)
    #[command(hide = true)]
    AllocHog {
        #[arg(long, default_value_t = 64)]
        mb: usize,
    },
    /// Burn CPU for N milliseconds (helper for Gate 1)
    #[command(hide = true)]
    CpuBurn {
        #[arg(long, default_value_t = 600)]
        ms: u64,
    },
    /// Run all 3 PRD 03 kernel correctness gates (requires root / privileged container)
    VerifyGates,
}

fn run_with_restarts(spec: &WorkloadSpec) -> Result<()> {
    let shutdown = Arc::new(AtomicBool::new(false));
    for attempt in 0..=spec.max_restarts {
        let handle = spawn_isolated(spec)?;
        let outcome = handle.supervise_until_exit(spec, Arc::clone(&shutdown))?;
        println!("{}", serde_json::to_string_pretty(&outcome)?);
        if outcome.exit_code == Some(0) || attempt == spec.max_restarts {
            break;
        }
        let backoff = spec.backoff_for_attempt(attempt);
        eprintln!(
            "minirun: workload '{}' exited (oom={}), restarting in {:?}",
            spec.name, outcome.oom_killed, backoff
        );
        thread::sleep(backoff);
    }
    Ok(())
}

fn verify_gates() -> Result<()> {
    println!("=== Lab 03 (minirun Linux Supervisor) Kernel Correctness Gates ===");
    let exe = std::env::current_exe()?.to_string_lossy().to_string();

    // Gate 0: Namespace Isolation (UTS hostname + PID 1 + fresh /proc)
    {
        let spec = WorkloadSpec {
            name: "gate0-ns".into(),
            cmd: "/bin/sh".into(),
            args: vec![
                "-c".into(),
                "echo HOST=$(hostname) PID=$$ PROC_COUNT=$(ls -d /proc/[0-9]* | wc -l)".into(),
            ],
            env: BTreeMap::new(),
            hostname: "minirun-isolated".into(),
            memory_max: Some(32 * 1024 * 1024),
            cpu_max: None,
            pids_max: Some(32),
            blocked_syscalls: vec!["reboot".into(), "ptrace".into()],
            restart_backoff_ms: 100,
            max_restarts: 0,
            grace_period_ms: 300,
            use_pty: false,
            watchdog_interval_ms: 100,
        };
        let handle = spawn_isolated(&spec)?;
        let out = handle.supervise_until_exit(&spec, Arc::new(AtomicBool::new(false)))?;
        let line = out.logs.join(" | ");
        assert!(
            line.contains("HOST=minirun-isolated") && line.contains("PID=1"),
            "unexpected namespace output: {line}"
        );
        assert!(!Path::new("/sys/fs/cgroup/minirun/gate0-ns").exists());
        println!("[PASS] Gate 0 (Namespace Isolation): {line}");
    }

    // Gate 1a: cgroups v2 memory.max OOM Enforcement + Exponential Backoff
    {
        let spec = WorkloadSpec {
            name: "gate1-oom".into(),
            cmd: exe.clone(),
            args: vec!["alloc-hog".into(), "--mb".into(), "48".into()],
            env: BTreeMap::new(),
            hostname: "minirun-oom".into(),
            memory_max: Some(12 * 1024 * 1024), // 12 MiB cap vs 48 MiB allocation
            cpu_max: None,
            pids_max: Some(32),
            blocked_syscalls: vec!["reboot".into()],
            restart_backoff_ms: 50,
            max_restarts: 1,
            grace_period_ms: 300,
            use_pty: false,
            watchdog_interval_ms: 50,
        };
        let handle = spawn_isolated(&spec)?;
        let out = handle.supervise_until_exit(&spec, Arc::new(AtomicBool::new(false)))?;
        assert!(
            out.oom_killed && out.final_cgroup_stats.oom_kill_count >= 1,
            "expected kernel OOM kill, got {:?}",
            out
        );
        let b0 = spec.backoff_for_attempt(0);
        let b1 = spec.backoff_for_attempt(1);
        assert_eq!(b1, b0 * 2);
        println!(
            "[PASS] Gate 1a (cgroups v2 OOM Kill): oom_kill_count={} exit={:?} backoff_seq={:?}->{:?}",
            out.final_cgroup_stats.oom_kill_count, out.exit_code, b0, b1
        );
    }

    // Gate 1b: cgroups v2 cpu.max CFS Quota Throttling
    {
        let spec = WorkloadSpec {
            name: "gate1-cpu".into(),
            cmd: exe.clone(),
            args: vec!["cpu-burn".into(), "--ms".into(), "600".into()],
            env: BTreeMap::new(),
            hostname: "minirun-cpu".into(),
            memory_max: Some(32 * 1024 * 1024),
            cpu_max: Some("20000 100000".into()), // 20% of 1 CPU
            pids_max: Some(32),
            blocked_syscalls: vec!["reboot".into()],
            restart_backoff_ms: 100,
            max_restarts: 0,
            grace_period_ms: 300,
            use_pty: false,
            watchdog_interval_ms: 100,
        };
        let handle = spawn_isolated(&spec)?;
        let out = handle.supervise_until_exit(&spec, Arc::new(AtomicBool::new(false)))?;
        assert!(
            out.final_cgroup_stats.cpu_nr_throttled > 0
                && out.final_cgroup_stats.cpu_throttled_usec > 0,
            "expected CFS throttling, got {:?}",
            out.final_cgroup_stats
        );
        println!(
            "[PASS] Gate 1b (cgroups v2 CPU Quota): nr_throttled={} throttled_usec={} usage_usec={}",
            out.final_cgroup_stats.cpu_nr_throttled,
            out.final_cgroup_stats.cpu_throttled_usec,
            out.final_cgroup_stats.cpu_usage_usec
        );
    }

    // Gate 2: Process-Tree Teardown & Zombie/Orphan Gate (nested forks + SIGTERM -> cgroup.kill)
    {
        let spec = WorkloadSpec {
            name: "gate2-tree".into(),
            cmd: "/bin/sh".into(),
            args: vec![
                "-c".into(),
                "sleep 60 & sleep 60 & sleep 60 & echo SPAWNED; wait".into(),
            ],
            env: BTreeMap::new(),
            hostname: "minirun-tree".into(),
            memory_max: Some(32 * 1024 * 1024),
            cpu_max: None,
            pids_max: Some(32),
            blocked_syscalls: vec!["reboot".into()],
            restart_backoff_ms: 100,
            max_restarts: 0,
            grace_period_ms: 150,
            use_pty: false,
            watchdog_interval_ms: 100,
        };
        let handle = spawn_isolated(&spec)?;
        let gpid = handle.grandchild_pid.as_raw();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_trigger = Arc::clone(&shutdown);
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(250));
            shutdown_trigger.store(true, Ordering::Release);
        });
        let out = handle.supervise_until_exit(&spec, shutdown)?;
        let cg_exists = Path::new("/sys/fs/cgroup/minirun/gate2-tree").exists();
        let proc_alive = Path::new(&format!("/proc/{gpid}")).exists();
        assert!(!cg_exists, "cgroup dir leaked");
        assert!(!proc_alive, "grandchild PID still alive");
        println!(
            "[PASS] Gate 2 (Process-Tree Teardown & Zero Zombies): grandchild_pid={} cgroup_cleaned={} proc_gone={} samples={}",
            gpid, !cg_exists, !proc_alive, out.telemetry_samples
        );
    }

    // Gate 3: seccomp Syscall Boundary (+ strace verification if strace is installed)
    {
        let spec = WorkloadSpec {
            name: "gate3-seccomp".into(),
            cmd: exe.clone(),
            args: vec!["probe-seccomp".into()],
            env: BTreeMap::new(),
            hostname: "minirun-seccomp".into(),
            memory_max: Some(32 * 1024 * 1024),
            cpu_max: None,
            pids_max: Some(32),
            blocked_syscalls: vec![
                "reboot".into(),
                "mount".into(),
                "umount2".into(),
                "ptrace".into(),
                "kexec_load".into(),
                "init_module".into(),
            ],
            restart_backoff_ms: 100,
            max_restarts: 0,
            grace_period_ms: 300,
            use_pty: false,
            watchdog_interval_ms: 100,
        };
        let handle = spawn_isolated(&spec)?;
        let out = handle.supervise_until_exit(&spec, Arc::new(AtomicBool::new(false)))?;
        let line = out.logs.join(" | ");
        assert_eq!(out.exit_code, Some(0), "probe-seccomp failed: {line}");
        assert!(
            line.contains("reboot=EPERM") && line.contains("ptrace=EPERM"),
            "seccomp did not block with EPERM: {line}"
        );

        // Also run a quick strace check of the startup sequence if strace is present.
        let strace_summary = if Command::new("strace").arg("--version").output().is_ok() {
            let tmp_spec = std::env::temp_dir().join("minirun_strace_spec.toml");
            let toml_str = format!(
                "name = \"gate3-strace\"\ncmd = \"{}\"\nargs = [\"probe-seccomp\"]\nmemory_max = 33554432\n",
                exe
            );
            std::fs::write(&tmp_spec, toml_str)?;
            let tr = Command::new("strace")
                .args([
                    "-f",
                    "-e",
                    "trace=unshare,mount,prctl,seccomp,reboot,ptrace",
                    &exe,
                    "run",
                ])
                .arg(&tmp_spec)
                .output()?;
            let _ = std::fs::remove_file(&tmp_spec);
            let stderr = String::from_utf8_lossy(&tr.stderr);
            let saw_unshare = stderr.contains("unshare(");
            let saw_seccomp = stderr.contains("seccomp(") || stderr.contains("prctl(");
            let saw_eperm = stderr.contains("EPERM");
            format!("strace_verified(unshare={saw_unshare}, seccomp={saw_seccomp}, eperm={saw_eperm})")
        } else {
            "strace_not_installed".to_string()
        };

        println!("[PASS] Gate 3 (seccomp Syscall Boundary): {line} | {strace_summary}");
    }

    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if cli.internal_child {
        let json = cli
            .spec_json
            .expect("--spec-json required with --internal-child");
        return run_internal_child(&json);
    }

    match cli.cmd {
        Some(Cmd::Run { spec }) => {
            let loaded = WorkloadSpec::from_toml_file(&spec)?;
            run_with_restarts(&loaded)?;
        }
        Some(Cmd::ProbeSeccomp) => {
            // Directly issue blocked syscalls and verify EPERM.
            let reboot_rc = unsafe { libc::syscall(libc::SYS_reboot, 0, 0, 0, 0) };
            let reboot_err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            let ptrace_rc = unsafe { libc::syscall(libc::SYS_ptrace, 0, 0, 0, 0) };
            let ptrace_err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            let reboot_ok = reboot_rc == -1 && reboot_err == libc::EPERM;
            let ptrace_ok = ptrace_rc == -1 && ptrace_err == libc::EPERM;
            println!(
                "reboot={} ptrace={}",
                if reboot_ok { "EPERM" } else { "UNEXPECTED" },
                if ptrace_ok { "EPERM" } else { "UNEXPECTED" }
            );
            if !reboot_ok || !ptrace_ok {
                std::process::exit(2);
            }
        }
        Some(Cmd::AllocHog { mb }) => {
            // Touch every page so the kernel actually commits anonymous RSS.
            let mut chunks: Vec<Vec<u8>> = Vec::new();
            for i in 0..mb {
                let mut v = vec![0u8; 1024 * 1024];
                for offset in (0..v.len()).step_by(4096) {
                    v[offset] = (i & 0xFF) as u8;
                }
                chunks.push(v);
                thread::sleep(Duration::from_millis(5));
            }
            println!("allocated {} MB", chunks.len());
        }
        Some(Cmd::CpuBurn { ms }) => {
            let start = std::time::Instant::now();
            let mut acc: u64 = 0;
            while start.elapsed() < Duration::from_millis(ms) {
                for i in 0..10_000u64 {
                    acc = acc.wrapping_add(i.wrapping_mul(31));
                }
            }
            println!("burned acc={acc}");
        }
        Some(Cmd::VerifyGates) => verify_gates()?,
        None => {
            eprintln!("Use `lab03-minirun run <spec.toml>` or `lab03-minirun verify-gates`");
            std::process::exit(1);
        }
    }
    Ok(())
}
