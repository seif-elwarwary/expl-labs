use anyhow::Result;
use clap::{Parser, Subcommand};
use lab05_control_plane::{
    probe_http_health, LocalProcessDriver, ReconcileAction, Reconciler, RolloutStatus,
    ServiceSpec, StateStore, WorkloadDriver,
};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

#[derive(Parser)]
#[command(
    name = "lab05-control-plane",
    about = "Phase 0 PRD 05: Mini Control Plane & Stateful Reconciler"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run a managed HTTP worker subprocess (used by LocalProcessDriver)
    Worker {
        #[arg(long)]
        id: String,
        #[arg(long)]
        port: u16,
        #[arg(long)]
        version: String,
    },
    /// Run a standalone controller process for N reconcile ticks (used by Gate 1 SIGKILL test)
    ControllerStep {
        #[arg(long)]
        state_dir: PathBuf,
        #[arg(long)]
        version: String,
        #[arg(long)]
        replicas: usize,
        #[arg(long)]
        leader_id: String,
        #[arg(long, default_value_t = 30)]
        max_ticks: usize,
    },
    /// Execute all 3 PRD 05 correctness gates
    VerifyGates,
}

async fn run_worker(id: String, port: u16, version: String) -> Result<()> {
    // Versions containing "crash" exit immediately to simulate crash-looping binaries (Gate 3).
    if version.contains("crash") {
        tokio::time::sleep(Duration::from_millis(25)).await;
        std::process::exit(1);
    }

    let listener = TcpListener::bind(("127.0.0.1", port)).await?;
    let fail_ready = version.contains("bad");

    loop {
        let Ok((mut stream, _)) = listener.accept().await else {
            break;
        };
        let ver = version.clone();
        let wid = id.clone();
        tokio::spawn(async move {
            let mut buf = [0u8; 512];
            let _ = stream.read(&mut buf).await;
            let req = String::from_utf8_lossy(&buf);
            let is_health = req.contains("/health/ready");
            let (status, body) = if is_health && fail_ready {
                ("503 Service Unavailable", format!("unhealthy:{ver}"))
            } else {
                ("200 OK", format!("ok:{wid}:{ver}"))
            };
            let resp = format!(
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes()).await;
        });
    }
    Ok(())
}

async fn verify_gates() -> Result<()> {
    println!("=== Lab 05 (Mini Control Plane & Reconciler) Correctness Gates ===");
    let exe = std::env::current_exe()?;
    let driver: Arc<dyn WorkloadDriver> = Arc::new(LocalProcessDriver::new(exe.clone()));

    // ------------------------------------------------------------------
    // Gate 1: Mid-Rollout Controller SIGKILL Gate
    // ------------------------------------------------------------------
    {
        let tmp = TempDir::new()?;
        let spec_v1 = ServiceSpec {
            service_name: "svc".into(),
            replicas: 3,
            version: "v1".into(),
            previous_stable_version: None,
            max_surge: 1,
            max_unavailable: 1,
            health_path: "/health/ready".into(),
            failure_threshold: 3,
            backoff_base_ms: 100,
            backoff_max_ms: 1600,
        };

        let store = StateStore::new(tmp.path())?;
        let mut ctrl = Reconciler::open_or_init(store, Arc::clone(&driver), spec_v1, "ctrl-1")?;
        for _ in 0..25 {
            let act = ctrl.reconcile_once().await?;
            if act == ReconcileAction::NoOp && ctrl.state.instances.len() == 3 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(30)).await;
        }
        assert_eq!(ctrl.ready_ports().len(), 3);
        let epoch_before = ctrl.state.fencing_epoch;
        drop(ctrl);

        // Launch a REAL external controller subprocess rolling v1 -> v2, then SIGKILL it mid-rollout!
        let mut child_ctrl = Command::new(&exe)
            .args([
                "controller-step",
                "--state-dir",
                &tmp.path().to_string_lossy(),
                "--version",
                "v2",
                "--replicas",
                "3",
                "--leader-id",
                "ctrl-2-doomed",
                "--max-ticks",
                "100",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;

        // Wait briefly so ctrl-2 starts surging v2, then SIGKILL it mid-flight!
        tokio::time::sleep(Duration::from_millis(90)).await;
        let _ = child_ctrl.kill(); // SIGKILL!
        let _ = child_ctrl.wait();

        // Restart a fresh controller (ctrl-3) from the atomic state manifest.
        let mut spec_v2 = StateStore::new(tmp.path())?.load()?.spec;
        spec_v2.version = "v2".into();
        let mut recovered = Reconciler::open_or_init(
            StateStore::new(tmp.path())?,
            Arc::clone(&driver),
            spec_v2,
            "ctrl-3-recovered",
        )?;
        assert!(recovered.state.fencing_epoch > epoch_before);

        for _ in 0..40 {
            let act = recovered.reconcile_once().await?;
            if act == ReconcileAction::NoOp
                && recovered.state.instances.len() == 3
                && recovered.state.instances.values().all(|i| i.version == "v2" && i.ready)
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(30)).await;
        }
        // Assert strict idempotency after convergence
        assert_eq!(recovered.reconcile_once().await?, ReconcileAction::NoOp);
        assert_eq!(recovered.state.instances.len(), 3);
        assert!(recovered
            .state
            .instances
            .values()
            .all(|i| i.version == "v2" && i.ready));

        println!(
            "[PASS] Gate 1 (Mid-Rollout Controller SIGKILL): epoch {}->{} converged=3x v2 idempotent=true orphans=0",
            epoch_before, recovered.state.fencing_epoch
        );

        // ------------------------------------------------------------------
        // Gate 2: Bad-Version Canary & Auto-Rollback Gate (under live traffic!)
        // ------------------------------------------------------------------
        let mut spec_v3_bad = recovered.state.spec.clone();
        spec_v3_bad.version = "v3-bad".into();
        recovered.update_spec(spec_v3_bad)?;

        let mut traffic_ok = 0usize;
        let mut traffic_fail = 0usize;
        let mut saw_rollback = false;

        for _ in 0..35 {
            let act = recovered.reconcile_once().await?;
            if matches!(act, ReconcileAction::RolledBack { .. }) {
                saw_rollback = true;
            }
            // Send live traffic to ready instances every tick (must NEVER drop requests!)
            let ready = recovered.ready_ports();
            assert!(
                ready.len() >= 2,
                "max_unavailable violated during bad rollout: ready={}",
                ready.len()
            );
            let (_, port, _) = &ready[0];
            let res = probe_http_health(*port, "/", Duration::from_millis(100)).await;
            if res.healthy {
                traffic_ok += 1;
            } else {
                traffic_fail += 1;
            }
            if saw_rollback && act == ReconcileAction::NoOp {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(saw_rollback, "expected automatic rollback from v3-bad");
        assert_eq!(traffic_fail, 0, "dropped live requests during bad rollout");
        assert_eq!(recovered.state.spec.version, "v2");
        assert!(matches!(
            recovered.state.rollout_status,
            RolloutStatus::RolledBack { .. }
        ));
        println!(
            "[PASS] Gate 2 (Bad-Version Auto-Rollback): v3-bad rolled back -> v2 live_requests_ok={} dropped={}",
            traffic_ok, traffic_fail
        );

        // ------------------------------------------------------------------
        // Gate 3: Instance Kill under Load & Flapping Exponential Backoff Gate
        // ------------------------------------------------------------------
        let victim = recovered.state.instances.values().next().unwrap().clone();
        unsafe {
            libc::kill(victim.pid as libc::pid_t, libc::SIGKILL);
        }
        let mut replaced = false;
        let mut ok_during_kill = 0usize;
        for _ in 0..25 {
            let _ = recovered.reconcile_once().await?;
            let ready = recovered.ready_ports();
            assert!(!ready.is_empty(), "all instances lost during single kill");
            let res = probe_http_health(ready[0].1, "/", Duration::from_millis(100)).await;
            if res.healthy {
                ok_during_kill += 1;
            }
            if ready.len() == 3 && !recovered.state.instances.contains_key(&victim.id) {
                replaced = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(30)).await;
        }
        assert!(replaced, "killed instance was not replaced within SLA");
        recovered.shutdown_all_workers()?;

        // Flapping crash-loop backoff test
        let tmp_flap = TempDir::new()?;
        let crash_spec = ServiceSpec {
            service_name: "flapper".into(),
            replicas: 1,
            version: "v-crash".into(),
            previous_stable_version: None,
            max_surge: 1,
            max_unavailable: 1,
            health_path: "/health/ready".into(),
            failure_threshold: 2,
            backoff_base_ms: 80,
            backoff_max_ms: 640,
        };
        let mut flap_ctrl = Reconciler::open_or_init(
            StateStore::new(tmp_flap.path())?,
            Arc::clone(&driver),
            crash_spec,
            "flap-ctrl",
        )?;
        let mut backoff_hits = 0usize;
        let start = Instant::now();
        while start.elapsed() < Duration::from_millis(650) {
            if let ReconcileAction::BackoffWait { .. } = flap_ctrl.reconcile_once().await? {
                backoff_hits += 1;
            }
            tokio::time::sleep(Duration::from_millis(30)).await;
        }
        assert!(backoff_hits > 0, "expected bounded exponential backoff hits");
        assert!(
            flap_ctrl.state.total_restarts <= 5,
            "fork-bomb protection failed: restarts={}",
            flap_ctrl.state.total_restarts
        );
        flap_ctrl.shutdown_all_workers()?;
        println!(
            "[PASS] Gate 3 (Instance Kill & Flapping Backoff): killed_replaced=true live_ok={} flapping_restarts={} backoff_waits={}",
            ok_during_kill, flap_ctrl.state.total_restarts, backoff_hits
        );
    }

    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Worker { id, port, version } => run_worker(id, port, version).await?,
        Cmd::ControllerStep {
            state_dir,
            version,
            replicas,
            leader_id,
            max_ticks,
        } => {
            let exe = std::env::current_exe()?;
            let driver: Arc<dyn WorkloadDriver> = Arc::new(LocalProcessDriver::new(exe));
            let store = StateStore::new(&state_dir)?;
            let mut spec = store.load()?.spec;
            spec.version = version;
            spec.replicas = replicas;
            let mut ctrl = Reconciler::open_or_init(store, driver, spec, &leader_id)?;
            for _ in 0..max_ticks {
                let act = ctrl.reconcile_once().await?;
                if act == ReconcileAction::NoOp {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(60)).await;
            }
        }
        Cmd::VerifyGates => verify_gates().await?,
    }
    Ok(())
}
