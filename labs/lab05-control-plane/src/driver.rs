use anyhow::{Context, Result};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct SpawnedInstance {
    pub pid: u32,
    pub port: u16,
}

pub trait WorkloadDriver: Send + Sync {
    fn spawn(&self, instance_id: &str, version: &str) -> Result<SpawnedInstance>;
    fn is_alive(&self, pid: u32) -> bool;
    fn stop_graceful(&self, pid: u32, grace: Duration) -> Result<()>;
}

/// Real OS process driver spawning worker subprocesses (`<worker_bin> --worker ...`)
/// detached into their own process group so they survive a controller SIGKILL (proving
/// real crash recovery & orphan-free adoption in Gate 1!).
pub struct LocalProcessDriver {
    worker_bin: PathBuf,
}

impl LocalProcessDriver {
    pub fn new(worker_bin: PathBuf) -> Self {
        Self { worker_bin }
    }

    fn reserve_ephemeral_port() -> Result<u16> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        Ok(listener.local_addr()?.port())
    }
}

impl WorkloadDriver for LocalProcessDriver {
    fn spawn(&self, instance_id: &str, version: &str) -> Result<SpawnedInstance> {
        let port = Self::reserve_ephemeral_port()?;
        let mut cmd = Command::new(&self.worker_bin);
        cmd.arg("worker")
            .arg("--id")
            .arg(instance_id)
            .arg("--port")
            .arg(port.to_string())
            .arg("--version")
            .arg(version)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            // Put worker in its own session so killing the controller does not SIGHUP it.
            unsafe {
                cmd.pre_exec(|| {
                    libc::setsid();
                    Ok(())
                });
            }
        }

        let child = cmd
            .spawn()
            .with_context(|| format!("spawning worker {} version={}", instance_id, version))?;
        let pid = child.id();
        // Detach Rust Child handle so we supervise purely via OS PID (and reap via waitpid WNOHANG).
        std::mem::forget(child);
        Ok(SpawnedInstance { pid, port })
    }

    fn is_alive(&self, pid: u32) -> bool {
        // First try non-blocking waitpid to reap zombies if this process is our direct child.
        unsafe {
            let mut status: libc::c_int = 0;
            let r = libc::waitpid(pid as libc::pid_t, &mut status, libc::WNOHANG);
            if r == pid as libc::pid_t {
                return false;
            }
        }
        // Check /proc/<pid>/stat for zombie state ('Z').
        if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) {
            if let Some(after) = stat.rfind(") ").map(|i| &stat[i + 2..]) {
                if after.starts_with('Z') || after.starts_with('X') {
                    return false;
                }
            }
            return true;
        }
        // Fallback kill(pid, 0)
        unsafe { libc::kill(pid as libc::pid_t, 0) == 0 }
    }

    fn stop_graceful(&self, pid: u32, grace: Duration) -> Result<()> {
        if !self.is_alive(pid) {
            return Ok(());
        }
        unsafe {
            libc::kill(pid as libc::pid_t, libc::SIGTERM);
        }
        let deadline = Instant::now() + grace;
        while Instant::now() < deadline {
            if !self.is_alive(pid) {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        unsafe {
            libc::kill(pid as libc::pid_t, libc::SIGKILL);
        }
        for _ in 0..20 {
            if !self.is_alive(pid) {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        Ok(())
    }
}
