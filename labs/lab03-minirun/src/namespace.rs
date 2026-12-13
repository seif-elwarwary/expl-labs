use crate::cgroup::{CgroupManager, CgroupStats};
use crate::seccomp::apply_seccomp_denylist;
use crate::spec::WorkloadSpec;
use crate::watchdog::{spawn_log_drainer, LogRingBuffer, Watchdog};
use anyhow::{anyhow, Context, Result};
use nix::fcntl::{fcntl, FcntlArg, FdFlag};
use nix::mount::{mount, MsFlags};
use nix::pty::openpty;
use nix::sched::{unshare, CloneFlags};
use nix::sys::signal::{kill, Signal};
use nix::sys::wait::{waitpid, WaitPidFlag, WaitStatus};
use nix::unistd::{dup2, execvp, fork, pipe, read, sethostname, write, ForkResult, Pid};
use serde::Serialize;
use std::ffi::CString;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

const ENV_C2P_WR: &str = "MINIRUN_C2P_WR";
const ENV_P2C_RD: &str = "MINIRUN_P2C_RD";

#[derive(Debug, Clone, Serialize)]
pub struct RunOutcome {
    pub name: String,
    pub grandchild_pid: i32,
    pub exit_code: Option<i32>,
    pub signal: Option<i32>,
    pub oom_killed: bool,
    pub final_cgroup_stats: CgroupStats,
    pub telemetry_samples: usize,
    pub logs: Vec<String>,
}

pub struct SupervisorHandle {
    pub wrapper_pid: Pid,
    pub grandchild_pid: Pid,
    pub cgroup: CgroupManager,
    pub logs: LogRingBuffer,
    log_thread: Option<thread::JoinHandle<()>>,
}

fn clear_cloexec(fd: RawFd) -> Result<()> {
    let flags = fcntl(fd, FcntlArg::F_GETFD).context("F_GETFD")?;
    let mut fd_flags = FdFlag::from_bits_truncate(flags);
    fd_flags.remove(FdFlag::FD_CLOEXEC);
    fcntl(fd, FcntlArg::F_SETFD(fd_flags)).context("F_SETFD clear CLOEXEC")?;
    Ok(())
}

fn set_cloexec(fd: RawFd) -> Result<()> {
    let flags = fcntl(fd, FcntlArg::F_GETFD).context("F_GETFD")?;
    let mut fd_flags = FdFlag::from_bits_truncate(flags);
    fd_flags.insert(FdFlag::FD_CLOEXEC);
    fcntl(fd, FcntlArg::F_SETFD(fd_flags)).context("F_SETFD set CLOEXEC")?;
    Ok(())
}

/// Parent side of the 2-pipe re-exec startup barrier:
/// 1. Creates cgroups v2 hierarchy & writes resource limits.
/// 2. Creates `pipe_c2p` and `pipe_p2c` sync barrier pipes + output pipe/PTY.
/// 3. Re-execs `/proc/self/exe --internal-child`.
/// 4. Receives `grandchild_pid` (PID 1 inside new PID namespace) over `pipe_c2p`.
/// 5. Attaches `grandchild_pid` to `cgroup.procs` BEFORE sending `"GO"` over `pipe_p2c`.
pub fn spawn_isolated(spec: &WorkloadSpec) -> Result<SupervisorHandle> {
    // Become a subreaper so orphaned descendants cannot escape reaping.
    unsafe {
        libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0);
    }

    let cgroup = CgroupManager::create(spec)?;

    let (c2p_rd, c2p_wr) = pipe().context("creating pipe_c2p")?;
    let (p2c_rd, p2c_wr) = pipe().context("creating pipe_p2c")?;

    // Parent keeps c2p_rd and p2c_wr with CLOEXEC; child inherits c2p_wr and p2c_rd.
    set_cloexec(c2p_rd.as_raw_fd())?;
    set_cloexec(p2c_wr.as_raw_fd())?;
    clear_cloexec(c2p_wr.as_raw_fd())?;
    clear_cloexec(p2c_rd.as_raw_fd())?;

    let (out_read_fd, out_write_fd): (OwnedFd, OwnedFd) = if spec.use_pty {
        let pty = openpty(None, None).context("openpty")?;
        set_cloexec(pty.master.as_raw_fd())?;
        clear_cloexec(pty.slave.as_raw_fd())?;
        (pty.master, pty.slave)
    } else {
        let (r, w) = pipe().context("creating output pipe")?;
        set_cloexec(r.as_raw_fd())?;
        clear_cloexec(w.as_raw_fd())?;
        (r, w)
    };

    let out_write_dup = unsafe {
        let dup_fd = libc::dup(out_write_fd.as_raw_fd());
        if dup_fd < 0 {
            return Err(anyhow!("dup failed"));
        }
        OwnedFd::from_raw_fd(dup_fd)
    };

    let spec_json = serde_json::to_string(spec)?;
    let exe = std::env::current_exe().context("resolving /proc/self/exe")?;

    let child = Command::new(exe)
        .arg("--internal-child")
        .arg("--spec-json")
        .arg(&spec_json)
        .env(ENV_C2P_WR, c2p_wr.as_raw_fd().to_string())
        .env(ENV_P2C_RD, p2c_rd.as_raw_fd().to_string())
        .stdout(Stdio::from(out_write_fd))
        .stderr(Stdio::from(out_write_dup))
        .spawn()
        .context("spawning --internal-child")?;

    let wrapper_pid = Pid::from_raw(child.id() as i32);

    // Close child ends in parent.
    drop(c2p_wr);
    drop(p2c_rd);

    // Wait for child to send grandchild_pid (4-byte little-endian i32).
    let mut pid_buf = [0u8; 4];
    let mut got = 0usize;
    while got < 4 {
        let n = read(c2p_rd.as_raw_fd(), &mut pid_buf[got..])
            .context("reading grandchild_pid from pipe_c2p")?;
        if n == 0 {
            let _ = waitpid(wrapper_pid, None);
            let _ = cgroup.teardown();
            return Err(anyhow!(
                "internal child exited before reporting grandchild_pid"
            ));
        }
        got += n;
    }
    let grandchild_pid = Pid::from_raw(i32::from_le_bytes(pid_buf));
    drop(c2p_rd);

    // Attach grandchild to cgroup BEFORE letting it exec the target workload!
    cgroup.attach_pid(grandchild_pid.as_raw())?;

    // Release grandchild through the 2-pipe sync barrier ("GO").
    let _ = write(&p2c_wr, b"GO").context("writing GO to pipe_p2c")?;
    drop(p2c_wr);

    let logs = LogRingBuffer::new(256);
    let log_thread = Some(spawn_log_drainer(out_read_fd, logs.clone()));

    Ok(SupervisorHandle {
        wrapper_pid,
        grandchild_pid,
        cgroup,
        logs,
        log_thread,
    })
}

impl SupervisorHandle {
    /// Supervise the running workload: poll watchdog telemetry on a fixed tick,
    /// respond to external `shutdown` signal with `SIGTERM` -> grace timeout -> `cgroup.kill`,
    /// reap all zombies via `waitpid(WNOHANG)`, and tear down the cgroup cleanly.
    pub fn supervise_until_exit(
        mut self,
        spec: &WorkloadSpec,
        shutdown: Arc<AtomicBool>,
    ) -> Result<RunOutcome> {
        let mut watchdog = Watchdog::new();
        let poll_interval = Duration::from_millis(spec.watchdog_interval_ms.max(50));
        let mut last_poll = Instant::now() - poll_interval;
        let mut term_sent_at: Option<Instant> = None;

        let mut exit_code = None;
        let mut term_sig = None;

        loop {
            if last_poll.elapsed() >= poll_interval {
                watchdog.sample(self.grandchild_pid.as_raw(), &self.cgroup);
                last_poll = Instant::now();
            }

            if shutdown.load(Ordering::Acquire) {
                match term_sent_at {
                    None => {
                        let _ = kill(self.grandchild_pid, Signal::SIGTERM);
                        term_sent_at = Some(Instant::now());
                    }
                    Some(t0) if t0.elapsed() >= Duration::from_millis(spec.grace_period_ms) => {
                        // PID 1 in a PID namespace ignores unhandled SIGTERM; cgroup.kill destroys the tree atomically.
                        let _ = self.cgroup.kill_all();
                        let _ = kill(self.wrapper_pid, Signal::SIGKILL);
                    }
                    _ => {}
                }
            }

            match waitpid(self.wrapper_pid, Some(WaitPidFlag::WNOHANG)) {
                Ok(WaitStatus::Exited(_, code)) => {
                    exit_code = Some(code);
                    break;
                }
                Ok(WaitStatus::Signaled(_, sig, _)) => {
                    term_sig = Some(sig as i32);
                    break;
                }
                Ok(WaitStatus::StillAlive) => {
                    thread::sleep(Duration::from_millis(20));
                }
                Ok(_) => {
                    thread::sleep(Duration::from_millis(20));
                }
                Err(_) => break,
            }
        }

        // Capture final cgroup stats before tearing down directory.
        let final_stats = self.cgroup.read_stats();
        let oom_killed = final_stats.oom_kill_count > 0 || term_sig == Some(libc::SIGKILL);

        // Destroy any remaining processes in the cgroup and remove the cgroup directory first,
        // then reap all reparented children via our PR_SET_CHILD_SUBREAPER handle.
        self.cgroup.teardown()?;
        let gpid_path = format!("/proc/{}", self.grandchild_pid.as_raw());
        for _ in 0..40 {
            while let Ok(status) = waitpid(Pid::from_raw(-1), Some(WaitPidFlag::WNOHANG)) {
                if matches!(status, WaitStatus::StillAlive) {
                    break;
                }
            }
            if !std::path::Path::new(&gpid_path).exists() {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }

        if let Some(h) = self.log_thread.take() {
            let _ = h.join();
        }

        Ok(RunOutcome {
            name: spec.name.clone(),
            grandchild_pid: self.grandchild_pid.as_raw(),
            exit_code,
            signal: term_sig,
            oom_killed,
            final_cgroup_stats: final_stats,
            telemetry_samples: watchdog.samples.len(),
            logs: self.logs.snapshot(),
        })
    }
}

/// Child side (`--internal-child`):
/// 1. `unshare(CLONE_NEWUTS | CLONE_NEWNS | CLONE_NEWPID)`
/// 2. `fork()` so the grandchild becomes PID 1 inside the new PID namespace.
/// 3. Sends grandchild host PID over `pipe_c2p`.
/// 4. Grandchild waits for `"GO"` on `pipe_p2c`, sets hostname, makes `/` private,
///    mounts fresh `/proc`, installs seccomp BPF deny-list, and `execvp`s target command.
pub fn run_internal_child(spec_json: &str) -> Result<()> {
    let spec: WorkloadSpec = serde_json::from_str(spec_json)?;
    let c2p_wr: RawFd = std::env::var(ENV_C2P_WR)?.parse()?;
    let p2c_rd: RawFd = std::env::var(ENV_P2C_RD)?.parse()?;

    unshare(CloneFlags::CLONE_NEWUTS | CloneFlags::CLONE_NEWNS | CloneFlags::CLONE_NEWPID)
        .context("unshare(CLONE_NEWUTS | CLONE_NEWNS | CLONE_NEWPID)")?;

    match unsafe { fork() }.context("inner fork for PID 1")? {
        ForkResult::Parent { child: grandchild } => {
            // Send grandchild host PID to supervisor parent so it can attach to cgroup.
            let pid_bytes = grandchild.as_raw().to_le_bytes();
            let c2p_fd = unsafe { OwnedFd::from_raw_fd(c2p_wr) };
            let _ = write(&c2p_fd, &pid_bytes);
            drop(c2p_fd);
            unsafe {
                libc::close(p2c_rd);
            }

            // Wait for grandchild (PID 1) and mirror its exit status back to supervisor.
            loop {
                match waitpid(grandchild, None) {
                    Ok(WaitStatus::Exited(_, code)) => std::process::exit(code),
                    Ok(WaitStatus::Signaled(_, sig, _)) => {
                        // Propagate signal termination cleanly.
                        std::process::exit(128 + (sig as i32));
                    }
                    Ok(_) => continue,
                    Err(_) => std::process::exit(1),
                }
            }
        }
        ForkResult::Child => {
            // Grandchild is PID 1 in the new PID namespace.
            unsafe {
                libc::close(c2p_wr);
            }

            // Block on parent barrier until cgroup attachment completes.
            let mut go = [0u8; 2];
            let n = read(p2c_rd, &mut go).context("waiting for GO on pipe_p2c")?;
            unsafe {
                libc::close(p2c_rd);
            }
            if n == 0 || &go[..n] != b"GO" {
                std::process::exit(101);
            }

            // Configure UTS hostname.
            sethostname(&spec.hostname).context("sethostname")?;

            // Isolate mount propagation and mount a fresh private /proc for the new PID namespace.
            mount(
                None::<&str>,
                "/",
                None::<&str>,
                MsFlags::MS_REC | MsFlags::MS_PRIVATE,
                None::<&str>,
            )
            .context("mount / MS_PRIVATE")?;

            mount(
                Some("proc"),
                "/proc",
                Some("proc"),
                MsFlags::empty(),
                None::<&str>,
            )
            .context("mount fresh /proc")?;

            // Apply environment variables.
            for (k, v) in &spec.env {
                std::env::set_var(k, v);
            }
            std::env::remove_var(ENV_C2P_WR);
            std::env::remove_var(ENV_P2C_RD);

            // Install seccomp BPF filter immediately prior to execvp.
            apply_seccomp_denylist(&spec.blocked_syscalls)?;

            let cmd_c = CString::new(spec.cmd.as_str())?;
            let mut argv = Vec::with_capacity(spec.args.len() + 1);
            argv.push(cmd_c.clone());
            for a in &spec.args {
                argv.push(CString::new(a.as_str())?);
            }

            // Note: if workload runs with dup'd pipes we already inherited stdout/stderr.
            let _ = dup2(1, 1);
            let err = execvp(&cmd_c, &argv).unwrap_err();
            Err(anyhow!("execvp target workload failed: {err}"))
        }
    }
}
