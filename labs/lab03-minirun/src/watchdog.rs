use crate::cgroup::{CgroupManager, CgroupStats};
use serde::Serialize;
use std::collections::VecDeque;
use std::fs;
use std::io::{BufRead, BufReader};
use std::os::fd::OwnedFd;
use std::sync::{Arc, Mutex};
use std::thread;

#[derive(Debug, Clone, Serialize)]
pub struct TelemetrySample {
    pub pid: i32,
    pub rss_bytes: u64,
    pub open_fds: usize,
    pub tcp_sockets: usize,
    pub cgroup: CgroupStats,
}

#[derive(Clone)]
pub struct LogRingBuffer {
    cap: usize,
    lines: Arc<Mutex<VecDeque<String>>>,
}

impl LogRingBuffer {
    pub fn new(cap: usize) -> Self {
        Self {
            cap,
            lines: Arc::new(Mutex::new(VecDeque::with_capacity(cap))),
        }
    }

    pub fn push(&self, line: String) {
        if let Ok(mut q) = self.lines.lock() {
            if q.len() == self.cap {
                q.pop_front();
            }
            q.push_back(line);
        }
    }

    pub fn snapshot(&self) -> Vec<String> {
        self.lines
            .lock()
            .map(|q| q.iter().cloned().collect())
            .unwrap_or_default()
    }
}

pub struct Watchdog {
    pub samples: Vec<TelemetrySample>,
}

impl Default for Watchdog {
    fn default() -> Self {
        Self::new()
    }
}

impl Watchdog {
    pub fn new() -> Self {
        Self {
            samples: Vec::new(),
        }
    }

    /// Poll `/proc/<pid>/stat`, `/proc/<pid>/fd`, `/proc/net/tcp`, and cgroups v2 stats.
    pub fn sample(&mut self, pid: i32, cg: &CgroupManager) -> TelemetrySample {
        let rss_bytes = read_proc_rss_bytes(pid);
        let open_fds = fs::read_dir(format!("/proc/{pid}/fd"))
            .map(|it| it.count())
            .unwrap_or(0);
        let tcp_sockets = count_proc_net_tcp(pid);
        let cgroup = cg.read_stats();

        let s = TelemetrySample {
            pid,
            rss_bytes,
            open_fds,
            tcp_sockets,
            cgroup,
        };
        self.samples.push(s.clone());
        s
    }
}

fn read_proc_rss_bytes(pid: i32) -> u64 {
    let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat")) else {
        return 0;
    };
    // Skip comm field enclosed in parentheses (which may contain spaces).
    let Some(after_comm) = stat.rfind(") ").map(|idx| &stat[idx + 2..]) else {
        return 0;
    };
    // Field 24 in /proc/[pid]/stat is rss (pages); after state (field 3), rss is index 21.
    let pages: u64 = after_comm
        .split_whitespace()
        .nth(21)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as u64;
    pages * page_size
}

fn count_proc_net_tcp(pid: i32) -> usize {
    let path = format!("/proc/{pid}/net/tcp");
    fs::read_to_string(&path)
        .or_else(|_| fs::read_to_string("/proc/net/tcp"))
        .map(|s| s.lines().skip(1).count())
        .unwrap_or(0)
}

/// Spawn a non-blocking background reader thread draining an FD (pipe or PTY)
/// into the bounded `LogRingBuffer`.
pub fn spawn_log_drainer(fd: OwnedFd, ring: LogRingBuffer) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        let file = std::fs::File::from(fd);
        let reader = BufReader::new(file);
        for line in reader.lines() {
            match line {
                Ok(l) => ring.push(l),
                Err(_) => break,
            }
        }
    })
}
