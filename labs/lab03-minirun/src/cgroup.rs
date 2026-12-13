use crate::spec::WorkloadSpec;
use anyhow::{Context, Result};
use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

const CGROUP_ROOT: &str = "/sys/fs/cgroup";
const MINIRUN_SLICE: &str = "/sys/fs/cgroup/minirun";

#[derive(Debug, Clone, Default, Serialize)]
pub struct CgroupStats {
    pub memory_current: u64,
    pub oom_kill_count: u64,
    pub cpu_usage_usec: u64,
    pub cpu_nr_throttled: u64,
    pub cpu_throttled_usec: u64,
    pub pids_current: u64,
}

pub struct CgroupManager {
    path: PathBuf,
}

impl CgroupManager {
    /// Ensure cgroups v2 controllers (`cpu`, `memory`, `pids`) are delegated down
    /// to `/sys/fs/cgroup/minirun`, handling containerized cgroup namespaces where
    /// root cgroup processes must first be moved into an `init` leaf cgroup.
    pub fn ensure_parent_controllers() -> Result<()> {
        let root = Path::new(CGROUP_ROOT);
        let slice = Path::new(MINIRUN_SLICE);

        // If root subtree_control doesn't already delegate cpu/memory/pids, enable them.
        let root_subtree = root.join("cgroup.subtree_control");
        let current = fs::read_to_string(&root_subtree).unwrap_or_default();
        if !current.contains("memory") || !current.contains("cpu") || !current.contains("pids") {
            // Respect cgroups v2 "no internal processes" rule: move root procs to /sys/fs/cgroup/init.
            let init_cg = root.join("init");
            let _ = fs::create_dir_all(&init_cg);
            if let Ok(procs) = fs::read_to_string(root.join("cgroup.procs")) {
                for pid in procs.lines().filter(|l| !l.trim().is_empty()) {
                    let _ = fs::write(init_cg.join("cgroup.procs"), pid);
                }
            }
            let _ = fs::write(&root_subtree, "+cpu +memory +pids");
        }

        fs::create_dir_all(slice)
            .with_context(|| format!("creating {}", slice.display()))?;
        let slice_subtree = slice.join("cgroup.subtree_control");
        let _ = fs::write(&slice_subtree, "+cpu +memory +pids");
        Ok(())
    }

    pub fn create(spec: &WorkloadSpec) -> Result<Self> {
        Self::ensure_parent_controllers()?;
        let path = Path::new(MINIRUN_SLICE).join(&spec.name);
        if path.exists() {
            // Clean up any stale cgroup directory from a previous run.
            let _ = fs::write(path.join("cgroup.kill"), "1");
            for _ in 0..10 {
                if fs::remove_dir(&path).is_ok() {
                    break;
                }
                thread::sleep(Duration::from_millis(20));
            }
        }
        fs::create_dir_all(&path)
            .with_context(|| format!("creating workload cgroup {}", path.display()))?;

        // Write resource limits.
        if let Some(mem) = spec.memory_max {
            fs::write(path.join("memory.max"), mem.to_string())
                .with_context(|| format!("writing memory.max={} to {}", mem, path.display()))?;
            // Disable swap so OOM kills trigger deterministically at memory.max.
            let swap_file = path.join("memory.swap.max");
            if swap_file.exists() {
                let _ = fs::write(&swap_file, "0");
            }
        }

        if let Some(cpu) = &spec.cpu_max {
            fs::write(path.join("cpu.max"), cpu)
                .with_context(|| format!("writing cpu.max='{}' to {}", cpu, path.display()))?;
        }

        if let Some(pids) = spec.pids_max {
            fs::write(path.join("pids.max"), pids.to_string())
                .with_context(|| format!("writing pids.max={} to {}", pids, path.display()))?;
        }

        Ok(Self { path })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn attach_pid(&self, pid: i32) -> Result<()> {
        fs::write(self.path.join("cgroup.procs"), pid.to_string()).with_context(|| {
            format!(
                "attaching pid {} to {}",
                pid,
                self.path.join("cgroup.procs").display()
            )
        })
    }

    pub fn read_stats(&self) -> CgroupStats {
        let mut stats = CgroupStats::default();

        if let Ok(s) = fs::read_to_string(self.path.join("memory.current")) {
            stats.memory_current = s.trim().parse().unwrap_or(0);
        }
        if let Ok(s) = fs::read_to_string(self.path.join("memory.events")) {
            for line in s.lines() {
                if let Some(v) = line.strip_prefix("oom_kill ") {
                    stats.oom_kill_count = v.trim().parse().unwrap_or(0);
                }
            }
        }
        if let Ok(s) = fs::read_to_string(self.path.join("cpu.stat")) {
            for line in s.lines() {
                if let Some(v) = line.strip_prefix("usage_usec ") {
                    stats.cpu_usage_usec = v.trim().parse().unwrap_or(0);
                } else if let Some(v) = line.strip_prefix("nr_throttled ") {
                    stats.cpu_nr_throttled = v.trim().parse().unwrap_or(0);
                } else if let Some(v) = line.strip_prefix("throttled_usec ") {
                    stats.cpu_throttled_usec = v.trim().parse().unwrap_or(0);
                }
            }
        }
        if let Ok(s) = fs::read_to_string(self.path.join("pids.current")) {
            stats.pids_current = s.trim().parse().unwrap_or(0);
        }

        stats
    }

    pub fn list_procs(&self) -> Vec<i32> {
        fs::read_to_string(self.path.join("cgroup.procs"))
            .unwrap_or_default()
            .lines()
            .filter_map(|l| l.trim().parse::<i32>().ok())
            .collect()
    }

    /// Atomically destroy all processes in the cgroup (including PID 1 in a PID namespace).
    pub fn kill_all(&self) -> Result<()> {
        let kill_file = self.path.join("cgroup.kill");
        if kill_file.exists() {
            let _ = fs::write(&kill_file, "1");
        } else {
            for pid in self.list_procs() {
                unsafe {
                    libc::kill(pid, libc::SIGKILL);
                }
            }
        }
        Ok(())
    }

    /// Destroy all remaining processes and remove the cgroup directory cleanly.
    pub fn teardown(self) -> Result<()> {
        let _ = self.kill_all();
        for _ in 0..40 {
            match fs::remove_dir(&self.path) {
                Ok(()) => return Ok(()),
                Err(_) => {
                    let _ = self.kill_all();
                    thread::sleep(Duration::from_millis(25));
                }
            }
        }
        fs::remove_dir(&self.path)
            .with_context(|| format!("removing cgroup directory {}", self.path.display()))
    }
}
