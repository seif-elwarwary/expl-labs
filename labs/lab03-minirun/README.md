# Lab 03 — `minirun` Linux Process Supervisor & Container Runner

> **Domain:** OS, Kernel & Concurrency (PRD 03) | **Crate:** `lab03-minirun` | **Language:** Rust

## Overview

A minimal, deterministic Linux process supervisor and isolated container runner built directly on raw kernel primitives—no Docker daemon, `containerd`, or `systemd`. It drives **Linux namespaces** (`PID`, `UTS`, `Mount`), **cgroups v2** (`memory.max`, `cpu.max`, `pids.max`, `cgroup.kill`), **seccomp BPF** syscall filtering, `/proc` watchdog telemetry, and `strace` syscall verification directly from Rust.

## Architecture & Module Map

```text
Parent (minirun run spec.toml)
  │  1. Create /sys/fs/cgroup/minirun/<name> & write memory.max, cpu.max, pids.max
  │  2. Create sync pipes (pipe_c2p, pipe_p2c) + pipe/PTY output
  │  3. Re-exec /proc/self/exe --internal-child (avoids multi-threaded fork deadlocks)
  ▼
Child (--internal-child)
  │  4. unshare(CLONE_NEWUTS | CLONE_NEWNS | CLONE_NEWPID)
  │  5. fork() inner grandchild (becomes PID 1 inside new PID namespace)
  │  6. Send grandchild host PID over pipe_c2p
  ▼
Parent
  │  7. Read grandchild_pid → write to cgroup.procs → send "GO" on pipe_p2c
  ▼
Grandchild (PID 1 in isolated namespace)
  │  8. Wait for "GO" → sethostname() → mount("/", MS_REC|MS_PRIVATE) → mount("proc", "/proc")
  │  9. prctl(PR_SET_NO_NEW_PRIVS) + seccomp BPF deny-list → execvp(target_cmd)
  ▼
Parent Event Loop
  └─► Poll /proc & cgroup stats, SIGTERM → grace → cgroup.kill + PR_SET_CHILD_SUBREAPER reap
```

| File | Responsibility |
| :--- | :--- |
| `src/spec.rs` | TOML workload spec (`name`, `cmd`, `args`, `env`, `hostname`, `memory_max`, `cpu_max`, `pids_max`, `blocked_syscalls`, `restart_backoff_ms`, `grace_period_ms`, `use_pty`) and capped exponential backoff. |
| `src/cgroup.rs` | cgroups v2 manager: delegates `+cpu +memory +pids` (including containerized root-cgroup `init` migration for the "no internal processes" rule), enforces limits (`memory.swap.max = 0`), reads `memory.events` & `cpu.stat`, and tears down via `cgroup.kill` + `rmdir`. |
| `src/namespace.rs` | 2-pipe re-exec startup barrier, `unshare(CLONE_NEWUTS \| CLONE_NEWNS \| CLONE_NEWPID)`, inner `fork()` for PID 1, private `/proc` mount, `PR_SET_CHILD_SUBREAPER` zombie reaping, and shutdown escalation. |
| `src/seccomp.rs` | Compiles and applies a `seccompiler` BPF deny-list (`reboot`, `mount`, `umount2`, `ptrace`, `kexec_load`, `init_module` → `EPERM`) right before `execvp`. |
| `src/watchdog.rs` | Fixed-tick poller reading `/proc/<pid>/stat` (RSS), `/proc/<pid>/fd`, `/proc/<pid>/net/tcp`, and cgroup telemetry, plus a bounded `VecDeque` log ring buffer draining child pipes or PTYs (`openpty`). |
| `src/main.rs` | CLI (`run <spec.toml>`, `--internal-child`, `verify-gates`, plus built-in `alloc-hog`, `cpu-burn`, and `probe-seccomp` test helpers). |
| `examples/demo.toml` | Ready-to-run isolated container spec. |

---

## How to Run

### Inside Docker (requires `--privileged --cgroupns=private` for real cgroups v2 & namespaces)
```bash
docker compose run --rm expl-labs lab03-minirun verify-gates
docker compose run --rm expl-labs lab03-minirun run /app/examples/demo.toml
```

### Locally on Linux (unit tests run unprivileged; live kernel gates require `sudo`)
```bash
cargo test -p lab03-minirun
sudo cargo run --release -p lab03-minirun -- verify-gates
```

---

## Empirical Kernel Gate Report

*Environment: Linux `6.18.65` `x86_64` privileged container (`--cgroupns=private`, cgroups v2 unified hierarchy, `strace` 6.1).*

| Gate | Kernel Mechanism Tested | Observed Output | Result |
| :--- | :--- | :--- | :---: |
| **Gate 0: Namespace Isolation** | `unshare(UTS\|NS\|PID)` + inner `fork()` + fresh `/proc` mount | `HOST=minirun-isolated PID=1 PROC_COUNT=4`; cgroup dir cleaned after exit | **PASS** |
| **Gate 1a: cgroups v2 OOM Enforcement** | 48 MiB anonymous memory hog capped at `memory.max = 12 MiB`, `memory.swap.max = 0` | `oom_kill_count=1`, `exit=Some(137)`, exponential backoff `50ms -> 100ms` | **PASS** |
| **Gate 1b: cgroups v2 CPU Quota** | 600 ms CPU burn capped at `cpu.max = "20000 100000"` (20% of 1 CPU) | `nr_throttled=6`, `throttled_usec=470105`, `usage_usec=129348` (~21.5% actual CPU) | **PASS** |
| **Gate 2: Process-Tree Teardown** | Shell spawning 3 nested `sleep 60 &` grandchildren; `SIGTERM` → grace → `cgroup.kill` | `grandchild_pid=30`, `cgroup_cleaned=true`, `proc_gone=true`, 0 zombies/orphans | **PASS** |
| **Gate 3: `seccomp` Syscall Boundary** | Child invokes `SYS_reboot` and `SYS_ptrace` under BPF filter + live `strace -f` | `reboot=EPERM ptrace=EPERM`, `strace_verified(unshare=true, seccomp=true, eperm=true)` | **PASS** |

### Real Kernel Edge Case Caught & Fixed
During repeated Docker verification, Gate 2 surfaced a real Linux `PR_SET_CHILD_SUBREAPER` + `cgroup.kill` teardown ordering race: `wrapper_pid` exited immediately on `SIGKILL` before the kernel finished reparenting and reaping `grandchild_pid`. Reordering teardown in `src/namespace.rs` so `cgroup.teardown()` completes *before* polling `waitpid(-1, WNOHANG)` until `/proc/<grandchild_pid>` disappears resolved the race deterministically.
