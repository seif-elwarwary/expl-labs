use lab03_minirun::seccomp::compile_denylist;
use lab03_minirun::{LogRingBuffer, WorkloadSpec};
use std::time::Duration;

#[test]
fn spec_parses_and_computes_exponential_backoff() {
    let raw = r#"
name = "demo-worker"
cmd = "/bin/sh"
args = ["-c", "echo hi"]
memory_max = 16777216
cpu_max = "50000 100000"
pids_max = 32
restart_backoff_ms = 100
max_restarts = 3
"#;
    let spec = WorkloadSpec::from_toml_str(raw).unwrap();
    assert_eq!(spec.name, "demo-worker");
    assert_eq!(spec.memory_max, Some(16_777_216));
    assert_eq!(spec.backoff_for_attempt(0), Duration::from_millis(100));
    assert_eq!(spec.backoff_for_attempt(1), Duration::from_millis(200));
    assert_eq!(spec.backoff_for_attempt(2), Duration::from_millis(400));
    assert_eq!(spec.backoff_for_attempt(10), Duration::from_millis(6400));
}

#[test]
fn seccomp_bpf_compiles_default_denylist() {
    let list: Vec<String> = ["reboot", "mount", "umount2", "ptrace", "kexec_load", "init_module"]
        .into_iter()
        .map(String::from)
        .collect();
    let bpf = compile_denylist(&list).unwrap();
    assert!(!bpf.is_empty());
}

#[test]
fn log_ring_buffer_is_strictly_bounded() {
    let ring = LogRingBuffer::new(3);
    for i in 0..10 {
        ring.push(format!("line-{i}"));
    }
    assert_eq!(ring.snapshot(), vec!["line-7", "line-8", "line-9"]);
}
