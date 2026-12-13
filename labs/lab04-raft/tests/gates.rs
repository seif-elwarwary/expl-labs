use lab04_raft::sim::{run_chaos_matrix, run_stale_leader_fencing_gate};

#[test]
fn gate1_chaos_matrix_500_seeds_zero_invariant_violations() {
    let report = run_chaos_matrix(500);
    assert_eq!(report.seeds_run, 500);
    assert_eq!(report.invariant_violations, 0);
    assert_eq!(report.liveness_recoveries, 500);
    assert!(report.total_commands_committed >= 500);
}

#[test]
fn gate2_stale_leader_fencing_and_monotonic_tokens() {
    let report = run_stale_leader_fencing_gate();
    assert_ne!(report.old_leader, report.new_leader);
    assert_eq!(report.stale_proposals_rejected_or_overwritten, 2);
    assert!(report.strictly_monotonic);
    assert!(report.new_leader_leases_granted >= 4);
}
