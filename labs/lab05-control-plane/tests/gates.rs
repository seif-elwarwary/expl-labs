use lab05_control_plane::{
    BackoffTracker, ClusterState, InstanceRecord, RolloutStep, ServiceSpec, StateStore,
};
use lab05_control_plane::rollout::plan_next_step;
use tempfile::TempDir;

#[test]
fn atomic_state_store_roundtrips_and_bumps_fencing_epoch() {
    let tmp = TempDir::new().unwrap();
    let store = StateStore::new(tmp.path()).unwrap();
    let spec = ServiceSpec {
        service_name: "api".into(),
        replicas: 3,
        version: "v1".into(),
        previous_stable_version: None,
        max_surge: 1,
        max_unavailable: 1,
        health_path: "/health/ready".into(),
        failure_threshold: 3,
        backoff_base_ms: 100,
        backoff_max_ms: 3200,
    };
    let mut state = ClusterState::new(spec, "c1".into());
    let e1 = store.acquire_fenced_lease(&mut state, "c1").unwrap();
    let e2 = store.acquire_fenced_lease(&mut state, "c2").unwrap();
    assert!(e2 > e1);

    let reloaded = store.load().unwrap();
    assert_eq!(reloaded.fencing_epoch, e2);
    assert_eq!(reloaded.leader_id, "c2");
}

#[test]
fn rollout_planner_triggers_auto_rollback_on_bad_canary() {
    let spec = ServiceSpec {
        service_name: "api".into(),
        replicas: 2,
        version: "v3-bad".into(),
        previous_stable_version: Some("v2".into()),
        max_surge: 1,
        max_unavailable: 1,
        health_path: "/health/ready".into(),
        failure_threshold: 3,
        backoff_base_ms: 100,
        backoff_max_ms: 3200,
    };
    let mut state = ClusterState::new(spec, "c1".into());
    state.instances.insert(
        "old-1".into(),
        InstanceRecord {
            id: "old-1".into(),
            pid: 100,
            port: 8001,
            version: "v2".into(),
            ready: true,
            consecutive_failures: 0,
            started_at_ms: 0,
        },
    );
    state.instances.insert(
        "canary-1".into(),
        InstanceRecord {
            id: "canary-1".into(),
            pid: 101,
            port: 8002,
            version: "v3-bad".into(),
            ready: false,
            consecutive_failures: 3,
            started_at_ms: 0,
        },
    );
    match plan_next_step(&state) {
        RolloutStep::Rollback {
            failed_version,
            restored_version,
            remove_ids,
        } => {
            assert_eq!(failed_version, "v3-bad");
            assert_eq!(restored_version, "v2");
            assert_eq!(remove_ids, vec!["canary-1".to_string()]);
        }
        other => panic!("expected Rollback, got {:?}", other),
    }
}

#[test]
fn backoff_is_exponential_and_bounded() {
    let b = BackoffTracker::new(100, 1000);
    assert_eq!(b.delay_ms(0), 0);
    assert_eq!(b.delay_ms(1), 100);
    assert_eq!(b.delay_ms(2), 200);
    assert_eq!(b.delay_ms(3), 400);
    assert_eq!(b.delay_ms(4), 800);
    assert_eq!(b.delay_ms(5), 1000);
    assert_eq!(b.delay_ms(10), 1000);
}
