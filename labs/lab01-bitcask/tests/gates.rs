use lab01_bitcask::{Bitcask, SyncPolicy, HEADER_SIZE};
use proptest::prelude::*;
use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use tempfile::TempDir;

#[derive(Debug, Clone)]
enum Op {
    Set(u8, Vec<u8>),
    Delete(u8),
    Get(u8),
    Compact,
    Reopen,
}

fn op_strategy() -> impl Strategy<Value = Op> {
    prop_oneof![
        5 => (0u8..24, prop::collection::vec(any::<u8>(), 0..128)).prop_map(|(k, v)| Op::Set(k, v)),
        2 => (0u8..24).prop_map(Op::Delete),
        3 => (0u8..24).prop_map(Op::Get),
        1 => Just(Op::Compact),
        1 => Just(Op::Reopen),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Gate 1: Differential property test against std::collections::BTreeMap.
    #[test]
    fn differential_against_btreemap(ops in prop::collection::vec(op_strategy(), 1..120)) {
        let tmp = TempDir::new().unwrap();
        let mut store = Bitcask::open(tmp.path(), SyncPolicy::None).unwrap();
        let mut model: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();

        for op in ops {
            match op {
                Op::Set(k, v) => {
                    let key = vec![k];
                    store.set(&key, &v).unwrap();
                    model.insert(key, v);
                }
                Op::Delete(k) => {
                    let key = vec![k];
                    store.delete(&key).unwrap();
                    model.remove(&key);
                }
                Op::Get(k) => {
                    let key = vec![k];
                    prop_assert_eq!(store.get(&key).unwrap(), model.get(&key).cloned());
                }
                Op::Compact => {
                    store.compact().unwrap();
                }
                Op::Reopen => {
                    drop(store);
                    store = Bitcask::open(tmp.path(), SyncPolicy::None).unwrap();
                }
            }
        }

        // Final full-state equivalence check across all possible keys.
        prop_assert_eq!(store.len(), model.len());
        for k in 0u8..24 {
            let key = vec![k];
            prop_assert_eq!(store.get(&key).unwrap(), model.get(&key).cloned());
        }
    }
}

/// Gate 2: Mid-header truncation, mid-payload truncation, and random bit-flips.
#[test]
fn torn_write_and_bitflip_recovery() {
    let tmp = TempDir::new().unwrap();
    let mut store = Bitcask::open(tmp.path(), SyncPolicy::Always).unwrap();
    store.set(b"alpha", b"1111111111").unwrap();
    store.set(b"beta", b"2222222222").unwrap();
    let good_offset = store.log_size_bytes();

    // Write a third record, then truncate it mid-header.
    store.set(b"gamma", b"3333333333").unwrap();
    let path = store.data_file_path().to_path_buf();
    drop(store);

    {
        let f = OpenOptions::new().write(true).open(&path).unwrap();
        f.set_len(good_offset + (HEADER_SIZE as u64 / 2)).unwrap();
        f.sync_all().unwrap();
    }

    let mut store = Bitcask::open(tmp.path(), SyncPolicy::Always).unwrap();
    assert!(store.recovery_stats().corruption_detected);
    assert_eq!(store.get(b"alpha").unwrap(), Some(b"1111111111".to_vec()));
    assert_eq!(store.get(b"beta").unwrap(), Some(b"2222222222".to_vec()));
    assert_eq!(store.get(b"gamma").unwrap(), None);

    // Append another record, then truncate mid-payload.
    let good_offset2 = store.log_size_bytes();
    store.set(b"delta", b"44444444444444444444").unwrap();
    drop(store);

    {
        let f = OpenOptions::new().write(true).open(&path).unwrap();
        f.set_len(good_offset2 + HEADER_SIZE as u64 + 7).unwrap();
        f.sync_all().unwrap();
    }

    let mut store = Bitcask::open(tmp.path(), SyncPolicy::Always).unwrap();
    assert!(store.recovery_stats().corruption_detected);
    assert_eq!(store.get(b"delta").unwrap(), None);
    assert_eq!(store.len(), 2);

    // Append a record and flip a bit in its payload.
    store.set(b"epsilon", b"5555555555").unwrap();
    let end_offset = store.log_size_bytes();
    drop(store);

    {
        let mut f = OpenOptions::new().read(true).write(true).open(&path).unwrap();
        let mut byte = [0u8; 1];
        f.seek(SeekFrom::Start(end_offset - 3)).unwrap();
        f.read_exact(&mut byte).unwrap();
        byte[0] ^= 0x04;
        f.seek(SeekFrom::Start(end_offset - 3)).unwrap();
        f.write_all(&byte).unwrap();
        f.sync_all().unwrap();
    }

    let mut store = Bitcask::open(tmp.path(), SyncPolicy::Always).unwrap();
    assert!(store.recovery_stats().corruption_detected);
    assert_eq!(store.get(b"epsilon").unwrap(), None);
    assert_eq!(store.len(), 2);
}

/// Gate 3: Crash-boundary directory fsync & compaction durability.
#[test]
fn compaction_reclaims_space_and_syncs_dir() {
    let tmp = TempDir::new().unwrap();
    let mut store = Bitcask::open(tmp.path(), SyncPolicy::Always).unwrap();
    assert_eq!(store.dir_fsync_count(), 1);

    for i in 0..50 {
        store.set(b"hot-key", format!("version-{i}").as_bytes()).unwrap();
    }
    store.set(b"dead-key", b"goodbye").unwrap();
    store.delete(b"dead-key").unwrap();

    let stats = store.compact().unwrap();
    assert_eq!(stats.keys_retained, 1);
    assert!(stats.bytes_reclaimed > 500);
    assert_eq!(store.dir_fsync_count(), 2);
    drop(store);

    let mut reopened = Bitcask::open(tmp.path(), SyncPolicy::Always).unwrap();
    assert_eq!(reopened.get(b"hot-key").unwrap(), Some(b"version-49".to_vec()));
    assert_eq!(reopened.get(b"dead-key").unwrap(), None);
}
