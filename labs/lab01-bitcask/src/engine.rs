use crate::format::{FormatError, Record, RecordFlags, HEADER_SIZE};
use serde::Serialize;
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use thiserror::Error;

const DATA_FILE_NAME: &str = "bitcask.log";
const COMPACT_TMP_NAME: &str = "bitcask.log.compact.tmp";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum SyncPolicy {
    /// Execute `sync_data()` (fdatasync) after every single write.
    Always,
    /// Rely on OS page cache flushing heuristics.
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogPointer {
    pub file_id: u64,
    pub offset: u64,
    pub len: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct RecoveryStats {
    pub records_replayed: usize,
    pub live_keys: usize,
    pub valid_bytes: u64,
    pub truncated_bytes: u64,
    pub corruption_detected: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct CompactionStats {
    pub keys_retained: usize,
    pub bytes_before: u64,
    pub bytes_after: u64,
    pub bytes_reclaimed: u64,
}

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("corrupt record at offset {offset}: {source}")]
    CorruptRecord { offset: u64, source: FormatError },
}

pub struct Bitcask {
    dir: PathBuf,
    data_path: PathBuf,
    file: File,
    file_id: u64,
    write_offset: u64,
    sync_policy: SyncPolicy,
    keydir: HashMap<Vec<u8>, LogPointer>,
    recovery_stats: RecoveryStats,
    dir_fsync_count: u64,
}

impl Bitcask {
    /// Open or create a Bitcask store in `dir` with the specified `SyncPolicy`.
    /// Rebuilds the in-memory `KeyDir` sequentially and truncates any torn or
    /// corrupted tail record safely back to the last valid offset.
    pub fn open<P: AsRef<Path>>(dir: P, sync_policy: SyncPolicy) -> Result<Self, EngineError> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;

        // Clean up any abandoned compaction temp file from an earlier crash.
        let tmp_path = dir.join(COMPACT_TMP_NAME);
        if tmp_path.exists() {
            let _ = fs::remove_file(&tmp_path);
            sync_dir(&dir)?;
        }

        let data_path = dir.join(DATA_FILE_NAME);
        let existed = data_path.exists();

        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&data_path)?;

        let mut dir_fsync_count = 0;
        if !existed {
            file.sync_all()?;
            sync_dir(&dir)?;
            dir_fsync_count += 1;
        }

        let mut keydir = HashMap::new();
        let file_id = 1u64;
        let recovery_stats = Self::rebuild_keydir(&mut file, file_id, &mut keydir)?;

        if recovery_stats.corruption_detected {
            // Truncate torn/corrupt tail so subsequent appends start cleanly.
            file.set_len(recovery_stats.valid_bytes)?;
            file.sync_data()?;
        }

        let write_offset = file.seek(SeekFrom::End(0))?;

        Ok(Self {
            dir,
            data_path,
            file,
            file_id,
            write_offset,
            sync_policy,
            keydir,
            recovery_stats,
            dir_fsync_count,
        })
    }

    /// Sequentially scan the log file from offset 0, verifying CRC32 and bounds.
    /// Stops cleanly at the first torn header, torn payload, or CRC mismatch.
    fn rebuild_keydir(
        file: &mut File,
        file_id: u64,
        keydir: &mut HashMap<Vec<u8>, LogPointer>,
    ) -> Result<RecoveryStats, EngineError> {
        let file_len = file.metadata()?.len();
        file.seek(SeekFrom::Start(0))?;

        let mut offset = 0u64;
        let mut records_replayed = 0usize;
        let mut corruption_detected = false;
        let mut header_buf = [0u8; HEADER_SIZE];

        while offset < file_len {
            let remaining = (file_len - offset) as usize;
            if remaining < HEADER_SIZE {
                corruption_detected = true;
                break;
            }

            file.read_exact(&mut header_buf)?;
            let header = match Record::decode_header(&header_buf) {
                Ok(h) => h,
                Err(_) => {
                    corruption_detected = true;
                    break;
                }
            };

            let payload_len = (header.key_len as usize).saturating_add(header.val_len as usize);
            let record_len = HEADER_SIZE + payload_len;
            if remaining < record_len {
                corruption_detected = true;
                break;
            }

            let mut full_buf = vec![0u8; record_len];
            full_buf[..HEADER_SIZE].copy_from_slice(&header_buf);
            file.read_exact(&mut full_buf[HEADER_SIZE..])?;

            match Record::decode(&full_buf) {
                Ok((record, consumed)) => {
                    debug_assert_eq!(consumed, record_len);
                    match record.flags {
                        RecordFlags::Standard => {
                            keydir.insert(
                                record.key,
                                LogPointer {
                                    file_id,
                                    offset,
                                    len: record_len as u64,
                                },
                            );
                        }
                        RecordFlags::Tombstone => {
                            keydir.remove(&record.key);
                        }
                    }
                    offset += record_len as u64;
                    records_replayed += 1;
                }
                Err(_) => {
                    corruption_detected = true;
                    break;
                }
            }
        }

        Ok(RecoveryStats {
            records_replayed,
            live_keys: keydir.len(),
            valid_bytes: offset,
            truncated_bytes: file_len.saturating_sub(offset),
            corruption_detected,
        })
    }

    pub fn get(&mut self, key: &[u8]) -> Result<Option<Vec<u8>>, EngineError> {
        let Some(ptr) = self.keydir.get(key).copied() else {
            return Ok(None);
        };

        self.file.seek(SeekFrom::Start(ptr.offset))?;
        let mut buf = vec![0u8; ptr.len as usize];
        self.file.read_exact(&mut buf)?;

        let (record, _) = Record::decode(&buf).map_err(|source| EngineError::CorruptRecord {
            offset: ptr.offset,
            source,
        })?;

        match record.flags {
            RecordFlags::Standard => Ok(Some(record.value)),
            RecordFlags::Tombstone => Ok(None),
        }
    }

    pub fn set(&mut self, key: &[u8], val: &[u8]) -> Result<(), EngineError> {
        let record = Record::standard(key.to_vec(), val.to_vec());
        let encoded = record.encode();
        let offset = self.write_offset;
        let len = encoded.len() as u64;

        self.file.seek(SeekFrom::Start(offset))?;
        self.file.write_all(&encoded)?;
        if self.sync_policy == SyncPolicy::Always {
            self.file.sync_data()?;
        }

        self.write_offset += len;
        self.keydir.insert(
            key.to_vec(),
            LogPointer {
                file_id: self.file_id,
                offset,
                len,
            },
        );
        Ok(())
    }

    pub fn delete(&mut self, key: &[u8]) -> Result<(), EngineError> {
        let record = Record::tombstone(key.to_vec());
        let encoded = record.encode();
        let offset = self.write_offset;
        let len = encoded.len() as u64;

        self.file.seek(SeekFrom::Start(offset))?;
        self.file.write_all(&encoded)?;
        if self.sync_policy == SyncPolicy::Always {
            self.file.sync_data()?;
        }

        self.write_offset += len;
        self.keydir.remove(key);
        Ok(())
    }

    /// Single-pass offline compaction:
    /// 1. Write only live keys to a temporary segment file.
    /// 2. `sync_all()` the new file.
    /// 3. Atomically `rename` over the active log file.
    /// 4. `fsync` the parent directory so the rename is crash-durable.
    /// 5. Swap file handle and updated `KeyDir`.
    pub fn compact(&mut self) -> Result<CompactionStats, EngineError> {
        let bytes_before = self.write_offset;
        let tmp_path = self.dir.join(COMPACT_TMP_NAME);
        let mut tmp_file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&tmp_path)?;

        let new_file_id = self.file_id + 1;
        let mut new_keydir = HashMap::with_capacity(self.keydir.len());
        let mut new_offset = 0u64;

        // Deterministic iteration order by original offset preserves sequential reads.
        let mut entries: Vec<(Vec<u8>, LogPointer)> = self
            .keydir
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect();
        entries.sort_by_key(|(_, ptr)| ptr.offset);

        for (key, ptr) in entries {
            self.file.seek(SeekFrom::Start(ptr.offset))?;
            let mut raw = vec![0u8; ptr.len as usize];
            self.file.read_exact(&mut raw)?;

            // Verify integrity before copying into compacted file.
            let (record, _) = Record::decode(&raw).map_err(|source| EngineError::CorruptRecord {
                offset: ptr.offset,
                source,
            })?;
            debug_assert_eq!(record.flags, RecordFlags::Standard);

            tmp_file.write_all(&raw)?;
            new_keydir.insert(
                key,
                LogPointer {
                    file_id: new_file_id,
                    offset: new_offset,
                    len: ptr.len,
                },
            );
            new_offset += ptr.len;
        }

        tmp_file.sync_all()?;
        drop(tmp_file);

        fs::rename(&tmp_path, &self.data_path)?;
        sync_dir(&self.dir)?;
        self.dir_fsync_count += 1;

        let mut reopened = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&self.data_path)?;
        reopened.seek(SeekFrom::End(0))?;

        self.file = reopened;
        self.file_id = new_file_id;
        self.write_offset = new_offset;
        self.keydir = new_keydir;

        Ok(CompactionStats {
            keys_retained: self.keydir.len(),
            bytes_before,
            bytes_after: new_offset,
            bytes_reclaimed: bytes_before.saturating_sub(new_offset),
        })
    }

    pub fn len(&self) -> usize {
        self.keydir.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keydir.is_empty()
    }

    pub fn data_file_path(&self) -> &Path {
        &self.data_path
    }

    pub fn log_size_bytes(&self) -> u64 {
        self.write_offset
    }

    pub fn recovery_stats(&self) -> &RecoveryStats {
        &self.recovery_stats
    }

    pub fn dir_fsync_count(&self) -> u64 {
        self.dir_fsync_count
    }

    pub fn sync_policy(&self) -> SyncPolicy {
        self.sync_policy
    }
}

/// Explicitly `fsync` the directory descriptor so file creation and atomic renames
/// survive sudden power loss / hard resets (OSDI 2014 crash consistency rule).
pub fn sync_dir(dir: &Path) -> io::Result<()> {
    let d = File::open(dir)?;
    d.sync_all()
}
