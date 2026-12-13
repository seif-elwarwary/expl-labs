use bytes::{Buf, BufMut, BytesMut};
use crc32fast::Hasher;
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;

/// Fixed binary header size:
/// CRC32 (4) + Timestamp (8) + KeyLen (4) + ValLen (4) + Flags (1) = 21 bytes.
pub const HEADER_SIZE: usize = 21;

/// Maximum single key or value length allowed to protect against corrupted
/// length prefixes attempting multi-gigabyte allocations during recovery.
pub const MAX_PAYLOAD_LEN: u32 = 64 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum RecordFlags {
    Standard = 0x00,
    Tombstone = 0x01,
}

impl TryFrom<u8> for RecordFlags {
    type Error = FormatError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0x00 => Ok(RecordFlags::Standard),
            0x01 => Ok(RecordFlags::Tombstone),
            other => Err(FormatError::InvalidFlags(other)),
        }
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum FormatError {
    #[error("truncated header: expected {HEADER_SIZE} bytes, got {0}")]
    TruncatedHeader(usize),
    #[error("truncated payload: expected {expected} bytes, got {actual}")]
    TruncatedPayload { expected: usize, actual: usize },
    #[error("invalid record flag byte: 0x{0:02x}")]
    InvalidFlags(u8),
    #[error("payload length exceeds sanity bound: {0} bytes")]
    PayloadTooLarge(u32),
    #[error("CRC32 mismatch: expected 0x{expected:08x}, computed 0x{actual:08x}")]
    CrcMismatch { expected: u32, actual: u32 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordHeader {
    pub crc32: u32,
    pub timestamp_ms: u64,
    pub key_len: u32,
    pub val_len: u32,
    pub flags: RecordFlags,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    pub timestamp_ms: u64,
    pub flags: RecordFlags,
    pub key: Vec<u8>,
    pub value: Vec<u8>,
}

impl Record {
    pub fn standard(key: Vec<u8>, value: Vec<u8>) -> Self {
        Self {
            timestamp_ms: now_millis(),
            flags: RecordFlags::Standard,
            key,
            value,
        }
    }

    pub fn tombstone(key: Vec<u8>) -> Self {
        Self {
            timestamp_ms: now_millis(),
            flags: RecordFlags::Tombstone,
            key,
            value: Vec::new(),
        }
    }

    /// Encode into the on-disk wire frame:
    /// [CRC32:4][Timestamp:8][KeyLen:4][ValLen:4][Flags:1][Key:K][Val:V]
    pub fn encode(&self) -> BytesMut {
        let key_len = u32::try_from(self.key.len()).expect("key exceeds u32::MAX");
        let val_len = u32::try_from(self.value.len()).expect("value exceeds u32::MAX");
        let total = HEADER_SIZE + self.key.len() + self.value.len();

        let mut buf = BytesMut::with_capacity(total);
        // Reserve space for CRC32, compute over the remaining frame bytes.
        buf.put_u32_le(0);
        buf.put_u64_le(self.timestamp_ms);
        buf.put_u32_le(key_len);
        buf.put_u32_le(val_len);
        buf.put_u8(self.flags as u8);
        buf.put_slice(&self.key);
        buf.put_slice(&self.value);

        let crc = compute_crc(&buf[4..]);
        buf[0..4].copy_from_slice(&crc.to_le_bytes());
        buf
    }

    pub fn decode_header(raw: &[u8]) -> Result<RecordHeader, FormatError> {
        if raw.len() < HEADER_SIZE {
            return Err(FormatError::TruncatedHeader(raw.len()));
        }
        let mut slice = &raw[..HEADER_SIZE];
        let crc32 = slice.get_u32_le();
        let timestamp_ms = slice.get_u64_le();
        let key_len = slice.get_u32_le();
        let val_len = slice.get_u32_le();
        let flags = RecordFlags::try_from(slice.get_u8())?;

        if key_len > MAX_PAYLOAD_LEN {
            return Err(FormatError::PayloadTooLarge(key_len));
        }
        if val_len > MAX_PAYLOAD_LEN {
            return Err(FormatError::PayloadTooLarge(val_len));
        }

        Ok(RecordHeader {
            crc32,
            timestamp_ms,
            key_len,
            val_len,
            flags,
        })
    }

    /// Decode a complete record from `raw`, returning `(record, bytes_consumed)`.
    pub fn decode(raw: &[u8]) -> Result<(Self, usize), FormatError> {
        let hdr = Self::decode_header(raw)?;
        let payload_len = (hdr.key_len as usize) + (hdr.val_len as usize);
        let total_len = HEADER_SIZE + payload_len;
        if raw.len() < total_len {
            return Err(FormatError::TruncatedPayload {
                expected: payload_len,
                actual: raw.len() - HEADER_SIZE,
            });
        }

        let actual_crc = compute_crc(&raw[4..total_len]);
        if actual_crc != hdr.crc32 {
            return Err(FormatError::CrcMismatch {
                expected: hdr.crc32,
                actual: actual_crc,
            });
        }

        let key_start = HEADER_SIZE;
        let val_start = key_start + hdr.key_len as usize;
        let key = raw[key_start..val_start].to_vec();
        let value = raw[val_start..total_len].to_vec();

        Ok((
            Record {
                timestamp_ms: hdr.timestamp_ms,
                flags: hdr.flags,
                key,
                value,
            },
            total_len,
        ))
    }
}

pub fn compute_crc(bytes: &[u8]) -> u32 {
    let mut hasher = Hasher::new();
    hasher.update(bytes);
    hasher.finalize()
}

pub fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}
