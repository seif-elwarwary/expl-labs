#![no_std]

pub const EVENT_TCP_RETRANSMIT: u32 = 1;
pub const EVENT_TCP_CONNECT_LATENCY: u32 = 2;
pub const EVENT_TCP_CLOSE_DURATION: u32 = 3;
pub const EVENT_BLOCK_IO_LATENCY: u32 = 4;

/// Fixed-size `#[repr(C)]` event struct streamed from kernel eBPF RingBuf to userspace.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "user", derive(serde::Serialize, serde::Deserialize))]
pub struct KernelEvent {
    pub kind: u32,
    pub pid: u32,
    pub ts_ns: u64,
    pub latency_ns: u64,
    pub src_ip: u32,
    pub dst_ip: u32,
    pub src_port: u16,
    pub dst_port: u16,
    pub dev: u32,
    pub bytes: u32,
    pub is_write: u8,
    pub _pad: [u8; 3],
    pub comm: [u8; 16],
}

impl KernelEvent {
    pub const fn zeroed() -> Self {
        Self {
            kind: 0,
            pid: 0,
            ts_ns: 0,
            latency_ns: 0,
            src_ip: 0,
            dst_ip: 0,
            src_port: 0,
            dst_port: 0,
            dev: 0,
            bytes: 0,
            is_write: 0,
            _pad: [0; 3],
            comm: [0; 16],
        }
    }
}
