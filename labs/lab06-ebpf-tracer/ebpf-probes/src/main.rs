#![no_std]
#![no_main]

use aya_ebpf::{
    helpers::{bpf_get_current_comm, bpf_get_current_pid_tgid, bpf_ktime_get_ns},
    macros::{kprobe, kretprobe, map, tracepoint},
    maps::{HashMap, PerCpuArray, RingBuf},
    programs::{ProbeContext, RetProbeContext, TracePointContext},
};
use lab06_ebpf_common::{
    KernelEvent, EVENT_BLOCK_IO_LATENCY, EVENT_TCP_CLOSE_DURATION, EVENT_TCP_CONNECT_LATENCY,
    EVENT_TCP_RETRANSMIT,
};

/// Lock-free kernel->userspace ring buffer (256 KiB).
#[map]
static EVENTS: RingBuf = RingBuf::with_byte_size(256 * 1024, 0);

/// Per-CPU drop counter incremented whenever `EVENTS` ring buffer is full.
#[map]
static DROPPED_EVENTS: PerCpuArray<u64> = PerCpuArray::with_max_entries(1, 0);

/// In-flight TCP connect start timestamps keyed by `pid_tgid`.
#[map]
static CONNECT_START_NS: HashMap<u64, u64> = HashMap::with_max_entries(16_384, 0);

/// In-flight TCP socket open timestamps keyed by `struct sock *`.
#[map]
static SOCK_OPEN_NS: HashMap<u64, u64> = HashMap::with_max_entries(16_384, 0);

/// In-flight block I/O issue timestamps keyed by `(dev << 32) ^ sector`.
#[map]
static BLOCK_START_NS: HashMap<u64, u64> = HashMap::with_max_entries(16_384, 0);

#[inline(always)]
fn emit_event(ev: KernelEvent) {
    if let Some(mut entry) = EVENTS.reserve::<KernelEvent>(0) {
        entry.write(ev);
        entry.submit(0);
    } else if let Some(ptr) = DROPPED_EVENTS.get_ptr_mut(0) {
        unsafe {
            *ptr += 1;
        }
    }
}

/// 1. Network Retransmit Probe: `tracepoint/tcp/tcp_retransmit_skb`
#[tracepoint]
pub fn tcp_retransmit_skb(ctx: TracePointContext) -> u32 {
    match try_tcp_retransmit(ctx) {
        Ok(ret) => ret,
        Err(_) => 0,
    }
}

fn try_tcp_retransmit(ctx: TracePointContext) -> Result<u32, i64> {
    let pid = (bpf_get_current_pid_tgid() >> 32) as u32;
    let mut ev = KernelEvent::zeroed();
    ev.kind = EVENT_TCP_RETRANSMIT;
    ev.pid = pid;
    ev.ts_ns = unsafe { bpf_ktime_get_ns() };
    // Standard tracepoint layout offsets on Linux x86_64 tcp_retransmit_skb:
    // sport @ 24 (u16), dport @ 26 (u16)
    ev.src_port = unsafe { ctx.read_at::<u16>(24).unwrap_or(0) };
    ev.dst_port = unsafe { ctx.read_at::<u16>(26).unwrap_or(0) };
    if let Ok(comm) = bpf_get_current_comm() {
        ev.comm = comm;
    }
    emit_event(ev);
    Ok(0)
}

/// 2a. Socket Latency Probe: `kprobe/tcp_v4_connect`
#[kprobe]
pub fn tcp_v4_connect_enter(ctx: ProbeContext) -> u32 {
    let pid_tgid = bpf_get_current_pid_tgid();
    let now = unsafe { bpf_ktime_get_ns() };
    let _ = CONNECT_START_NS.insert(&pid_tgid, &now, 0);
    if let Some(sk_ptr) = ctx.arg::<u64>(0) {
        let _ = SOCK_OPEN_NS.insert(&sk_ptr, &now, 0);
    }
    0
}

/// 2b. Socket Latency Probe: `kretprobe/tcp_v4_connect`
#[kretprobe]
pub fn tcp_v4_connect_exit(_ctx: RetProbeContext) -> u32 {
    let pid_tgid = bpf_get_current_pid_tgid();
    let now = unsafe { bpf_ktime_get_ns() };
    if let Some(&start) = unsafe { CONNECT_START_NS.get(&pid_tgid) } {
        let _ = CONNECT_START_NS.remove(&pid_tgid);
        let mut ev = KernelEvent::zeroed();
        ev.kind = EVENT_TCP_CONNECT_LATENCY;
        ev.pid = (pid_tgid >> 32) as u32;
        ev.ts_ns = now;
        ev.latency_ns = now.saturating_sub(start);
        if let Ok(comm) = bpf_get_current_comm() {
            ev.comm = comm;
        }
        emit_event(ev);
    }
    0
}

/// 2c. Socket Close Duration Probe: `kprobe/tcp_close`
#[kprobe]
pub fn tcp_close_enter(ctx: ProbeContext) -> u32 {
    let now = unsafe { bpf_ktime_get_ns() };
    if let Some(sk_ptr) = ctx.arg::<u64>(0) {
        if let Some(&start) = unsafe { SOCK_OPEN_NS.get(&sk_ptr) } {
            let _ = SOCK_OPEN_NS.remove(&sk_ptr);
            let mut ev = KernelEvent::zeroed();
            ev.kind = EVENT_TCP_CLOSE_DURATION;
            ev.pid = (bpf_get_current_pid_tgid() >> 32) as u32;
            ev.ts_ns = now;
            ev.latency_ns = now.saturating_sub(start);
            if let Ok(comm) = bpf_get_current_comm() {
                ev.comm = comm;
            }
            emit_event(ev);
        }
    }
    0
}

/// 3a. Block I/O Issue Probe: `tracepoint/block/block_rq_issue`
#[tracepoint]
pub fn block_rq_issue(ctx: TracePointContext) -> u32 {
    let dev = unsafe { ctx.read_at::<u32>(8).unwrap_or(0) };
    let sector = unsafe { ctx.read_at::<u64>(16).unwrap_or(0) };
    let key = ((dev as u64) << 32) ^ sector;
    let now = unsafe { bpf_ktime_get_ns() };
    let _ = BLOCK_START_NS.insert(&key, &now, 0);
    0
}

/// 3b. Block I/O Completion Probe: `tracepoint/block/block_rq_complete`
#[tracepoint]
pub fn block_rq_complete(ctx: TracePointContext) -> u32 {
    let dev = unsafe { ctx.read_at::<u32>(8).unwrap_or(0) };
    let sector = unsafe { ctx.read_at::<u64>(16).unwrap_or(0) };
    let nr_sector = unsafe { ctx.read_at::<u32>(24).unwrap_or(0) };
    let key = ((dev as u64) << 32) ^ sector;
    let now = unsafe { bpf_ktime_get_ns() };
    if let Some(&start) = unsafe { BLOCK_START_NS.get(&key) } {
        let _ = BLOCK_START_NS.remove(&key);
        let mut ev = KernelEvent::zeroed();
        ev.kind = EVENT_BLOCK_IO_LATENCY;
        ev.pid = (bpf_get_current_pid_tgid() >> 32) as u32;
        ev.ts_ns = now;
        ev.latency_ns = now.saturating_sub(start);
        ev.dev = dev;
        ev.bytes = nr_sector.saturating_mul(512);
        if let Ok(comm) = bpf_get_current_comm() {
            ev.comm = comm;
        }
        emit_event(ev);
    }
    0
}

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    loop {}
}
