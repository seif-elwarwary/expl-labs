use std::net::SocketAddr;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct ProxyConfig {
    pub listen_addr: SocketAddr,
    pub primary_addr: SocketAddr,
    pub shadow_addr: SocketAddr,
    pub connect_timeout: Duration,
    pub io_timeout: Duration,
    pub chunk_size: usize,
    pub shadow_channel_cap: usize,
}

impl ProxyConfig {
    pub fn new(listen_addr: SocketAddr, primary_addr: SocketAddr, shadow_addr: SocketAddr) -> Self {
        Self {
            listen_addr,
            primary_addr,
            shadow_addr,
            connect_timeout: Duration::from_millis(500),
            io_timeout: Duration::from_secs(5),
            chunk_size: 16 * 1024,
            shadow_channel_cap: 32,
        }
    }

    /// Strict upper bound on per-connection shadow queue memory (bytes).
    pub fn max_shadow_bytes_per_conn(&self) -> usize {
        self.chunk_size * self.shadow_channel_cap
    }
}
