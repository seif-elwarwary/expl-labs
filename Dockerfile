# syntax=docker/dockerfile:1

FROM rust:1-bookworm AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    pkg-config \
    libssl-dev \
    clang \
    && rm -rf /var/lib/apt/lists/*

COPY Cargo.toml Cargo.lock* ./
COPY labs ./labs

# Build in two cached steps using BuildKit cache mounts so rebuilds are fast and
# never recompute crates.io downloads or unchanged crates.
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/app/target \
    cargo build --release -p lab01-bitcask -p lab02-shadow-proxy -p lab03-minirun -p lab04-raft -p lab05-control-plane -p lab06-ebpf-tracer && \
    mkdir -p /out && \
    cp target/release/lab01-bitcask \
       target/release/lab02-shadow-proxy \
       target/release/lab03-minirun \
       target/release/lab04-raft \
       target/release/lab05-control-plane \
       target/release/lab06-ebpf-tracer \
       /out/

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/app/target \
    cargo build --release -p lab07-vectorized-sql -p lab08-simd-gpu -p lab09-inference-server && \
    cp target/release/lab07-vectorized-sql \
       target/release/lab08-simd-gpu \
       target/release/lab09-inference-server \
       /out/

# Final runtime image with Linux kernel diagnostics (strace, iproute2, procps) and
# Mesa Lavapipe software Vulkan so wgpu WGSL shaders run even on headless CPU hosts
# (and automatically accelerate on RTX/AMD GPUs when /dev/dri or --gpus is mounted).
FROM debian:bookworm-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    strace \
    iproute2 \
    procps \
    mesa-vulkan-drivers \
    libvulkan1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /out/* /usr/local/bin/
COPY labs/lab03-minirun/examples /app/examples
COPY scripts/run-all.sh /usr/local/bin/run-all-labs
RUN chmod +x /usr/local/bin/run-all-labs

CMD ["run-all-labs"]
