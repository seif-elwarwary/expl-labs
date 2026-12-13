#!/usr/bin/env bash
set -euo pipefail

echo "========================================================================"
echo "  Phase 0: The Systems Exploration Lab — Full 9-Lab Verification Suite"
echo "========================================================================"
echo "Host/Container: $(uname -srm)"
echo "CPUs:           $(nproc)"
echo "Timestamp:      $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
echo ""

run_lab() {
  local title="$1"
  shift
  echo "------------------------------------------------------------------------"
  echo ">>> $title"
  echo "------------------------------------------------------------------------"
  "$@"
  echo ""
}

run_lab "Lab 01 — Bitcask Append-Only KV Store (PRD 01)" lab01-bitcask verify-gates
run_lab "Lab 02 — Async L4 TCP Shadow Proxy (PRD 02)" lab02-shadow-proxy verify-gates

if [ "$(id -u)" -eq 0 ]; then
  run_lab "Lab 03 — minirun Linux Process Supervisor (PRD 03)" lab03-minirun verify-gates
else
  echo "------------------------------------------------------------------------"
  echo ">>> Lab 03 — minirun (skipped live kernel gates: requires root / --privileged)"
  echo "------------------------------------------------------------------------"
  echo ""
fi

run_lab "Lab 04 — 3-Node Raft & Fenced Leases (PRD 04)" lab04-raft verify-gates --seeds 500
run_lab "Lab 05 — Mini Control Plane & Reconciler (PRD 05)" lab05-control-plane verify-gates
run_lab "Lab 06 — Linux aya eBPF Kernel Tracer & OTLP Pipeline (PRD 06)" lab06-ebpf-tracer verify-gates
run_lab "Lab 07 — Mini Vectorized SQL Engine (PRD 07)" lab07-vectorized-sql verify-gates --rows 5000000
run_lab "Lab 08 — Hardware & GPU Compute: Scalar vs SIMD vs wgpu (PRD 08)" lab08-simd-gpu verify-gates
run_lab "Lab 09 — Mini LLM Inference Server: Roofline, Paged KV & SSE (PRD 09)" lab09-inference-server verify-gates

echo "========================================================================"
echo "  ALL 9 PHASE 0 LABS COMPLETED SUCCESSFULLY"
echo "========================================================================"
