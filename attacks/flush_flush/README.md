# Flush+Flush PoC

A stealthier variant of Flush+Reload that times the CLFLUSH instruction itself.

## Build & Run
```bash
make
./flush_flush [threshold_cycles=170] [iterations=1000000]
```

## Why it's stealthy
Traditional HPC detection looks for LLC miss spikes. Flush+Flush doesn't cause cache misses — it only times how long CLFLUSH takes (slow = line was in cache = victim accessed it).

## HPC Signature (unique — LOW misses!)
- LLC misses: **NOT elevated** (no cache miss needed)
- IPC drops 15-20% (constant clflush overhead)
- Instruction count drops
- This is why rule-based HPC detection fails on Flush+Flush
