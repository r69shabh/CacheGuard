# Flush+Reload PoC

Demonstrates cache timing side channel via CLFLUSH + reload timing.

## Build & Run
```bash
make
./flush_reload [threshold_cycles=150] [iterations=1000000]
```

## How it works
1. Flush target cache line with `CLFLUSH`
2. Wait briefly (victim would access here in a real attack)
3. Time a reload — fast (<threshold cycles) = cache hit = victim accessed the line

## HPC Signature
- LLC misses spike to ~2.5M/sec
- LLC refs increase significantly
- IPC drops due to flush overhead
