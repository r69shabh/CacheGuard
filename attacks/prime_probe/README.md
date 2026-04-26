# Prime+Probe PoC

Detects LLC cache set occupancy changes by priming sets and timing re-access.

## Build & Run
```bash
make
./prime_probe [threshold_cycles=200] [iterations=100000]
```

## How it works
1. PRIME: fill target LLC sets with attacker data
2. Wait for victim to potentially evict those lines
3. PROBE: access same data and time — slow = victim evicted our line

## HPC Signature
- LLC misses spike to >50M/sec (filling entire LLC)
- LLC refs very high
- Instructions/cycle ratio drops
