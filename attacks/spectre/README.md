# Spectre v1 & v2 PoCs

## Spectre v1: Bounds Check Bypass
```bash
make spectre_v1
./spectre_v1 [bytes_to_read=15]
```
Trains branch predictor on valid array accesses, then causes speculative out-of-bounds read.

**HPC Signature:** Branch misses spike 10-50x from BTB training and misprediction.

## Spectre v2: Branch Target Injection
```bash
make spectre_v2
./spectre_v2 [rounds=1000000]
```
Poisons the Branch Target Buffer (BTB) with alternating indirect call targets.

**HPC Signature:** Even higher branch misses from repeated indirect branch mispredictions.
