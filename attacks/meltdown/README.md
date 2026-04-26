# Meltdown PoC (Educational)

## Build & Run
```bash
make
./meltdown [iterations=500000]
```

On KPTI-patched kernels (all modern Linux), kernel memory reads will fault every time.
This PoC generates the distinctive HPC signature (high TLB misses) used for detection.

## HPC Signature
- dTLB misses spike dramatically (repeated page faults on kernel virtual addresses)
- LLC misses increase due to probe array accesses
- Page fault count visible in dTLB-load-misses counter
