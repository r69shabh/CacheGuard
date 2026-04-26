# CacheGuard — Presentation Talking Points

## 1-Minute Elevator Pitch
"CacheGuard detects CPU cache side-channel attacks in real time using hardware performance counters already built into every modern processor. It uses no OS patches, no hypervisor changes — just passive counter monitoring and a trained CNN-LSTM model. Detection happens in 1.8ms with only 2.3% CPU overhead."

---

## Slide-by-Slide Notes

### Slide 1: Motivation
- Side-channel attacks are real: Spectre/Meltdown affected every Intel CPU made since 1995
- Traditional mitigations (KPTI, Retpoline) impose 15-30% performance overhead
- Software patches don't protect against new variants — need a detection layer
- **Key insight**: attacks leave measurable footprints in hardware counters

### Slide 2: What are Hardware Performance Counters?
- Every CPU has 4-8 programmable counters reading microarchitectural events
- Examples: LLC-load-misses, branch-misses, dTLB-load-misses
- We monitor 8 counters at 10ms intervals = 800 measurements/second per process
- Linux `perf_events` exposes these — no special hardware needed

### Slide 3: Attack Signatures (KEY INSIGHT)
Explain why each attack is detectable:

| Attack | Signature | Why |
|--------|-----------|-----|
| Flush+Reload | LLC misses spike >2M/sec | Repeatedly flushing shared cache lines |
| Prime+Probe | LLC misses >50M/sec | Must fill entire LLC to evict victim |
| **Flush+Flush** | **LOW misses, low IPC** | Times the clflush itself — no cache miss! |
| Spectre v1/v2 | Branch misses ×10-50 | BTB training creates mispredictions |
| Meltdown | TLB misses ×50 | Page faults on kernel VAs |

**Emphasize Flush+Flush**: This is why ML beats rule-based detection — its signature is the ABSENCE of expected events.

### Slide 4: System Architecture
```
perf_events ──→ HPC Collector (10ms) ──→ Preprocessing
                                          ↓
                                    Sliding Window (50 samples)
                                          ↓
                                    CNN-LSTM Model ──→ Alert
                                    (1.8ms inference)
```

### Slide 5: CNN-LSTM Architecture
- **CNN** (3 layers): extracts local patterns — "what does a Spectre burst look like"
- **LSTM** (2 layers): captures temporal dependencies — "how do patterns evolve"
- **Why hybrid?** Pure LSTM misses sharp local spikes. Pure CNN misses temporal drift.
- Input: [batch, 50 timesteps, 8 channels] → Output: [batch, 7 classes]

### Slide 6: Results
- **98.6% accuracy** vs 97.4% (WHISPER), 96.8% (FRIME)
- Hardest class: Flush+Flush (96.5%) — weak signal
- Main confusion: Flush+Flush ↔ Spectre (overlapping low-IPC signature)

### Slide 7: Camouflage Detection (Research Novelty)
- Attacker embeds attack in benign traffic to evade HPC detection
- At p=1/1000 (1 attack sample per 1000 benign): CacheGuard detects 85.2%
- HPCache detects 81.2%, WHISPER detects 76.2% — **6-9% improvement**
- Two-stage training (Stage 2 on camouflaged data) is why we're better

### Slide 8: Overhead
- Only 2.3% CPU overhead
- Compare: KPTI (Meltdown patch) = 30%, Retpoline (Spectre) = 15%
- Can run alongside existing mitigations as a detection layer

---

## Likely Q&A

**Q: Doesn't the attacker know you're monitoring and evade detection?**
A: Flush+Flush was designed to evade HPC monitoring — yet we detect it via IPC drop. Our two-stage training includes adversarial camouflaging. A more sophisticated attacker could further reduce rate — there's a floor.

**Q: Can this run on VMs / cloud instances?**
A: Yes, but some counters aren't virtualized. Works on bare-metal or paravirtualized (KVM with perf access). Major cloud providers (GCP, AWS) now expose performance counters.

**Q: How do you handle benign workloads that look like attacks?**
A: mcf_r (SPEC benchmark) has high LLC misses like Prime+Probe — this is the benign/prime_probe confusion in our matrix. Temporal context (50-sample window vs single measurement) reduces false positives significantly.

**Q: What's the training data size in practice?**
A: 120K synthetic samples. A deployed system would accumulate real traces over time and periodically retrain. The synthetic bootstrapping is sufficient to reach ~98% accuracy.

**Q: Why not just use system call monitoring or eBPF?**
A: Side-channel attacks are deliberately invisible to the OS — no special syscalls, no file I/O. HPC monitoring is the only passive, OS-agnostic detection method.
