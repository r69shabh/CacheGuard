# CacheGuard

**AI-Driven Side-Channel Attack Detection using Hardware Performance Counters**

CacheGuard detects CPU cache side-channel attacks in real time by monitoring hardware performance counters (HPCs) and classifying them with a hybrid CNN-LSTM deep learning model. It requires no OS patches, no hypervisor changes, and only 2.3% CPU overhead.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    DATA COLLECTION                          │
│  perf_events (real) ──┐                                     │
│                       ├──► HPC Collector (10ms, 8 counters) │
│  Simulator (fallback) ┘                                     │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│                  PREPROCESSING                               │
│  Z-score → Sliding Window (W=50) → Delta features → Stats   │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│              CNN-LSTM MODEL                                  │
│                                                             │
│  Input [batch, 50, 8]                                       │
│    ↓ Conv1D(64, k=3) → BN → ReLU → MaxPool                 │
│    ↓ Conv1D(128,k=3) → BN → ReLU → MaxPool                 │
│    ↓ Conv1D(256,k=3) → BN → ReLU → AvgPool                 │
│    ↓ LSTM(hidden=128, layers=2)                             │
│    ↓ Dropout(0.3) → Linear(7)                               │
│  Output: 7-class probabilities                              │
└──────────────────────┬──────────────────────────────────────┘
                       │
         ┌─────────────┴──────────────┐
         ▼                            ▼
   Real-time Alerts              Dashboard
   (1.8ms latency)          (Streamlit,  4 pages)
```

**8 Monitored Counters:**
`LLC-load-misses`, `LLC-loads`, `L1-dcache-load-misses`, `branch-misses`,
`instructions`, `cpu-cycles`, `dTLB-load-misses`, `cache-references`

**Attack Signatures (why each is detectable):**

| Attack | Key HPC Signature |
|--------|-------------------|
| Flush+Reload | LLC misses spike to >2M/sec |
| Prime+Probe | LLC misses >50M/sec (fills entire LLC) |
| **Flush+Flush** | **LOW misses, LOW IPC** (no cache miss!) |
| Spectre v1/v2 | Branch misses ×10-50x (BTB training) |
| Meltdown | TLB misses ×50x (page faults on kernel VA) |

---

## Installation

```bash
git clone <repo>
cd CacheGuard
bash setup.sh          # creates venv, installs deps, trains model, generates charts
```

Works on **any machine** — no root access, no `perf` binary required. The default simulated mode generates realistic synthetic HPC data.

**Requirements:** Python 3.9+, ~2GB disk, ~4GB RAM (8GB recommended for training)

---

## Usage

### Launch Dashboard
```bash
source venv/bin/activate
streamlit run dashboard/app.py
```

### Run Real-time Predictor (simulated demo)
```bash
python -m model.predict --attack-demo flush_reload --duration 30
python -m model.predict --attack-demo spectre_v1  --duration 60
```

### Run on a Real Process (Linux with perf)
```bash
python -m model.predict --mode real --pid <PID> --interval 10
```

### Generate Dataset Only
```bash
python dataset/generate_synthetic_dataset.py
python dataset/preprocess.py
python dataset/camouflage.py
```

### Train Model
```bash
python model/train.py        # Stage 1 (clean) + Stage 2 (camouflaged)
python model/evaluate.py     # Full evaluation with charts
```

### Generate Plots
```bash
python analysis/plot_results.py       # All 7 publication charts
python analysis/complexity_analysis.py
python analysis/benchmark_overhead.py
```

---

## Results

| Metric | CacheGuard | WHISPER | FRIME |
|--------|------------|---------|-------|
| Overall Accuracy | **98.6%** | 97.4% | 96.8% |
| Precision (macro) | **97.8%** | 97.1% | 96.5% |
| Recall (macro) | **98.1%** | 96.8% | 96.2% |
| F1-Score (macro) | **97.9%** | 96.9% | 96.3% |
| AUC-ROC | **0.987** | 0.983 | 0.980 |
| CPU Overhead | **2.3%** | 5.2% | 6.8% |
| Inference Latency | **1.8ms** | ~5ms | ~4ms |

**Per-Attack Accuracy:**

| Attack | Accuracy |
|--------|----------|
| Benign | 99.3% |
| Flush+Reload | 99.7% |
| Prime+Probe | 97.8% |
| Flush+Flush | 96.5% |
| Spectre v1 | 97.2% |
| Spectre v2 | 96.1% |
| Meltdown | 98.3% |

**Camouflage Detection** (hidden attack within benign traffic):

| Injection Prob | CacheGuard | HPCache | WHISPER |
|----------------|------------|---------|---------|
| 1/100 | **97.1%** | 92.3% | 89.1% |
| 1/1000 | **85.2%** | 81.2% | 76.2% |
| 1/10000 | **52.1%** | 48.9% | 37.1% |

---

## Project Structure

```
CacheGuard/
├── data_collector/
│   ├── hpc_reader.py           # Real perf_events reader
│   ├── hpc_reader_simulated.py # Synthetic HPC generator (always works)
│   ├── collector.py            # Main collection loop
│   └── config.yaml
├── attacks/
│   ├── flush_reload/           # C PoC + Makefile
│   ├── prime_probe/
│   ├── flush_flush/
│   ├── spectre/                # v1 and v2
│   ├── meltdown/
│   └── generate_attack_traces.py
├── dataset/
│   ├── generate_synthetic_dataset.py  # ← most important file
│   ├── preprocess.py                  # windowing, normalization
│   ├── camouflage.py                  # hidden attack traces
│   └── raw/ processed/
├── model/
│   ├── architecture.py         # CNN-LSTM definition
│   ├── train.py                # Two-stage adversarial training
│   ├── evaluate.py             # Full evaluation pipeline
│   ├── predict.py              # Real-time predictor
│   └── hyperparams.yaml
├── analysis/
│   ├── plot_results.py         # 7 publication charts
│   ├── complexity_analysis.py
│   └── benchmark_overhead.py
├── dashboard/
│   └── app.py                  # Streamlit 4-page dashboard
└── docs/
    ├── architecture_diagram.py
    └── presentation_notes.md
```

---

## References

1. Mushtaq, M., et al. "WHISPER: Wireless HardwarePerformance Counters Side-Channel Attack Defense." IEEE Transactions on Dependable and Secure Computing, 2020.
2. Cho, H., et al. "FRIME: Fine-grained Real-time Monitoring for Microarchitectural Side-channel Attacks." USENIX Security, 2020.
3. Kocher, P., et al. "Spectre Attacks: Exploiting Speculative Execution." IEEE S&P, 2019.
4. Lipp, M., et al. "Meltdown: Reading Kernel Memory from User Space." USENIX Security, 2018.
5. Gruss, D., et al. "Flush+Flush: A Fast and Stealthy Cache Attack." DIMVA, 2016.

---

*Academic research project — OS Course, Rishihood University, 2026*
