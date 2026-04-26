#!/bin/bash
# CacheGuard — One-command setup and training pipeline
# Works on any machine (no root/perf required — uses simulated mode by default)

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

step() { echo -e "\n${BLUE}[step]${NC} $1"; }
ok()   { echo -e "${GREEN}[ok]${NC} $1"; }
warn() { echo -e "${YELLOW}[warn]${NC} $1"; }

echo -e "${GREEN}"
echo "╔══════════════════════════════════════════════════╗"
echo "║         CacheGuard Setup & Training             ║"
echo "║   AI Side-Channel Attack Detection System        ║"
echo "╚══════════════════════════════════════════════════╝"
echo -e "${NC}"

# ── Virtual environment ─────────────────────────────────────────────────────
step "Setting up Python virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    ok "venv created"
else
    ok "venv already exists"
fi

source venv/bin/activate
ok "venv activated"

# ── Dependencies ─────────────────────────────────────────────────────────────
step "Installing Python dependencies..."
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet
ok "Dependencies installed"

# ── Check perf availability ──────────────────────────────────────────────────
step "Checking hardware perf access..."
if command -v perf &> /dev/null; then
    ok "perf found — real HPC mode available"
    echo "    (simulated mode still used for dataset generation)"
else
    warn "perf not found — using simulated mode (works on all machines)"
fi

# ── Dataset generation ────────────────────────────────────────────────────────
step "Generating synthetic dataset..."
python dataset/generate_synthetic_dataset.py
ok "Synthetic dataset generated"

step "Preprocessing (windowing, normalization, delta features)..."
python dataset/preprocess.py
ok "Preprocessing complete"

step "Generating camouflaged attack traces..."
python dataset/camouflage.py
ok "Camouflage dataset generated"

# ── Model training ─────────────────────────────────────────────────────────────
step "Training CNN-LSTM model (Stage 1 + Stage 2)..."
echo "    This may take 5-15 minutes depending on your hardware."
python model/train.py
ok "Training complete"

# ── Evaluation ─────────────────────────────────────────────────────────────────
step "Evaluating model on test set..."
python model/evaluate.py
ok "Evaluation complete"

# ── Charts ─────────────────────────────────────────────────────────────────────
step "Generating publication-quality charts..."
python analysis/plot_results.py
ok "Charts saved to analysis/figures/"

# ── Architecture diagram ────────────────────────────────────────────────────────
step "Generating architecture diagram..."
python docs/architecture_diagram.py
ok "Architecture diagram saved"

# ── Done ──────────────────────────────────────────────────────────────────────
echo ""
echo -e "${GREEN}"
echo "╔══════════════════════════════════════════════════╗"
echo "║              Setup Complete! ✓                   ║"
echo "╚══════════════════════════════════════════════════╝"
echo -e "${NC}"
echo "Next steps:"
echo "  1. Launch dashboard:    streamlit run dashboard/app.py"
echo "  2. Run predictor demo:  python -m model.predict --attack-demo flush_reload"
echo "  3. View charts:         ls analysis/figures/"
echo "  4. Benchmark overhead:  python analysis/benchmark_overhead.py"
echo "  5. Complexity analysis: python analysis/complexity_analysis.py"
echo ""
echo "For real perf monitoring (Linux + root):"
echo "  python -m model.predict --mode real --pid <PID>"
