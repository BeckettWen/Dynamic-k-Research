# Tile-Aware Horizon-Stopped Dynamic-*k* Speculative Decoding on Consumer Unified Memory

Reproducible artifact repository accompanying our *IEEE Computer Architecture Letters (`IEEE CAL`)* manuscript:  
**"Tile-Aware Horizon-Stopped Dynamic-*k* Speculative Decoding on Consumer Unified Memory"**

This repository contains **all 1,423 raw experimental run logs**, the locked 75-prompt dataset, exact pinned model commit SHAs, benchmark runners, and a 1-command script that reproduces every table, confidence interval, and publication figure in the paper directly from the untouched raw logs.

---

## Key Empirical Findings (Apple M3 MacBook Air, 16 GiB Unified Memory, 4-bit MLX)

1. **Exact 8-Row Metal GEMM Tile Cliff (`k = 7 → k = 8`, `M = 8 → 9`):** Target verification latency stays flat at `171.2–181.3 ms` for `k ∈ {2,…,7}` (Low Power Mode), then leaps **+85.64 ms (+47.2%)** at `k = 8`, creating a post-cliff dead zone (`k ∈ {8, 9, 10}`). The cliff persists across Normal Mode (`+64.7%`), a larger `1.5B` draft (`+32.4%`), and `2K`/`4K` contexts (`+86.96 ms` / `+87.75 ms`).
2. **Threshold-Free Horizon-Aware Dynamic-*k* (`hw_aware`):** Across 60 prompts (256-token decode), `hw_aware` achieves **`2.556×`** geometric-mean speedup with zero regressions (`min = 1.19×`), beating `fixed_k8` on **60/60 prompts (`+25.92%`)**, best fixed `k = 6` on **57/60 prompts (`+11.78%`)**, and tuned `conf_only` ($\theta = 0.40$) across all three regimes (cutting post-cliff dead-zone rounds on Reasoning by **6.4×**: `10.3% → 1.6%`, parking **30.9%** on `k = 7`).
3. **Zero-Recalibration Context Scaling (`Short` → `2K` → `4K`):** Retaining `2.47×` at `2K` (`4.788 GiB`) and `2.36×` at `4K` (`4.945 GiB`) without recalibration (`0 / 1,423` thermal warnings across the entire study).

---

## Repository Layout

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── configs/
│   ├── models_locked.json          # Exact HF repos & pinned commit SHAs (Qwen2.5 7B / 0.5B / 1.5B 4-bit)
│   ├── prompts_v1_locked.json      # 75 curated prompts (25/category; first 20/cat evaluated)
│   └── experimental_protocol.md    # Formal locked protocol
├── data/                           # 100% raw, untouched experimental logs (1,423 controlled runs)
│   ├── phase3_screen_results.jsonl # 75-prompt cap screening
│   ├── phase3_calibration_runs.csv # 66-run Normal Mode 256-token calibration
│   ├── phase4_runs.{jsonl,csv}     # 963 scheduled fixed-k runs (7B+1.5B & 7B+0.5B)
│   ├── phase5_cliff_pinpoint.json  # 12-run exact integer sweep (k=1..12)
│   ├── phase5_dynamic_runs.{jsonl,csv} # 300-run 60-prompt 3-way dynamic-k comparison
│   └── phase5_context_runs.{jsonl,csv} # 82-run Short/2K/4K context-scaling ablation
├── scripts/
│   ├── reproduce_all_results.py    # 1-command reproduction of all tables & figures (CPU-only)
│   ├── phase3_screen_prompts.py
│   ├── phase3_calibration_pilot.py
│   ├── phase4_run_sweeps.py
│   ├── phase5_pinpoint_cliff.py
│   ├── phase5_run_dynamic_k.py
│   └── phase5_run_context_ablation.py
└── figures/
    ├── cal_fig1_cliff_invariance.{png,pdf}
    ├── cal_fig2_3way_speedup.{png,pdf}
    └── cal_fig3_k_alignment.{png,pdf}
```

---

## Quickstart 1: Reproduce All Paper Tables & Figures (< 5 Seconds, Any OS / CPU-Only)

No Apple Silicon GPU or model downloads are required to verify every table, confidence interval, win rate, and figure directly from `data/`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install matplotlib numpy pillow
python scripts/reproduce_all_results.py
```

This prints Tables I, II, and III (plus paired bootstrap 95% CIs) and regenerates all three 300-DPI PNG + vector PDF figures in `figures/`.

---

## Quickstart 2: Re-Run Live Benchmarks on Apple Silicon (MLX)

### 1. Environment
Tested on a **16 GiB Apple M3 MacBook Air** (macOS Low Power Mode for thermal equilibrium, 100% offline):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download Locked 4-Bit MLX Checkpoints
Exact pinned Hugging Face commit SHAs are listed in `configs/models_locked.json`:

| Role | Hugging Face Repo | Pinned Commit SHA | On-Disk Size |
| :--- | :--- | :--- | :---: |
| Target | `mlx-community/Qwen2.5-7B-Instruct-4bit` | `c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed` | `3.990 GiB` |
| Primary Draft | `mlx-community/Qwen2.5-0.5B-Instruct-4bit` | `a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3` | `0.259 GiB` |
| Secondary Draft | `mlx-community/Qwen2.5-1.5B-Instruct-4bit` | `8b403126fc14f14cfc99bb4cfa72ecbc129ea677` | `0.809 GiB` |

*(Model weights are not committed to Git due to size; download them locally using `huggingface_hub.snapshot_download(repo_id, revision=sha)` before running offline sweeps with `HF_HUB_OFFLINE=1`.)*

---

## Citation

```bibtex
@article{author2026tileaware,
  title   = {Tile-Aware Horizon-Stopped Dynamic-k Speculative Decoding on Consumer Unified Memory},
  author  = {[YOUR FULL NAME]},
  journal = {IEEE Computer Architecture Letters},
  year    = {2026},
  note    = {Submitted}
}
```

## License

MIT License — see [LICENSE](LICENSE).
