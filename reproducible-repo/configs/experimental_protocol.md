# Phase 1 · Locked Experimental Protocol

**Status:** Locked (December 20, 2026)  
**Target Venue:** IEEE / SCI-indexed journal (*IEEE Embedded Systems Letters*, *IEEE Computer Architecture Letters*, or *IEEE Access*)  
**Related Work Notes:** [dynamic_k_related_work.md](dynamic_k_related_work.md)  
**Pinned Model Manifest:** [models_locked.json](models_locked.json)

---

## 1. Core Research Questions

1. **Unified-Memory Characterization (Why Theory Breaks Down):** How does target verification latency $T_{\text{verify}}(k)$ scale with draft length $k$ on a consumer Apple Silicon unified-memory SoC (16 GiB M3 MacBook Air, 4-bit MLX), and how does this non-flat cost curve interact with task-dependent acceptance rate $\alpha$ to create slowdowns ($< 1\times$) at large fixed $k$?
2. **Hardware-Aware Self-Stopped Dynamic-$k$ (Proposed Method):** Can a training-free, zero-extra-memory, 100% lossless stopping rule—using the draft model's own per-step top-1 probability survival $C_t = \prod_{i=1}^t p_i$ and the measured M3 step-cost curve $T_{\text{M3}}(t)$ to maximize predicted round throughput $\mathbb{E}[\text{emitted}(t)] / T_{\text{M3}}(t)$—eliminate fixed-$k$ regressions on low-predictability text while retaining near-optimal speedups on predictable and reasoning workloads, outperforming confidence-only dynamic-$k$?
3. **Generality & Systems Stress-Test:** Does the verification-latency cliff and hardware-aware dynamic-$k$ advantage generalize across draft-model sizes (0.5B vs. 1.5B draft against 7B target) and under longer context lengths (KV-cache / unified-memory bandwidth pressure)?

---

## 2. Hardware & Software Environment

- **Device:** Apple M3 MacBook Air, 16 GiB Unified Memory (fanless passive cooling)
- **Runtime:** Python 3.14.4 (`.venv`), `mlx==0.33.0`, `mlx-lm==0.32.2`, `transformers==5.27.1`
- **Execution Mode:** Native Metal GPU execution (`mx.gpu` stream) with explicit `mx.synchronize` / `mx.eval` timing boundaries for step-level instrumentation

---

## 3. Locked Model Pairs

All checkpoints are 4-bit MLX quantized, locally cached in `pilot/model-cache/`, pinned by exact Hugging Face commit SHA, and SHA-256 verified:

| Role | Hugging Face Repo | Pinned Revision | Size Ratio | Peak MLX Memory (Verified) |
| :--- | :--- | :--- | :---: | :---: |
| **Target (Shared)** | `mlx-community/Qwen2.5-7B-Instruct-4bit` | `c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed` | 1:1 | 4.13 GiB (target-only) |
| **Primary Draft** | `mlx-community/Qwen2.5-0.5B-Instruct-4bit` | `a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3` | ~14:1 | 4.40 GiB median / 4.47 GiB max (with 7B) |
| **Secondary Draft** | `mlx-community/Qwen2.5-1.5B-Instruct-4bit` | `8b403126fc14f14cfc99bb4cfa72ecbc129ea677` | ~4.7:1 | 5.03 GiB (with 7B, verified in `secondary_pair_sanity.json`) |

- **Lossless Sanity Verification:** Both primary (`7B + 0.5B`) and secondary (`7B + 1.5B`) pairs verified at **100% exact greedy token-ID equivalence** against target-only decoding.

---

## 4. Locked Evaluation Matrix (Phases 3–5)

### A. Decoding & Dataset Controls
- **Core Decoding Mode:** Greedy decoding (`temp = 0`) across the entire core matrix so every speculative run is verified for 100% token-ID equivalence against its paired target-only baseline.
- **Prompt Dataset (Phase 3 deliverable):** 20–30 curated prompts per predictability regime (60–90 prompts total), designed and capped for a **~256-token decode window**, logging exact generated token counts:
  1. **High predictability:** Structured JSON / schema-constrained code or refactoring
  2. **Medium predictability:** Multi-step arithmetic / reasoning / factual Q&A
  3. **Low predictability:** Open-ended creative writing / narrative continuation

### B. Phase 4: Full Fixed-$k$ Sweeps
- **Primary Pair (`7B + 0.5B`):** `baseline` ($k=0$) + $k \in \{1, 2, 3, 4, 6, 8, 12\}$, ≥3 repeats per prompt, plus synchronized diagnostic runs to log step-level `T_draft(k)` and `T_verify(k)`.
- **Secondary Pair (`7B + 1.5B`):** Focused subset (`baseline`, $k \in \{2, 4, 8\}$, ≥3 repeats + step-level timing) to confirm generality of the non-flat verify cliff and task-regime trade-off.

### C. Phase 5: 3-Way Dynamic-$k$ Comparison & Single Stress-Test Ablation
- **3-Way Method Comparison (Full 60–90 Prompt Set):**
  1. **Fixed-$k$** (`k = 2, 4, 8`)
  2. **Confidence-only Dynamic-$k$** (acceptance/confidence threshold ignoring M3 verify-latency scaling)
  3. **Hardware-Aware Self-Stopped Dynamic-$k$ (Proposed)** (threshold-free $\arg\max_t \mathbb{E}[\text{emitted}(t)] / T_{\text{M3}}(t)$)
- **Locked Single Stress-Test Ablation:** **Context-Length Scaling** (short prompt vs. 2K–4K token context under greedy `temp = 0`).
  - *Rationale:* Directly stresses unified-memory KV-cache bandwidth and attention verification cost on the 16 GiB M3 Air while preserving 100% deterministic token-equivalence checks.

---

## 5. Measurement Controls & Thermal/Memory Hygiene

- **Power & Swap Pre-Condition (Phases 3 Calibration, 4, 5):** Run on **AC power** after closing heavy background apps so macOS swap (`vm.swapusage`) starts near **0 MB**.
- **Thermal Pacing:** Interleave/randomize condition order across prompts and enforce a **5-second cooldown** after every run (plus +15s automatic backoff if `pmset -g therm` reports any warning).
- **Mandatory Logged Fields:** Paired decode-only `tok/s`, TTFT, acceptance rate ($\alpha$), emitted tokens per round ($\tau$), step-level `T_draft(k)` and `T_verify(k)`, peak MLX memory (`mx.get_peak_memory()`), exact greedy token-ID match boolean, `vm.swapusage`, `memory_pressure`, `pmset -g therm`, power source, and UTC wall-clock timestamp.
- **Statistical Reporting:** Report **median + IQR (and/or 95% bootstrap CI)** across prompts and repeats rather than raw means alone.
