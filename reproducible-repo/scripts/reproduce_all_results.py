"""One-Command Reproduction of All Tables, Figures, and Metrics in the IEEE CAL Paper.

Reads strictly from ./data/ inside this repository (CPU-only, <5 seconds, zero GPU needed).
Generates:
  - figures/cal_fig1_cliff_invariance.{png,pdf}
  - figures/cal_fig2_3way_speedup.{png,pdf}
  - figures/cal_fig3_k_alignment.{png,pdf}
Prints all verified metrics matching Tables I, II, and III of the paper.
"""
import csv
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
FIGS = REPO / "figures"


def geomean(vals):
    return math.exp(sum(math.log(x) for x in vals) / len(vals))


def boot_ci_median(vals, n_boot=4000, seed=42):
    rng = random.Random(seed)
    n = len(vals)
    ms = sorted(statistics.median(rng.choices(vals, k=n)) for _ in range(n_boot))
    return ms[int(0.025 * n_boot)], ms[int(0.975 * n_boot)]


def boot_ci_geomean(vals, n_boot=4000, seed=42):
    rng = random.Random(seed)
    n = len(vals)
    ms = sorted(geomean(rng.choices(vals, k=n)) for _ in range(n_boot))
    return ms[int(0.025 * n_boot)], ms[int(0.975 * n_boot)]


def main():
    FIGS.mkdir(parents=True, exist_ok=True)

    with (DATA / "phase3_calibration_runs.csv").open() as f:
        cal = list(csv.DictReader(f))
    p4_raw = [json.loads(l) for l in (DATA / "phase4_runs.jsonl").read_text().splitlines() if l.strip()]
    p4_pri_nat = [r for r in p4_raw if r["pair"] == "primary" and r["mode"] == "native" and r["k"] in (0, 2, 4, 6, 8, 12) and r["repeat"] <= 2]
    p4_pri_diag = [r for r in p4_raw if r["pair"] == "primary" and r["mode"] == "diagnostic" and r["k"] in (2, 4, 6, 8, 12) and r["repeat"] == 1]
    p4_sec_nat = [r for r in p4_raw if r["pair"] == "secondary" and r["mode"] == "native" and r["k"] in (0, 2, 4, 8) and r["repeat"] <= 3]
    p4_sec_diag = [r for r in p4_raw if r["pair"] == "secondary" and r["mode"] == "diagnostic" and r["k"] in (2, 4, 8) and r["repeat"] == 1]
    cliff = json.loads((DATA / "phase5_cliff_pinpoint.json").read_text())["by_k"]
    p5_dyn = [json.loads(l) for l in (DATA / "phase5_dynamic_runs.jsonl").read_text().splitlines() if l.strip()]
    p5_ctx = [json.loads(l) for l in (DATA / "phase5_context_runs.jsonl").read_text().splitlines() if l.strip()]

    total_runs = len(cal) + len(p4_pri_nat) + len(p4_pri_diag) + len(p4_sec_nat) + len(p4_sec_diag) + len(cliff) + len(p5_dyn) + len(p5_ctx)
    therms = (
        sum(1 for r in cal if r["thermal_warning"].lower() == "true")
        + sum(1 for r in (p4_pri_nat + p4_pri_diag + p4_sec_nat + p4_sec_diag + p5_dyn + p5_ctx) if r["thermal_warning"])
        + sum(1 for v in cliff.values() if v["thermal_warning"])
    )
    print(f"=== DATASET SUMMARY: {total_runs:,} controlled runs | {therms}/{total_runs:,} thermal warnings ===\n")

    # --- TABLE I: Verify Cliff Across Regimes ---
    ctx_diag = [r for r in p5_ctx if r["part"] == "diag"]
    v4_cal = statistics.median(float(r["verify_ms_mean"]) for r in cal if r["mode"] == "diagnostic" and int(r["k"]) == 4)
    v8_cal = statistics.median(float(r["verify_ms_mean"]) for r in cal if r["mode"] == "diagnostic" and int(r["k"]) == 8)
    v6_p4 = statistics.median(r["verify_ms_mean"] for r in p4_pri_diag if r["k"] == 6)
    v8_p4 = statistics.median(r["verify_ms_mean"] for r in p4_pri_diag if r["k"] == 8)
    v4_sec = statistics.median(r["verify_ms_mean"] for r in p4_sec_diag if r["k"] == 4)
    v8_sec = statistics.median(r["verify_ms_mean"] for r in p4_sec_diag if r["k"] == 8)
    v7_s, v8_s = cliff["7"]["verify_ms_median"], cliff["8"]["verify_ms_median"]
    v7_2k = next(r["verify_ms_median"] for r in ctx_diag if r["context_bucket"] == "2k" and r["k_param"] == 7)
    v8_2k = next(r["verify_ms_median"] for r in ctx_diag if r["context_bucket"] == "2k" and r["k_param"] == 8)
    v7_4k = next(r["verify_ms_median"] for r in ctx_diag if r["context_bucket"] == "4k" and r["k_param"] == 7)
    v8_4k = next(r["verify_ms_median"] for r in ctx_diag if r["context_bucket"] == "4k" and r["k_param"] == 8)

    print("TABLE I: M3 Verify-Latency Cliff Across Regimes (ms)")
    for lbl, a, b in [
        ("Normal Mode (7B+0.5B, k=4->8)", v4_cal, v8_cal),
        ("LPM Primary (9 pr., k=6->8)", v6_p4, v8_p4),
        ("LPM Secondary (6 pr., k=4->8)", v4_sec, v8_sec),
        ("LPM Short (90t, k=7->8)", v7_s, v8_s),
        ("LPM 2K (2,049t, k=7->8)", v7_2k, v8_2k),
        ("LPM 4K (4,097t, k=7->8)", v7_4k, v8_4k),
    ]:
        print(f"  {lbl:<32}: {a:6.2f} -> {b:6.2f} ms (+{b-a:5.2f} ms, +{100*(b-a)/a:4.1f}%)")

    # --- TABLE II: 60-Prompt 3-Way Comparison ---
    p4_by = defaultdict(list)
    for r in p4_pri_nat:
        p4_by[(r["prompt_id"], r["k"])].append(r["decode_tps"])
    p5_by = defaultdict(list)
    for r in p5_dyn:
        p5_by[(r["prompt_id"], r["policy"])].append(r)

    cats = ("structured", "reasoning", "creative")
    prompts = sorted({r["prompt_id"] for r in p5_dyn})
    methods = [
        ("fixed_k4", "Fix k=4", 4, "#94a3b8"),
        ("fixed_k6", "Fix k=6", 6, "#64748b"),
        ("fixed_k8", "Fix k=8", 8, "#f87171"),
        ("fixed_k12", "Fix k=12", 12, "#dc2626"),
        ("conf_only", "Conf-Only", "conf_only", "#f59e0b"),
        ("hw_aware", "HW-Aware", "hw_aware", "#1b6ca8"),
    ]
    sp_map = {}
    print("\nTABLE II: 60-Prompt 3-Way Comparison (256-Token Decode)")
    for mkey, _, ref, _ in methods:
        sp_map[mkey] = {}
        cat_out = []
        for cat in cats:
            pids = [p for p in prompts if p.startswith(cat)]
            sps = []
            for p in pids:
                v = (statistics.median(p4_by[(p, ref)]) / statistics.median(p4_by[(p, 0)])) if isinstance(ref, int) else (
                    statistics.median(r["decode_tps"] for r in p5_by[(p, ref)]) / p5_by[(p, "baseline")][0]["decode_tps"]
                )
                sp_map[mkey][p] = v
                sps.append(v)
            lo, hi = boot_ci_median(sps)
            cat_out.append(f"{cat[:4]}={statistics.median(sps):.2f}x [{lo:.2f},{hi:.2f}]")
        all_v = list(sp_map[mkey].values())
        print(f"  {mkey:<10} | " + " | ".join(cat_out) + f" | GM(60)={geomean(all_v):.3f}x | min={min(all_v):.2f}x")

    print("\nPaired Win Rates & GeoMean Gains (hw_aware vs. baselines):")
    for other in ("fixed_k4", "fixed_k6", "fixed_k8", "fixed_k12", "conf_only"):
        ratios = [sp_map["hw_aware"][p] / sp_map[other][p] for p in prompts]
        wins = sum(1 for r in ratios if r > 1.0)
        lo, hi = boot_ci_geomean(ratios)
        print(f"  vs {other:<9}: {wins:2d}/60 | {100*(geomean(ratios)-1):+6.2f}% [{100*(lo-1):+.2f}%, {100*(hi-1):+.2f}%]")

    # --- TABLE III: Context-Length Scaling ---
    ctx_main = [r for r in p5_ctx if r["part"] == "main"]
    ctx_by = defaultdict(dict)
    for r in ctx_main:
        ctx_by[(r["context_bucket"], r["prompt_id"])][r["method"]] = r

    print("\nTABLE III: Zero-Recalibration Context-Length Scaling (6 Prompts, 128 Tokens)")
    for cb in ("short", "2k", "4k"):
        pids = sorted({p for (c, p) in ctx_by if c == cb})
        peak = max(r["peak_mlx_gib"] for r in ctx_main if r["context_bucket"] == cb)
        ttft = statistics.median(r["ttft_s"] for r in ctx_main if r["context_bucket"] == cb and r["method"] == "hw_aware")
        gms = {m: geomean([ctx_by[(cb, p)][m]["decode_tps"] / ctx_by[(cb, p)]["baseline"]["decode_tps"] for p in pids]) for m in ("fixed_k4", "fixed_k8", "hw_aware")}
        hw_min = min(ctx_by[(cb, p)]["hw_aware"]["decode_tps"] / ctx_by[(cb, p)]["baseline"]["decode_tps"] for p in pids)
        k8_min = min(ctx_by[(cb, p)]["fixed_k8"]["decode_tps"] / ctx_by[(cb, p)]["baseline"]["decode_tps"] for p in pids)
        print(f"  {cb:<5} | peak={peak:.3f} GiB | TTFT={ttft:5.2f}s | k4={gms['fixed_k4']:.2f}x | k8={gms['fixed_k8']:.2f}x (min {k8_min:.2f}x) | hw={gms['hw_aware']:.2f}x (min {hw_min:.2f}x)")

    # --- Regenerate all 3 IEEE CAL figures (PNG + PDF) ---
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8.0, "axes.titlesize": 8.5, "axes.labelsize": 8.0,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 6.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    })

    # Fig. 1
    fig, ax = plt.subplots(figsize=(3.5, 2.25))
    ks_all = list(range(1, 13))
    v_short_all = [cliff[str(k)]["verify_ms_median"] for k in ks_all]
    dks = [2, 4, 7, 8, 12]
    v_2k_list = [next(r["verify_ms_median"] for r in ctx_diag if r["context_bucket"] == "2k" and r["k_param"] == k) for k in dks]
    v_4k_list = [next(r["verify_ms_median"] for r in ctx_diag if r["context_bucket"] == "4k" and r["k_param"] == k) for k in dks]
    ax.axvspan(7.5, 10.5, color="#fee2e2", alpha=0.6, zorder=0, label="Dead zone (k=8..10)")
    ax.axvline(7.5, color="#991b1b", linestyle="--", linewidth=0.9, zorder=1)
    ax.plot(ks_all, v_short_all, "o-", color="#1b6ca8", lw=1.6, ms=3.8, label="Short (90t, 4.42G)")
    ax.plot(dks, v_2k_list, "s--", color="#d97706", lw=1.4, ms=3.8, label="2K (2,049t, 4.79G)")
    ax.plot(dks, v_4k_list, "^-.", color="#c0392b", lw=1.4, ms=4.0, label="4K (4,097t, 4.95G)")
    ax.annotate("+85.6 to +87.8 ms\n8-row tile cliff\n(M=8 → 9)",
                xy=(8.0, 266.9), xytext=(2.1, 272),
                arrowprops=dict(arrowstyle="->", color="#991b1b", lw=0.9),
                fontsize=6.8, fontweight="bold", color="#991b1b")
    ax.set_xlabel("Draft Length k (Verify Batch M = k + 1)")
    ax.set_ylabel("Median T_verify (ms)")
    ax.set_xticks(ks_all)
    ax.set_ylim(155, 332)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, framealpha=0.93, handlelength=1.8)
    fig.tight_layout(pad=0.3)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"cal_fig1_cliff_invariance.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig. 2
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    x = np.arange(4)
    w = 0.13
    offs = (np.arange(len(methods)) - (len(methods) - 1) / 2.0) * w
    for i, (mk, lab, _, col) in enumerate(methods):
        vals, lo_e, hi_e = [], [], []
        for cat in cats:
            sps = [sp_map[mk][p] for p in prompts if p.startswith(cat)]
            m = statistics.median(sps)
            lo, hi = boot_ci_median(sps)
            vals.append(m)
            lo_e.append(m - lo)
            hi_e.append(hi - m)
        vals.append(geomean(list(sp_map[mk].values())))
        ax.bar(x + offs[i], vals, width=w * 0.92, color=col, label=lab, zorder=3,
               edgecolor="#111827" if mk == "hw_aware" else "none", linewidth=0.6 if mk == "hw_aware" else 0)
        ax.errorbar(x[:-1] + offs[i], vals[:-1], yerr=[lo_e, hi_e],
                    fmt="none", ecolor="#1f2937", elinewidth=0.7, capsize=1.5, zorder=4)
        if mk == "hw_aware":
            for bx, bv in zip(x + offs[i], vals):
                ax.text(bx, bv + 0.10, f"{bv:.2f}×", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#1b6ca8")
    ax.axhline(1.0, color="#374151", linestyle="--", lw=0.7, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(["Structured\n(n=20)", "Reasoning\n(n=20)", "Creative\n(n=20)", "GeoMean\n(All 60)"])
    ax.set_ylabel("Paired Speedup vs. k=0")
    ax.set_ylim(0, 5.25)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(ncol=3, loc="upper right", frameon=True, framealpha=0.93, columnspacing=0.6, handlelength=1.1)
    fig.tight_layout(pad=0.3)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"cal_fig2_3way_speedup.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig. 3
    fig, ax = plt.subplots(figsize=(3.5, 2.05))
    h_hw, h_cf = Counter(), Counter()
    for r in p5_dyn:
        if r["category"] == "reasoning" and r["policy"] in ("hw_aware", "conf_only"):
            tc = h_hw if r["policy"] == "hw_aware" else h_cf
            for k_s, cnt in json.loads(r["k_histogram"]).items():
                tc[int(k_s)] += cnt
    ks = np.arange(1, 13)
    p_hw = [100.0 * h_hw[k] / sum(h_hw.values()) for k in ks]
    p_cf = [100.0 * h_cf[k] / sum(h_cf.values()) for k in ks]
    ax.axvspan(7.5, 10.5, color="#fee2e2", alpha=0.65, zorder=0, label="Dead zone (10.3% → 1.6%)")
    ax.axvline(7.5, color="#991b1b", linestyle="--", lw=0.9, zorder=1)
    ax.bar(ks - 0.19, p_cf, width=0.38, color="#f59e0b", alpha=0.88, label="Conf-Only (mean_k=6.53)", zorder=3)
    ax.bar(ks + 0.19, p_hw, width=0.38, color="#1b6ca8", alpha=0.94, label="HW-Aware (mean_k=6.49)", zorder=3)
    ax.annotate("Tile edge k=7\n(30.9%)", xy=(7.38, p_hw[6]), xytext=(8.2, 26.8),
                arrowprops=dict(arrowstyle="->", color="#1b6ca8", lw=0.9),
                fontsize=6.8, fontweight="bold", color="#1b6ca8")
    ax.set_xlabel("Chosen Draft Length k (Arithmetic Reasoning, n=20)")
    ax.set_ylabel("Share of Rounds (%)")
    ax.set_xticks(ks)
    ax.set_ylim(0, 39)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=6.4)
    fig.tight_layout(pad=0.3)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"cal_fig3_k_alignment.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\nRegenerated all 3 publication figures (PNG + PDF) in {FIGS}/")


if __name__ == "__main__":
    main()
