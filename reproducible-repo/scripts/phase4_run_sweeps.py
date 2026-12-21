"""Phase 4 Full Benchmark Sweeps (100% offline, resumable ~2-hour sessions).

Schedule order (1,743 total runs):
  1. Secondary pair (Qwen2.5-7B + 1.5B, ~5.03 GiB): 198 runs
     - 15 prompts (5/cat) x interleaved k in {0, 2, 4, 8} x 3 native repeats (180)
     - 6 prompts (2/cat) x k in {2, 4, 8} x 1 step-timed diagnostic run (18)
     -> Finishes 100% inside Session 1, then frees the 1.5B draft model.
  2. Primary pair (Qwen2.5-7B + 0.5B, ~4.45 GiB): 1,545 runs
     - 60 prompts (20/cat) x interleaved k in {0, 1, 2, 3, 4, 6, 8, 12} x 3 native repeats (1,440)
     - 15 prompts (5/cat) x k in {1, 2, 3, 4, 6, 8, 12} x 1 step-timed diagnostic run (105)

Hardware & network hygiene:
  - 100% offline (HF_HUB_OFFLINE=1, local pinned checkpoints only)
  - MLX memory cap: 6.5 GiB (512 MiB cache limit, cleared between runs)
  - ~50% average GPU load: dynamic sleep = max(5.0s, 1.0 * run_elapsed_s) + 15s breather / 15 runs
  - Automatic 30s thermal backoff; clean exit on 2 consecutive thermal warnings or --max-minutes
"""
import argparse
import csv
import gc
import inspect
import json
import os
import random
import statistics
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step, speculative_generate_step

WORKSPACE = Path(__file__).resolve().parent.parent
PHASE4_DIR = Path(__file__).resolve().parent
MANIFEST = WORKSPACE / "phase-1-scope-and-literature" / "models_locked.json"
PROMPTS_FILE = WORKSPACE / "phase-3-dataset-and-calibration" / "prompts_v1_locked.json"
OUT_DIR = PHASE4_DIR / "results"
STREAM = mx.new_stream(mx.gpu)

PRIMARY_KS = (0, 2, 4, 6, 8, 12)
SECONDARY_KS = (0, 2, 4, 8)

CSV_FIELDS = [
    "run_key", "timestamp_utc", "pair", "draft_repo", "prompt_id", "category",
    "mode", "k", "repeat", "prompt_tokens", "gen_tokens", "ttft_s", "decode_tps",
    "elapsed_s", "draft_token_share", "emitted_per_round", "draft_ms_mean",
    "verify_ms_mean", "peak_mlx_gib", "exact_greedy_match", "first_diff_idx",
    "thermal_warning", "power_source", "swap_usage",
]


def run_cmd(*argv):
    r = subprocess.run(argv, capture_output=True, text=True, check=False)
    out = r.stdout.strip() or r.stderr.strip()
    return out if r.returncode == 0 else f"unavailable ({r.returncode})"


def telemetry():
    therm = run_cmd("/usr/bin/pmset", "-g", "therm")
    warn = ("No thermal warning" not in therm) or ("CPU_Speed_Limit" in therm and "100" not in therm)
    return {
        "swap": run_cmd("/usr/sbin/sysctl", "-n", "vm.swapusage"),
        "pressure_level": run_cmd("/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"),
        "thermal": therm,
        "thermal_warning": warn,
        "power_source": run_cmd("/usr/bin/pmset", "-g", "batt").partition("\n")[0],
    }


def instrumented_generator(samples):
    if version("mlx-lm") != "0.32.2":
        raise RuntimeError(f"Expected mlx-lm==0.32.2, got {version('mlx-lm')}")
    source = inspect.getsource(speculative_generate_step)
    replacements = {
        "draft_tokens = _draft_generate(draft_y, num_draft)": (
            "draft_start = perf_counter()\n"
            "                draft_tokens = _draft_generate(draft_y, num_draft)\n"
            "                mx.eval(draft_tokens)\n"
            "                draft_seconds = perf_counter() - draft_start\n"
            "                verify_start = perf_counter()"
        ),
        "mx.eval(tokens, draft_tokens)": (
            "mx.eval(tokens, draft_tokens)\n"
            "                samples.append((num_draft, draft_seconds, "
            "perf_counter() - verify_start))"
        ),
    }
    for before, after in replacements.items():
        if source.count(before) != 1:
            raise RuntimeError(f"Instrumentation anchor changed: {before}")
        source = source.replace(before, after)
    ns = dict(speculative_generate_step.__globals__, samples=samples, perf_counter=time.perf_counter)
    exec(compile(source, "<instrumented mlx_lm.generate>", "exec"), ns)
    return ns["speculative_generate_step"]


def execute_decode(target, draft, prompt_ids, eos, max_tokens, k, diagnostic=False):
    samples = [] if (diagnostic and k > 0) else None
    gen = (instrumented_generator(samples) if samples is not None else speculative_generate_step) if k > 0 else generate_step
    kwargs = {"stream": STREAM, "max_tokens": max_tokens, "prefill_step_size": 512}
    if k > 0:
        kwargs.update(draft_model=draft, num_draft_tokens=k)

    mx.synchronize(STREAM)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    t_first = None
    tokens, from_draft = [], []
    it = gen(prompt_ids, target, **kwargs)
    try:
        for step in it:
            if t_first is None:
                t_first = time.perf_counter()
            tokens.append(int(step[0]))
            if k > 0:
                from_draft.append(bool(step[2]))
            if step[0] in eos:
                break
    finally:
        it.close()
    mx.synchronize(STREAM)
    elapsed = time.perf_counter() - t0
    ttft = t_first - t0
    decode_s = max(elapsed - ttft, 1e-9)
    decode_tps = (len(tokens) - 1) / decode_s if len(tokens) > 1 else 0.0
    peak_gib = mx.get_peak_memory() / (1024**3)

    rounds = len(samples) if samples else None
    if k > 0 and rounds is None:
        rounds = sum(1 for flag in from_draft if not flag) or 1
    emitted_per_round = (len(tokens) / rounds) if (rounds and rounds > 0) else None
    draft_share = (sum(from_draft) / len(from_draft)) if from_draft else None
    draft_ms = (statistics.mean(s[1] * 1000.0 for s in samples)) if samples else None
    verify_ms = (statistics.mean(s[2] * 1000.0 for s in samples)) if samples else None

    return {
        "tokens": tokens,
        "gen_tokens": len(tokens),
        "ttft_s": round(ttft, 4),
        "decode_tps": round(decode_tps, 2),
        "elapsed_s": round(elapsed, 3),
        "draft_token_share": round(draft_share, 4) if draft_share is not None else None,
        "emitted_per_round": round(emitted_per_round, 3) if emitted_per_round is not None else None,
        "draft_ms_mean": round(draft_ms, 2) if draft_ms is not None else None,
        "verify_ms_mean": round(verify_ms, 2) if verify_ms is not None else None,
        "peak_mlx_gib": round(peak_gib, 3),
    }


def select_prompts(all_prompts, per_cat):
    out = []
    for cat in ("structured", "reasoning", "creative"):
        cat_items = [p for p in all_prompts if p["category"] == cat]
        out.extend(cat_items[:per_cat])
    return out


def build_schedule(all_prompts, seed, primary_per_cat=20):
    rng = random.Random(seed)
    schedule = []

    # Track 1: Secondary pair (7B + 1.5B) — heaviest memory/compute, finishes 100% in Session 1
    sec_native = select_prompts(all_prompts, per_cat=5)
    sec_diag = select_prompts(all_prompts, per_cat=2)
    for item in sec_native:
        other_ks = [k for k in SECONDARY_KS if k > 0]
        for rep in (1, 2, 3):
            if rep == 1:
                rng.shuffle(other_ks)
                order = [0] + list(other_ks)
            else:
                order = rng.sample(list(SECONDARY_KS), len(SECONDARY_KS))
            for k in order:
                schedule.append(("secondary", item, "native", k, rep))
    for item in sec_diag:
        for k in (2, 4, 8):
            schedule.append(("secondary", item, "diagnostic", k, 1))

    # Track 2: Primary pair (7B + 0.5B) — compact 60-prompt IEEE matrix (2 repeats, 6 k-values)
    pri_native = select_prompts(all_prompts, per_cat=primary_per_cat)
    pri_diag = select_prompts(all_prompts, per_cat=3)
    for item in pri_native:
        other_ks = [k for k in PRIMARY_KS if k > 0]
        for rep in (1, 2):
            if rep == 1:
                rng.shuffle(other_ks)
                order = [0] + list(other_ks)
            else:
                order = rng.sample(list(PRIMARY_KS), len(PRIMARY_KS))
            for k in order:
                schedule.append(("primary", item, "native", k, rep))
    for item in pri_diag:
        for k in (2, 4, 6, 8, 12):
            schedule.append(("primary", item, "diagnostic", k, 1))

    return schedule


def write_csv(jsonl_path: Path, csv_path: Path):
    if not jsonl_path.exists():
        return
    rows = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def print_progress(schedule, done_keys):
    sched_keys = [f"{p}|{it['id']}|{m}|k{k}|r{r}" for p, it, m, k, r in schedule]
    sched_set = set(sched_keys)
    done_in_sched = done_keys & sched_set
    total = len(sched_keys)
    done = len(done_in_sched)
    by_pair_total = Counter(s[0] for s in schedule)
    by_pair_done = Counter(k.split("|")[0] for k in done_in_sched)
    print(f"\n=== Phase 4 Progress: {done}/{total} ({100.0 * done / total:.1f}%) ===", flush=True)
    for pair in ("secondary", "primary"):
        d = by_pair_done.get(pair, 0)
        t = by_pair_total.get(pair, 0)
        print(f"  {pair:9s}: {d:4d} / {t:4d} ({100.0 * d / max(t, 1):.1f}%)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-minutes", type=float, default=115.0, help="Session wall-clock limit in minutes")
    parser.add_argument("--max-runs", type=int, default=0, help="Optional cap on number of runs in this block (0 = unlimited)")
    parser.add_argument("--only-pair", choices=("all", "secondary", "primary"), default="all", help="Run only one track or both")
    parser.add_argument("--primary-per-cat", type=int, default=20, help="Prompts per category for primary pair")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--mem-limit-gib", type=float, default=6.5)
    parser.add_argument("--cache-limit-mib", type=int, default=512)
    parser.add_argument("--min-cooldown", type=float, default=5.0)
    parser.add_argument("--duty-sleep-mult", type=float, default=1.0, help="Sleep >= mult * elapsed_s (~50%% avg GPU)")
    parser.add_argument("--batch-breather", type=float, default=15.0)
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    dataset = json.loads(PROMPTS_FILE.read_text())
    schedule = build_schedule(dataset["prompts"], seed=args.seed, primary_per_cat=args.primary_per_cat)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = OUT_DIR / "phase4_runs.jsonl"
    csv_path = OUT_DIR / "phase4_runs.csv"
    base_tok_path = OUT_DIR / "baseline_tokens.json"

    done_keys = set()
    if jsonl_path.exists():
        for line in jsonl_path.read_text().splitlines():
            if line.strip():
                done_keys.add(json.loads(line)["run_key"])

    if args.dry_run:
        print_progress(schedule, done_keys)
        return

    baseline_tokens = json.loads(base_tok_path.read_text()) if base_tok_path.exists() else {}

    mx.set_memory_limit(int(args.mem_limit_gib * (1024**3)))
    mx.set_cache_limit(args.cache_limit_mib * (1024**2))

    session_start = time.perf_counter()
    deadline = session_start + args.max_minutes * 60.0

    pre = telemetry()
    print("=== Phase 4 Session Pre-Flight ===", flush=True)
    print(f"Power : {pre['power_source']}", flush=True)
    print(f"Swap  : {pre['swap']}", flush=True)
    print(f"Therm : {'WARNING' if pre['thermal_warning'] else 'Clean (no warnings)'}", flush=True)
    print(f"Budget: {args.max_minutes:.0f} min | MLX cap: {args.mem_limit_gib:.1f} GiB | ~50% avg GPU pacing", flush=True)
    print_progress(schedule, done_keys)

    # Filter remaining items while preserving exact order
    remaining = []
    for pair, item, mode, k, rep in schedule:
        if args.only_pair != "all" and pair != args.only_pair:
            continue
        rk = f"{pair}|{item['id']}|{mode}|k{k}|r{rep}"
        if rk not in done_keys:
            remaining.append((rk, pair, item, mode, k, rep))

    if not remaining:
        print("All Phase 4 runs are already complete!", flush=True)
        write_csv(jsonl_path, csv_path)
        return

    locked = json.loads(MANIFEST.read_text())
    target, tokenizer = load(str(WORKSPACE / locked["target"]["path"]))
    eos = set(tokenizer.eos_token_ids)

    encoded_cache = {}
    def get_prompt_ids(item):
        pid = item["id"]
        if pid not in encoded_cache:
            msg = [{"role": "user", "content": item["prompt"]}]
            fmt = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            encoded_cache[pid] = mx.array(tokenizer.encode(fmt))
        return encoded_cache[pid]

    current_pair = None
    draft = None
    draft_repo = None
    session_runs = 0
    consecutive_warns = 0

    with jsonl_path.open("a") as fout:
        for rk, pair, item, mode, k, rep in remaining:
            if args.max_runs > 0 and session_runs >= args.max_runs:
                print(f"\nReached {args.max_runs}-run block limit. Stopping cleanly.", flush=True)
                break
            if time.perf_counter() >= deadline:
                print(f"\nReached {args.max_minutes:.0f}-minute session limit. Stopping cleanly.", flush=True)
                break

            if pair != current_pair:
                if draft is not None:
                    del draft
                    gc.collect()
                    mx.clear_cache()
                    print("\nCooling 15s before switching draft model...", flush=True)
                    time.sleep(15.0)
                draft_key = "draft_secondary" if pair == "secondary" else "draft_primary"
                draft_info = locked[draft_key]
                draft_repo = draft_info["repo"]
                print(f"\n--- Loading {pair} draft: {draft_repo} ---", flush=True)
                draft, _ = load(str(WORKSPACE / draft_info["path"]))
                current_pair = pair
                # Light warmup
                w_ids = get_prompt_ids(item)
                _ = execute_decode(target, draft, w_ids, eos, max_tokens=16, k=0)
                _ = execute_decode(target, draft, w_ids, eos, max_tokens=16, k=4)
                mx.clear_cache()
                time.sleep(4.0)

            prompt_ids = get_prompt_ids(item)
            res = execute_decode(
                target, draft, prompt_ids, eos, args.max_tokens, k,
                diagnostic=(mode == "diagnostic"),
            )
            tel = telemetry()

            ref_key = f"{pair}|{item['id']}"
            if k == 0 and ref_key not in baseline_tokens:
                baseline_tokens[ref_key] = res["tokens"]
                base_tok_path.write_text(json.dumps(baseline_tokens))

            ref = baseline_tokens.get(ref_key)
            if ref is not None:
                first_diff = next((i for i, (a, b) in enumerate(zip(ref, res["tokens"])) if a != b), None)
                if first_diff is None and len(ref) != len(res["tokens"]):
                    first_diff = min(len(ref), len(res["tokens"]))
                exact_match = (first_diff is None)
            else:
                first_diff = None
                exact_match = None

            record = {
                "run_key": rk,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "pair": pair,
                "draft_repo": draft_repo,
                "prompt_id": item["id"],
                "category": item["category"],
                "mode": mode,
                "k": k,
                "repeat": rep,
                "prompt_tokens": int(prompt_ids.size),
                "gen_tokens": res["gen_tokens"],
                "ttft_s": res["ttft_s"],
                "decode_tps": res["decode_tps"],
                "elapsed_s": res["elapsed_s"],
                "draft_token_share": res["draft_token_share"],
                "emitted_per_round": res["emitted_per_round"],
                "draft_ms_mean": res["draft_ms_mean"],
                "verify_ms_mean": res["verify_ms_mean"],
                "peak_mlx_gib": res["peak_mlx_gib"],
                "exact_greedy_match": exact_match,
                "first_diff_idx": first_diff,
                "thermal_warning": tel["thermal_warning"],
                "power_source": tel["power_source"],
                "swap_usage": tel["swap"],
            }
            fout.write(json.dumps(record) + "\n")
            fout.flush()
            done_keys.add(rk)
            session_runs += 1

            mins = (time.perf_counter() - session_start) / 60.0
            diag_str = f" | d={res['draft_ms_mean']}ms v={res['verify_ms_mean']}ms" if mode == "diagnostic" else ""
            diff_str = f"(diff@{first_diff})" if not exact_match and first_diff is not None else ""
            print(
                f"[{len(done_keys):4d}/{len(schedule)} | {mins:5.1f}m] {pair:9s} {item['id']:13s} "
                f"{mode:10s} k={k:2d} r={rep} | {res['decode_tps']:5.1f} tok/s "
                f"| match={exact_match}{diff_str} | mem={res['peak_mlx_gib']:.2f}G{diag_str}",
                flush=True,
            )

            mx.clear_cache()
            if tel["thermal_warning"]:
                consecutive_warns += 1
                print(f"  [!] Thermal warning (#{consecutive_warns}); cooling 30s...", flush=True)
                time.sleep(30.0)
                if consecutive_warns >= 2:
                    print("  [!] Stopping early for thermal protection. Re-run to resume.", flush=True)
                    break
            else:
                consecutive_warns = 0
                if time.perf_counter() < deadline:
                    duty_pause = max(args.min_cooldown, res["elapsed_s"] * args.duty_sleep_mult)
                    pause = max(duty_pause, args.batch_breather) if (session_runs % args.batch_size == 0) else duty_pause
                    time.sleep(pause)

    write_csv(jsonl_path, csv_path)
    print_progress(schedule, done_keys)
    print(f"Session completed {session_runs} runs in {(time.perf_counter() - session_start)/60.0:.1f} min.", flush=True)
    print(f"CSV updated: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
