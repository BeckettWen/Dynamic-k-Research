"""Phase 3 AC-power, ~0-swap 256-token calibration pilot (100% offline, hardware-gentle).

Evaluates:
1. Primary pair (Qwen2.5-7B + 0.5B): 2 prompts/category x interleaved {k=0, 2, 4, 8}
   x 2 native repeats + 1 synchronized step-timing diagnostic run per k in {2, 4, 8}.
2. Secondary pair (Qwen2.5-7B + 1.5B): 1 prompt/category x interleaved {k=0, 2, 4, 8}
   x 1 native run + 1 synchronized step-timing diagnostic run per k in {2, 4, 8}.

Logs exact greedy token-ID equivalence, decode tok/s, TTFT, acceptance rate (alpha),
emitted tokens/round (tau), step-level T_draft(k) & T_verify(k), peak MLX memory,
macOS swap, memory pressure, thermal state, power source, and UTC timestamp.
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
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step, speculative_generate_step

WORKSPACE = Path(__file__).resolve().parent.parent
PHASE3_DIR = Path(__file__).resolve().parent
MANIFEST = WORKSPACE / "phase-1-scope-and-literature" / "models_locked.json"
DEFAULT_PROMPTS = PHASE3_DIR / "prompts_v1_locked.json"
OUT_DIR = PHASE3_DIR / "calibration-results"
STREAM = mx.new_stream(mx.gpu)

KS = (0, 2, 4, 8)
CSV_FIELDS = [
    "run_key", "timestamp_utc", "pair", "draft_repo", "prompt_id", "category",
    "mode", "k", "repeat", "prompt_tokens", "gen_tokens", "ttft_s", "decode_tps",
    "elapsed_s", "acceptance_rate", "emitted_per_round", "draft_ms_mean",
    "verify_ms_mean", "peak_mlx_gib", "exact_greedy_match", "thermal_warning",
    "power_source", "swap_usage",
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
        "memory_pressure": run_cmd("/usr/bin/memory_pressure", "-Q"),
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
    tokens, accepted = [], []
    it = gen(prompt_ids, target, **kwargs)
    try:
        for step in it:
            if t_first is None:
                t_first = time.perf_counter()
            tokens.append(int(step[0]))
            if k > 0:
                accepted.append(bool(step[2]))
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
        # Estimate rounds from non-accepted (target-corrected or bonus) tokens
        # In mlx_lm, accepted=False marks the final target-emitted token of each round
        rounds = sum(1 for a in accepted if not a) or 1
    emitted_per_round = (len(tokens) / rounds) if (rounds and rounds > 0) else None
    acc_rate = (sum(accepted) / len(accepted)) if accepted else None
    draft_ms = (statistics.mean(s[1] * 1000.0 for s in samples)) if samples else None
    verify_ms = (statistics.mean(s[2] * 1000.0 for s in samples)) if samples else None

    return {
        "tokens": tokens,
        "gen_tokens": len(tokens),
        "ttft_s": round(ttft, 4),
        "decode_tps": round(decode_tps, 2),
        "elapsed_s": round(elapsed, 3),
        "acceptance_rate": round(acc_rate, 4) if acc_rate is not None else None,
        "emitted_per_round": round(emitted_per_round, 3) if emitted_per_round is not None else None,
        "draft_ms_mean": round(draft_ms, 2) if draft_ms is not None else None,
        "verify_ms_mean": round(verify_ms, 2) if verify_ms is not None else None,
        "peak_mlx_gib": round(peak_gib, 3),
    }


def select_calibration_prompts(prompts, per_cat):
    chosen = []
    for cat in ("structured", "reasoning", "creative"):
        cat_items = [p for p in prompts if p["category"] == cat]
        chosen.extend(cat_items[:per_cat])
    return chosen


def write_csv(jsonl_path: Path, csv_path: Path):
    rows = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--pair", choices=("primary", "secondary", "both"), default="primary")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--cooldown", type=float, default=6.0)
    parser.add_argument("--duty-sleep-mult", type=float, default=1.15, help="Sleep >= mult * elapsed_s to keep GPU duty <= 50%%")
    parser.add_argument("--mem-limit-gib", type=float, default=4.5, help="MLX memory limit in GiB")
    parser.add_argument("--cache-limit-mib", type=int, default=256, help="MLX buffer cache limit in MiB")
    parser.add_argument("--batch-breather", type=float, default=20.0)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", default=True)
    args = parser.parse_args()

    # Enforce strict MLX memory & cache caps
    mx.set_memory_limit(int(args.mem_limit_gib * (1024**3)))
    mx.set_cache_limit(args.cache_limit_mib * (1024**2))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = OUT_DIR / "calibration_runs.jsonl"
    csv_path = OUT_DIR / "calibration_runs.csv"

    pre = telemetry()
    print("=== Pre-Flight Telemetry ===", flush=True)
    print(f"Power : {pre['power_source']}", flush=True)
    print(f"Swap  : {pre['swap']}", flush=True)
    print(f"Therm : {'WARNING' if pre['thermal_warning'] else 'Clean (no warnings)'}", flush=True)

    dataset = json.loads(args.prompts.read_text())
    locked = json.loads(MANIFEST.read_text())

    done_keys = set()
    baseline_tokens = {}
    if args.resume and jsonl_path.exists():
        for line in jsonl_path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            done_keys.add(rec["run_key"])
            if rec["k"] == 0 and "tokens" in rec:
                baseline_tokens[(rec["pair"], rec["prompt_id"])] = rec["tokens"]

    pairs_to_run = ["primary", "secondary"] if args.pair == "both" else [args.pair]
    target, tokenizer = load(str(WORKSPACE / locked["target"]["path"]))
    eos = set(tokenizer.eos_token_ids)

    rng = random.Random(args.seed)
    run_counter = 0
    consecutive_warns = 0

    for pair_name in pairs_to_run:
        draft_key = "draft_primary" if pair_name == "primary" else "draft_secondary"
        draft_info = locked[draft_key]
        print(f"\n--- Loading {pair_name} draft: {draft_info['repo']} ---", flush=True)
        draft, _ = load(str(WORKSPACE / draft_info["path"]))

        per_cat = 2 if pair_name == "primary" else 1
        repeats = 2 if pair_name == "primary" else 1
        chosen = select_calibration_prompts(dataset["prompts"], per_cat=per_cat)

        # Pre-encode prompts
        encoded = {}
        for item in chosen:
            msg = [{"role": "user", "content": item["prompt"]}]
            fmt = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            encoded[item["id"]] = mx.array(tokenizer.encode(fmt))

        # Light warmup
        first_ids = encoded[chosen[0]["id"]]
        _ = execute_decode(target, draft, first_ids, eos, max_tokens=16, k=0)
        _ = execute_decode(target, draft, first_ids, eos, max_tokens=16, k=4)
        gc.collect()
        time.sleep(4.0)

        # Build interleaved schedule (always run k=0 first per prompt for baseline token reference)
        schedule = []
        for item in chosen:
            ks_other = [2, 4, 8]
            rng.shuffle(ks_other)
            for rep in range(1, repeats + 1):
                order = [0] + ks_other if rep == 1 else rng.sample(list(KS), len(KS))
                for k in order:
                    schedule.append((item, "native", k, rep))
            for k in (2, 4, 8):
                schedule.append((item, "diagnostic", k, 1))

        with jsonl_path.open("a") as fout:
            for item, mode, k, rep in schedule:
                run_key = f"{pair_name}|{item['id']}|{mode}|k{k}|r{rep}"
                if run_key in done_keys:
                    continue

                prompt_ids = encoded[item["id"]]
                res = execute_decode(
                    target, draft, prompt_ids, eos, args.max_tokens, k,
                    diagnostic=(mode == "diagnostic"),
                )
                tel = telemetry()

                if k == 0 and (pair_name, item["id"]) not in baseline_tokens:
                    baseline_tokens[(pair_name, item["id"])] = res["tokens"]
                ref = baseline_tokens.get((pair_name, item["id"]))
                exact_match = (res["tokens"] == ref) if ref is not None else None

                record = {
                    "run_key": run_key,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "pair": pair_name,
                    "draft_repo": draft_info["repo"],
                    "prompt_id": item["id"],
                    "category": item["category"],
                    "mode": mode,
                    "k": k,
                    "repeat": rep,
                    "prompt_tokens": int(prompt_ids.size),
                    "exact_greedy_match": exact_match,
                    "thermal_warning": tel["thermal_warning"],
                    "power_source": tel["power_source"],
                    "swap_usage": tel["swap"],
                    **res,
                }
                fout.write(json.dumps(record) + "\n")
                fout.flush()
                done_keys.add(run_key)
                run_counter += 1

                diag_str = f" | d={res['draft_ms_mean']}ms v={res['verify_ms_mean']}ms" if mode == "diagnostic" else ""
                print(
                    f"[{run_counter:2d}] {pair_name:9s} {item['id']:13s} {mode:10s} k={k} r={rep} "
                    f"| {res['decode_tps']:5.1f} tok/s | alpha={str(res['acceptance_rate']):6s} "
                    f"| match={exact_match} | mem={res['peak_mlx_gib']:.2f}G{diag_str}",
                    flush=True,
                )

                if tel["thermal_warning"]:
                    consecutive_warns += 1
                    print(f"  [!] Thermal warning (#{consecutive_warns}); cooling 30s...", flush=True)
                    mx.clear_cache()
                    time.sleep(30.0)
                    if consecutive_warns >= 2:
                        print("  [!] Stopping cleanly for thermal protection. Re-run with --resume.", flush=True)
                        write_csv(jsonl_path, csv_path)
                        return
                else:
                    consecutive_warns = 0
                    mx.clear_cache()
                    duty_pause = max(args.cooldown, res["elapsed_s"] * args.duty_sleep_mult)
                    pause = max(duty_pause, args.batch_breather) if (run_counter % args.batch_size == 0) else duty_pause
                    time.sleep(pause)

        del draft
        gc.collect()
        mx.clear_cache()
        if pair_name != pairs_to_run[-1]:
            print("Cooling 15s before loading next draft model...", flush=True)
            time.sleep(15.0)

    write_csv(jsonl_path, csv_path)
    print(f"\nSaved CSV to {csv_path}", flush=True)


if __name__ == "__main__":
    main()
