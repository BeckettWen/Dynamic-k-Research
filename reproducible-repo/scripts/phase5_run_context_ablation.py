"""Phase 5.3: Locked Stress-Test Ablation — Context-Length Scaling (Short vs 2K vs 4K).

Tests unified-memory KV-cache & attention verification pressure on Apple M3 (16 GiB, LPM):
  Part A (72 runs): 6 prompts (2/cat) x 3 context lengths (short, 2k, 4k) x 4 methods
                    (baseline k=0, fixed_k4, fixed_k8, hw_aware K_MAX=12), 128-token decode.
  Part B (10 runs): Instrumented step-cost diagnostic on structured_01 at 2k & 4k across
                    k in {2, 4, 7, 8, 12} to measure how KV-cache growth shifts T_verify(k)
                    and the k=7 -> k=8 Metal tile cliff.

Total: 82 runs (~50-60 min in Low Power Mode), 100% offline, resumable, 6.5 GiB MLX cap.
"""
import argparse
import csv
import gc
import inspect
import json
import os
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

from run_phase5_dynamic_k import (
    K_MAX,
    STREAM,
    dynamic_speculative_generate_step,
    load_round_cost_table,
)

WORKSPACE = Path(__file__).resolve().parent.parent
PHASE5_DIR = Path(__file__).resolve().parent
MANIFEST = WORKSPACE / "phase-1-scope-and-literature" / "models_locked.json"
PROMPTS_FILE = WORKSPACE / "phase-3-dataset-and-calibration" / "prompts_v1_locked.json"
OUT_DIR = PHASE5_DIR / "results"

SELECTED_IDS = (
    "structured_01", "structured_02",
    "reasoning_01", "reasoning_02",
    "creative_01", "creative_02",
)
CONTEXT_TARGETS = (("short", 0), ("2k", 2048), ("4k", 4096))
METHODS = ("baseline", "fixed_k4", "fixed_k8", "hw_aware")
DIAG_KS = (2, 4, 7, 8, 12)
DECODE_TOKENS = 128

FILLER_PARAGRAPHS = [
    "Section {i}. Unified Memory Architecture Notes: Modern consumer systems-on-chip integrate CPU cores, GPU shader units, and neural accelerators on a shared high-bandwidth LPDDR memory fabric. Unlike discrete datacenter accelerators with dedicated HBM stacks, unified memory eliminates explicit host-to-device transfers while coupling model weight reads, key-value cache scans, and attention workspace allocations onto the same physical memory channels.",
    "Section {i}. Quantized Matrix Multiplication Tiling: Low-bit weight quantization reduces static memory footprint and bandwidth demand per decoded token. During autoregressive decoding, single-token matrix-vector products are strictly memory-bandwidth bound, whereas batched verification of multiple speculative tokens shifts execution toward tiled matrix-matrix kernels whose latency exhibits discrete step transitions at SIMD-group tile boundaries.",
    "Section {i}. KV-Cache Scaling Characteristics: As prompt context length expands from hundreds to thousands of tokens, grouped-query attention key-value caches grow linearly in sequence length and transformer depth. Each verification pass must stream both quantized projection weights and the full accumulated KV cache across the unified memory bus, increasing per-round latency and altering the optimal speculative draft budget.",
    "Section {i}. Thermal and Power Envelope Considerations: Passively cooled laptops enforce sustained power budgets that reduce peak GPU clock frequencies relative to short burst workloads. Evaluating inference algorithms under steady-state low-power thermal equilibrium isolates architectural bottlenecks from transient turbo-boost variance and yields reproducible latency distributions across multi-hour experimental sweeps.",
]

CSV_FIELDS = [
    "run_key", "timestamp_utc", "part", "prompt_id", "category", "context_bucket",
    "method", "k_param", "prompt_tokens", "gen_tokens", "ttft_s", "decode_tps",
    "elapsed_s", "draft_token_share", "emitted_per_round", "mean_k",
    "draft_ms_median", "verify_ms_median", "peak_mlx_gib",
    "exact_greedy_match", "first_diff_idx", "thermal_warning", "power_source", "swap_usage",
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


def build_prompt_ids(tokenizer, raw_prompt: str, target_tokens: int) -> mx.array:
    def encode_msg(content: str):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return tokenizer.encode(text)

    if target_tokens <= 0:
        return mx.array(encode_msg(raw_prompt), dtype=mx.uint32)

    # Build deterministic background notes until we reach ~target_tokens
    blocks = []
    idx = 1
    header = "Background reference notes (ignore unless directly relevant; strictly follow the final User Instruction below):\n\n"
    footer = f"\n\nUser Instruction:\n{raw_prompt}"
    while True:
        candidate = header + "\n\n".join(blocks) + footer
        ids = encode_msg(candidate)
        if len(ids) >= target_tokens:
            break
        blocks.append(FILLER_PARAGRAPHS[(idx - 1) % len(FILLER_PARAGRAPHS)].format(i=idx))
        idx += 1

    # Trim excess background tokens cleanly while keeping exact header + User Instruction intact
    if len(ids) > target_tokens + 16:
        overflow = len(ids) - target_tokens
        bg_text = "\n\n".join(blocks)
        bg_ids = tokenizer.encode(bg_text)
        trimmed_bg = tokenizer.decode(bg_ids[: max(1, len(bg_ids) - overflow)])
        ids = encode_msg(header + trimmed_bg + footer)

    return mx.array(ids, dtype=mx.uint32)


def execute_run(target, draft, prompt_ids, eos, max_tokens, method, k_param, round_cost_ms, diagnostic=False):
    mx.synchronize(STREAM)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    t_first = None
    tokens, from_draft = [], []
    round_k_log = [] if method == "hw_aware" else None
    samples = [] if diagnostic else None

    if method == "baseline":
        it = generate_step(prompt_ids, target, stream=STREAM, max_tokens=max_tokens, prefill_step_size=512)
    elif method == "hw_aware":
        it = dynamic_speculative_generate_step(
            prompt_ids, target, draft,
            policy="hw_aware", round_cost_ms=round_cost_ms,
            k_max=K_MAX, max_tokens=max_tokens, stream=STREAM,
            prefill_step_size=512, round_k_log=round_k_log,
        )
    else:
        gen = instrumented_generator(samples) if diagnostic else speculative_generate_step
        it = gen(
            prompt_ids, target, draft_model=draft, num_draft_tokens=k_param,
            stream=STREAM, max_tokens=max_tokens, prefill_step_size=512,
        )

    try:
        for step in it:
            if t_first is None:
                t_first = time.perf_counter()
            tok = int(step[0])
            tokens.append(tok)
            if method != "baseline":
                from_draft.append(bool(step[2]))
            if tok in eos or len(tokens) >= max_tokens:
                break
    finally:
        it.close()

    mx.synchronize(STREAM)
    t_end = time.perf_counter()
    peak_gib = mx.get_peak_memory() / (1024**3)
    mx.clear_cache()
    gc.collect()

    ttft = (t_first - t0) if t_first else (t_end - t0)
    decode_s = max(t_end - t_first, 1e-6) if t_first else max(t_end - t0, 1e-6)
    decode_tps = max(len(tokens) - 1, 1) / decode_s

    draft_share = (sum(from_draft) / len(from_draft)) if from_draft else None
    if round_k_log:
        num_rounds = len(round_k_log)
        emitted_per_round = len(tokens) / num_rounds
        mean_k = sum(round_k_log) / num_rounds
    elif method != "baseline":
        target_emits = sum(1 for x in from_draft if not x)
        emitted_per_round = (len(tokens) / target_emits) if target_emits else None
        mean_k = float(k_param)
    else:
        emitted_per_round, mean_k = None, None

    d_med, v_med = None, None
    if samples:
        full = [s for s in samples if s[0] == k_param]
        if full:
            d_med = round(statistics.median(s[1] * 1000.0 for s in full), 2)
            v_med = round(statistics.median(s[2] * 1000.0 for s in full), 2)

    return {
        "tokens": tokens,
        "gen_tokens": len(tokens),
        "ttft_s": round(ttft, 3),
        "decode_tps": round(decode_tps, 2),
        "elapsed_s": round(t_end - t0, 3),
        "draft_token_share": round(draft_share, 4) if draft_share is not None else None,
        "emitted_per_round": round(emitted_per_round, 3) if emitted_per_round is not None else None,
        "mean_k": round(mean_k, 3) if mean_k is not None else None,
        "draft_ms_median": d_med,
        "verify_ms_median": v_med,
        "peak_mlx_gib": round(peak_gib, 3),
    }


def build_schedule(prompt_map):
    schedule = []
    # Part A: 6 prompts x 3 contexts x 4 methods = 72 runs
    for ctx_name, ctx_toks in CONTEXT_TARGETS:
        for pid in SELECTED_IDS:
            item = prompt_map[pid]
            for m in METHODS:
                kp = 0 if m == "baseline" else (4 if m == "fixed_k4" else (8 if m == "fixed_k8" else K_MAX))
                rk = f"main|{pid}|{ctx_name}|{m}"
                schedule.append((rk, "main", item, ctx_name, ctx_toks, m, kp, False))
    # Part B: 2k & 4k diagnostic cliff checks on structured_01 x {2,4,7,8,12} = 10 runs
    item0 = prompt_map["structured_01"]
    for ctx_name, ctx_toks in (("2k", 2048), ("4k", 4096)):
        for k in DIAG_KS:
            rk = f"diag|structured_01|{ctx_name}|k{k}"
            schedule.append((rk, "diag", item0, ctx_name, ctx_toks, f"diag_k{k}", k, True))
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


def main():
    parser = argparse.ArgumentParser(description="Phase 5.3 Context-Length Scaling Ablation")
    parser.add_argument("--max-runs", type=int, default=100)
    parser.add_argument("--max-minutes", type=float, default=120.0)
    parser.add_argument("--mem-limit-gib", type=float, default=6.5)
    parser.add_argument("--cache-limit-mib", type=int, default=512)
    args = parser.parse_args()

    dataset = json.loads(PROMPTS_FILE.read_text())
    prompt_map = {p["id"]: p for p in dataset["prompts"]}
    schedule = build_schedule(prompt_map)
    round_cost_ms = load_round_cost_table()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = OUT_DIR / "phase5_context_runs.jsonl"
    csv_path = OUT_DIR / "phase5_context_runs.csv"
    base_tok_path = OUT_DIR / "context_baseline_tokens.json"

    done_keys = set()
    if jsonl_path.exists():
        for line in jsonl_path.read_text().splitlines():
            if line.strip():
                done_keys.add(json.loads(line)["run_key"])

    sched_keys = {row[0] for row in schedule}
    done_sched = len(done_keys & sched_keys)
    print(f"=== Phase 5.3 Progress: {done_sched}/{len(schedule)} ({100*done_sched/len(schedule):.1f}%) ===", flush=True)

    remaining = [row for row in schedule if row[0] not in done_keys]
    if not remaining:
        print("All Phase 5.3 runs are already complete!", flush=True)
        write_csv(jsonl_path, csv_path)
        return

    baseline_tokens = json.loads(base_tok_path.read_text()) if base_tok_path.exists() else {}
    mx.set_memory_limit(int(args.mem_limit_gib * (1024**3)))
    mx.set_cache_limit(args.cache_limit_mib * (1024**2))

    session_start = time.perf_counter()
    deadline = session_start + args.max_minutes * 60.0

    pre = telemetry()
    print("=== Phase 5.3 Session Pre-Flight ===", flush=True)
    print(f"Power : {pre['power_source']}", flush=True)
    print(f"Swap  : {pre['swap']}", flush=True)
    print(f"Therm : {'WARNING' if pre['thermal_warning'] else 'Clean (no warnings)'}", flush=True)
    print(f"Budget: {args.max_minutes:.0f} min | decode={DECODE_TOKENS} tok | MLX cap={args.mem_limit_gib:.1f} GiB", flush=True)

    locked = json.loads(MANIFEST.read_text())
    target, tokenizer = load(str(WORKSPACE / locked["target"]["path"]))
    draft, _ = load(str(WORKSPACE / locked["draft_primary"]["path"]))
    eos = set(tokenizer.eos_token_ids)

    encoded_cache = {}
    def get_ids(item, ctx_name, ctx_toks):
        key = (item["id"], ctx_name)
        if key not in encoded_cache:
            encoded_cache[key] = build_prompt_ids(tokenizer, item["prompt"], ctx_toks)
        return encoded_cache[key]

    completed = 0
    consecutive_thermal = 0

    for rk, part, item, ctx_name, ctx_toks, method, kp, diag in remaining:
        if completed >= args.max_runs or time.perf_counter() >= deadline:
            print("\nReached session limit. Stopping cleanly.", flush=True)
            break

        prompt_ids = get_ids(item, ctx_name, ctx_toks)
        res = execute_run(target, draft, prompt_ids, eos, DECODE_TOKENS, method, kp, round_cost_ms, diagnostic=diag)
        tel = telemetry()

        bkey = f"{item['id']}|{ctx_name}"
        if method == "baseline":
            baseline_tokens[bkey] = res["tokens"]
            base_tok_path.write_text(json.dumps(baseline_tokens))
            exact_match, first_diff = True, None
        else:
            ref = baseline_tokens.get(bkey)
            if ref is None:
                exact_match, first_diff = None, None
            elif res["tokens"] == ref:
                exact_match, first_diff = True, None
            else:
                exact_match = False
                first_diff = next((i for i, (a, b) in enumerate(zip(res["tokens"], ref)) if a != b), min(len(res["tokens"]), len(ref)))

        record = {
            "run_key": rk,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "part": part,
            "prompt_id": item["id"],
            "category": item["category"],
            "context_bucket": ctx_name,
            "method": method,
            "k_param": kp,
            "prompt_tokens": int(prompt_ids.size),
            "gen_tokens": res["gen_tokens"],
            "ttft_s": res["ttft_s"],
            "decode_tps": res["decode_tps"],
            "elapsed_s": res["elapsed_s"],
            "draft_token_share": res["draft_token_share"],
            "emitted_per_round": res["emitted_per_round"],
            "mean_k": res["mean_k"],
            "draft_ms_median": res["draft_ms_median"],
            "verify_ms_median": res["verify_ms_median"],
            "peak_mlx_gib": res["peak_mlx_gib"],
            "exact_greedy_match": exact_match,
            "first_diff_idx": first_diff,
            "thermal_warning": tel["thermal_warning"],
            "power_source": tel["power_source"],
            "swap_usage": tel["swap"],
        }
        with jsonl_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        done_keys.add(rk)
        completed += 1

        elapsed_m = (time.perf_counter() - session_start) / 60.0
        done_now = len(done_keys & sched_keys)
        extra = f"d={res['draft_ms_median']}ms v={res['verify_ms_median']}ms" if diag else (
            f"mean_k={res['mean_k']:.2f}" if res["mean_k"] is not None else "baseline"
        )
        print(
            f"[{done_now:2d}/{len(schedule)} | {elapsed_m:4.1f}m] {ctx_name:<5}({int(prompt_ids.size):4d}t) "
            f"{item['id']:<13} {method:<8} | {res['decode_tps']:5.1f} tok/s | ttft={res['ttft_s']:5.2f}s | "
            f"{extra:<18} | mem={res['peak_mlx_gib']:.2f}G",
            flush=True,
        )

        if tel["thermal_warning"]:
            consecutive_thermal += 1
            time.sleep(30.0)
            if consecutive_thermal >= 2:
                break
        else:
            consecutive_thermal = 0

    write_csv(jsonl_path, csv_path)
    done_now = len(done_keys & sched_keys)
    print(f"\n=== Phase 5.3 Progress: {done_now}/{len(schedule)} ({100*done_now/len(schedule):.1f}%) ===", flush=True)
    print(f"Session completed {completed} runs in {(time.perf_counter()-session_start)/60.0:.1f} min.", flush=True)
    print(f"CSV updated: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
