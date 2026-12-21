"""Phase 5.2: Full 60-Prompt 3-Way Dynamic-k Evaluation (Option A — Strictly Paired).

Schedule (300 runs total, 100% offline, resumable, macOS Low Power Mode):
  - All 60 Phase 4 prompts (20 structured, 20 reasoning, 20 creative), 256-token cap
  - Per prompt (5 runs):
      1. baseline (k=0, target-only) x 1 repeat  [fresh paired anchor + lossless token cache]
      2. conf_only (K_MAX=12, cum_p < 0.40) x 2 repeats
      3. hw_aware  (K_MAX=12, threshold-free horizon lookahead over measured T_M3(1..12)) x 2 repeats
  - Dynamic runs are interleaved per prompt and timed cleanly; 100% exact-match checked.

Hardware hygiene:
  - 100% offline (HF_HUB_OFFLINE=1, local pinned checkpoints)
  - MLX cap: 6.5 GiB (512 MiB cache limit cleared between runs)
  - Supports --max-runs and --max-minutes for clean resumable blocks
"""
import argparse
import csv
import functools
import gc
import json
import os
import random
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import (
    DEFAULT_QUANTIZED_KV_START,
    generate_step,
    greedy_sampler,
    maybe_quantize_kv_cache,
)
from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache, trim_prompt_cache

WORKSPACE = Path(__file__).resolve().parent.parent
PHASE5_DIR = Path(__file__).resolve().parent
MANIFEST = WORKSPACE / "phase-1-scope-and-literature" / "models_locked.json"
PROMPTS_FILE = WORKSPACE / "phase-3-dataset-and-calibration" / "prompts_v1_locked.json"
CLIFF_FILE = PHASE5_DIR / "results" / "cliff_pinpoint.json"
OUT_DIR = PHASE5_DIR / "results"
STREAM = mx.new_stream(mx.gpu)

K_MAX = 12
CONF_THRESHOLD = 0.40

CSV_FIELDS = [
    "run_key", "timestamp_utc", "prompt_id", "category", "policy", "k_max",
    "repeat", "prompt_tokens", "gen_tokens", "ttft_s", "decode_tps", "elapsed_s",
    "draft_token_share", "emitted_per_round", "mean_k", "num_rounds",
    "k_histogram", "peak_mlx_gib", "exact_greedy_match", "first_diff_idx",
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
        "thermal_warning": warn,
        "power_source": run_cmd("/usr/bin/pmset", "-g", "batt").partition("\n")[0],
    }


def load_round_cost_table():
    data = json.loads(CLIFF_FILE.read_text())
    return {int(k): float(v["total_ms_median"]) for k, v in data["by_k"].items()}


def dynamic_speculative_generate_step(
    prompt: mx.array,
    model,
    draft_model,
    *,
    policy: str,
    round_cost_ms: dict,
    k_max: int = K_MAX,
    max_tokens: int = 256,
    stream=STREAM,
    prefill_step_size: int = 512,
    round_k_log: list | None = None,
):
    """Lossless speculative decoding where the draft model self-selects k in [1, k_max]."""
    y = prompt.astype(mx.uint32)
    model_cache = make_prompt_cache(model)
    draft_cache = make_prompt_cache(draft_model)
    if not can_trim_prompt_cache(model_cache):
        raise ValueError("Target KV cache must be trimmable.")

    quantize_cache_fn = functools.partial(
        maybe_quantize_kv_cache,
        quantized_kv_start=DEFAULT_QUANTIZED_KV_START,
        kv_group_size=64,
        kv_bits=None,
    )

    def _step(m, cache, inp, n_predict=1):
        logits = m(inp[None], cache=cache)
        logits = logits[:, -n_predict:, :]
        quantize_cache_fn(cache)
        logits = logits.squeeze(0)
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        tok = greedy_sampler(logprobs)
        return tok, logprobs

    def _prefill(m, cache, inp):
        while inp.size > 1:
            n_proc = min(prefill_step_size, inp.size - 1)
            m(inp[:n_proc][None], cache=cache)
            quantize_cache_fn(cache)
            mx.eval([c.state for c in cache])
            inp = inp[n_proc:]
            mx.clear_cache()
        return inp

    def _rewind_cache(num_draft, num_accept):
        trim_prompt_cache(model_cache, num_draft - num_accept)
        trim_prompt_cache(draft_cache, max(num_draft - num_accept - 1, 0))

    def _draft_dynamic(cur_y, max_k):
        ys = []
        cum_p = 1.0
        exp_emitted = 1.0  # 1 guaranteed target token even if all drafts rejected

        for t in range(1, max_k + 1):
            cur_y, logprobs = _step(draft_model, draft_cache, cur_y)
            max_lp = mx.max(logprobs)
            mx.eval(cur_y, max_lp)
            p_t = float(mx.exp(max_lp).item())
            ys.append(cur_y)

            cum_p *= p_t
            exp_emitted += cum_p

            if t == max_k:
                break

            if policy == "conf_only":
                if cum_p < CONF_THRESHOLD:
                    break
            elif policy == "hw_aware":
                tps_now = exp_emitted / round_cost_ms[t]
                # Horizon lookahead over remaining h in [t+1, max_k] to handle
                # non-convex step-function cliffs (e.g., M3 k=7 -> k=8 tile jump).
                p_cont = min(p_t, cum_p ** (1.0 / t))
                proj_cum = cum_p
                proj_emit = exp_emitted
                best_future_tps = 0.0
                for h in range(t + 1, max_k + 1):
                    proj_cum *= p_cont
                    proj_emit += proj_cum
                    cand_tps = proj_emit / round_cost_ms[h]
                    if cand_tps > best_future_tps:
                        best_future_tps = cand_tps
                if best_future_tps <= tps_now:
                    break
            else:
                raise ValueError(f"Unknown policy: {policy}")

        return mx.concatenate(ys), len(ys)

    with mx.stream(stream):
        draft_y = _prefill(draft_model, draft_cache, y)
        y = _prefill(model, model_cache, y)

        ntoks = 0
        num_draft = 0
        n = 0
        try:
            while True:
                max_k = min(max_tokens - ntoks, k_max)
                if max_k <= 0:
                    break
                draft_tokens, num_draft = _draft_dynamic(draft_y, max_k)
                if round_k_log is not None:
                    round_k_log.append(num_draft)
                y = mx.concatenate([y, draft_tokens])
                tokens, logprobs = _step(model, model_cache, y, num_draft + 1)
                mx.eval(tokens, draft_tokens)
                draft_list = draft_tokens.tolist()
                token_list = tokens.tolist()

                n = 0
                while n < num_draft:
                    tn, dtn, lpn = token_list[n], draft_list[n], logprobs[n]
                    if tn != dtn:
                        break
                    n += 1
                    ntoks += 1
                    yield tn, lpn, True
                    if ntoks >= max_tokens:
                        break

                if ntoks < max_tokens:
                    ntoks += 1
                    yield token_list[n], logprobs[n], False

                if ntoks >= max_tokens:
                    break

                y = tokens[n : n + 1]
                if n == num_draft:
                    draft_y = mx.concatenate([draft_tokens[-1:], y])
                else:
                    draft_y = y
                _rewind_cache(num_draft, n)
        finally:
            _rewind_cache(num_draft, n)


def execute_run(target, draft, prompt_ids, eos, max_tokens, policy, round_cost_ms):
    mx.synchronize(STREAM)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    t_first = None
    tokens, from_draft = [], []
    round_k_log = [] if policy != "baseline" else None

    if policy == "baseline":
        it = generate_step(prompt_ids, target, stream=STREAM, max_tokens=max_tokens, prefill_step_size=512)
    else:
        it = dynamic_speculative_generate_step(
            prompt_ids, target, draft,
            policy=policy, round_cost_ms=round_cost_ms,
            k_max=K_MAX, max_tokens=max_tokens, stream=STREAM,
            prefill_step_size=512, round_k_log=round_k_log,
        )

    try:
        for step in it:
            if t_first is None:
                t_first = time.perf_counter()
            tok = int(step[0])
            tokens.append(tok)
            if policy != "baseline":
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
    num_rounds = len(round_k_log) if round_k_log else None
    emitted_per_round = (len(tokens) / num_rounds) if num_rounds else None
    mean_k = (sum(round_k_log) / num_rounds) if num_rounds else None
    k_hist = dict(sorted(Counter(round_k_log).items())) if round_k_log else None

    return {
        "tokens": tokens,
        "gen_tokens": len(tokens),
        "ttft_s": round(ttft, 3),
        "decode_tps": round(decode_tps, 2),
        "elapsed_s": round(t_end - t0, 3),
        "draft_token_share": round(draft_share, 4) if draft_share is not None else None,
        "emitted_per_round": round(emitted_per_round, 3) if emitted_per_round is not None else None,
        "mean_k": round(mean_k, 3) if mean_k is not None else None,
        "num_rounds": num_rounds,
        "k_histogram": json.dumps(k_hist) if k_hist is not None else None,
        "peak_mlx_gib": round(peak_gib, 3),
    }


def build_schedule(all_prompts, seed=2026):
    rng = random.Random(seed)
    selected = []
    for cat in ("structured", "reasoning", "creative"):
        cat_items = [p for p in all_prompts if p["category"] == cat][:20]
        selected.extend(cat_items)

    schedule = []
    for item in selected:
        # 1 fresh paired baseline first, then interleaved 2 repeats of conf_only & hw_aware
        schedule.append((item, "baseline", 1))
        for rep in (1, 2):
            pols = ["conf_only", "hw_aware"]
            rng.shuffle(pols)
            for pol in pols:
                schedule.append((item, pol, rep))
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
    parser = argparse.ArgumentParser(description="Phase 5.2 Full 60-Prompt Dynamic-k Runner")
    parser.add_argument("--max-runs", type=int, default=150)
    parser.add_argument("--max-minutes", type=float, default=60.0)
    parser.add_argument("--mem-limit-gib", type=float, default=6.5)
    parser.add_argument("--cache-limit-mib", type=int, default=512)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    dataset = json.loads(PROMPTS_FILE.read_text())
    schedule = build_schedule(dataset["prompts"], seed=args.seed)
    round_cost_ms = load_round_cost_table()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = OUT_DIR / "phase5_dynamic_runs.jsonl"
    csv_path = OUT_DIR / "phase5_dynamic_runs.csv"
    base_tok_path = OUT_DIR / "baseline_tokens.json"

    done_keys = set()
    if jsonl_path.exists():
        for line in jsonl_path.read_text().splitlines():
            if line.strip():
                done_keys.add(json.loads(line)["run_key"])

    sched_keys = {f"{item['id']}|{pol}|r{rep}" for item, pol, rep in schedule}
    done_sched = len(done_keys & sched_keys)
    print(f"=== Phase 5.2 Progress: {done_sched}/{len(schedule)} ({100*done_sched/len(schedule):.1f}%) ===", flush=True)
    if args.dry_run:
        return

    remaining = []
    for item, pol, rep in schedule:
        rk = f"{item['id']}|{pol}|r{rep}"
        if rk not in done_keys:
            remaining.append((rk, item, pol, rep))

    if not remaining:
        print("All Phase 5.2 runs are already complete!", flush=True)
        write_csv(jsonl_path, csv_path)
        return

    baseline_tokens = json.loads(base_tok_path.read_text()) if base_tok_path.exists() else {}
    mx.set_memory_limit(int(args.mem_limit_gib * (1024**3)))
    mx.set_cache_limit(args.cache_limit_mib * (1024**2))

    session_start = time.perf_counter()
    deadline = session_start + args.max_minutes * 60.0

    pre = telemetry()
    print("=== Phase 5.2 Session Pre-Flight ===", flush=True)
    print(f"Power : {pre['power_source']}", flush=True)
    print(f"Swap  : {pre['swap']}", flush=True)
    print(f"Therm : {'WARNING' if pre['thermal_warning'] else 'Clean (no warnings)'}", flush=True)
    print(f"Budget: {args.max_minutes:.0f} min | max_runs={args.max_runs} | K_MAX={K_MAX} | MLX cap={args.mem_limit_gib:.1f} GiB", flush=True)

    locked = json.loads(MANIFEST.read_text())
    target, tokenizer = load(str(WORKSPACE / locked["target"]["path"]))
    draft, _ = load(str(WORKSPACE / locked["draft_primary"]["path"]))
    eos = set(tokenizer.eos_token_ids)

    encoded_cache = {}
    def get_prompt_ids(item):
        pid = item["id"]
        if pid not in encoded_cache:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": item["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            encoded_cache[pid] = mx.array(tokenizer.encode(text), dtype=mx.uint32)
        return encoded_cache[pid]

    completed_this_session = 0
    consecutive_thermal = 0

    for rk, item, pol, rep in remaining:
        if completed_this_session >= args.max_runs:
            print(f"\nReached {args.max_runs}-run block limit. Stopping cleanly.", flush=True)
            break
        if time.perf_counter() >= deadline:
            print(f"\nReached {args.max_minutes:.0f}-minute session limit. Stopping cleanly.", flush=True)
            break

        prompt_ids = get_prompt_ids(item)
        res = execute_run(target, draft, prompt_ids, eos, 256, pol, round_cost_ms)
        tel = telemetry()

        pid = item["id"]
        if pol == "baseline":
            baseline_tokens[pid] = res["tokens"]
            base_tok_path.write_text(json.dumps(baseline_tokens))
            exact_match, first_diff = True, None
        else:
            ref = baseline_tokens.get(pid)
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
            "prompt_id": pid,
            "category": item["category"],
            "policy": pol,
            "k_max": 0 if pol == "baseline" else K_MAX,
            "repeat": rep,
            "prompt_tokens": int(prompt_ids.size),
            "gen_tokens": res["gen_tokens"],
            "ttft_s": res["ttft_s"],
            "decode_tps": res["decode_tps"],
            "elapsed_s": res["elapsed_s"],
            "draft_token_share": res["draft_token_share"],
            "emitted_per_round": res["emitted_per_round"],
            "mean_k": res["mean_k"],
            "num_rounds": res["num_rounds"],
            "k_histogram": res["k_histogram"],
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
        completed_this_session += 1

        elapsed_m = (time.perf_counter() - session_start) / 60.0
        done_now = len(done_keys & sched_keys)
        k_str = f"mean_k={res['mean_k']:5.2f}" if res["mean_k"] is not None else "mean_k=  ---"
        m_str = "match=True" if exact_match else f"match=False(diff@{first_diff})"
        print(
            f"[{done_now:3d}/{len(schedule)} | {elapsed_m:5.1f}m] {pid:<13} {pol:<9} r={rep} | "
            f"{res['decode_tps']:5.1f} tok/s | {k_str} | {m_str} | mem={res['peak_mlx_gib']:.2f}G",
            flush=True,
        )

        if tel["thermal_warning"]:
            consecutive_thermal += 1
            print(f"  [THERMAL] Warning #{consecutive_thermal} — backing off 30s...", flush=True)
            time.sleep(30.0)
            if consecutive_thermal >= 2:
                print("  [THERMAL] Two consecutive warnings; exiting cleanly.", flush=True)
                break
        else:
            consecutive_thermal = 0

    write_csv(jsonl_path, csv_path)
    done_now = len(done_keys & sched_keys)
    print(f"\n=== Phase 5.2 Progress: {done_now}/{len(schedule)} ({100*done_now/len(schedule):.1f}%) ===", flush=True)
    print(f"Session completed {completed_this_session} runs in {(time.perf_counter()-session_start)/60.0:.1f} min.", flush=True)
    print(f"CSV updated: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
