"""Hardware-gentle, offline-only prompt screening for Phase 3 dataset curation.

Runs a single-pass greedy speculative decode (Qwen2.5-7B + 0.5B, k=4, max_tokens=256)
with conservative thermal pacing (6s cooldown per prompt, 15s breather every 15 prompts,
25s automatic thermal backoff) and incremental JSONL checkpointing (--resume).
"""
import argparse
import gc
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import speculative_generate_step

WORKSPACE = Path(__file__).resolve().parent.parent
PHASE3_DIR = Path(__file__).resolve().parent
MANIFEST = WORKSPACE / "phase-1-scope-and-literature" / "models_locked.json"
DEFAULT_PROMPTS = PHASE3_DIR / "prompts_v1.json"
DEFAULT_OUT = PHASE3_DIR / "screen_results.jsonl"
STREAM = mx.new_stream(mx.gpu)


def check_thermal_warning():
    r = subprocess.run(["/usr/bin/pmset", "-g", "therm"], capture_output=True, text=True, check=False)
    out = r.stdout.strip()
    warn = ("No thermal warning" not in out) or ("CPU_Speed_Limit" in out and "100" not in out)
    return warn, out


def run_one(target, draft, tokenizer, prompt_text, max_tokens, k):
    messages = [{"role": "user", "content": prompt_text}]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = mx.array(tokenizer.encode(formatted))
    eos = set(tokenizer.eos_token_ids)

    mx.synchronize(STREAM)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    t_first = None
    tokens, accepted = [], []
    it = speculative_generate_step(
        prompt_ids, target, draft_model=draft, num_draft_tokens=k,
        stream=STREAM, max_tokens=max_tokens, prefill_step_size=512,
    )
    try:
        for step in it:
            if t_first is None:
                t_first = time.perf_counter()
            tokens.append(int(step[0]))
            accepted.append(bool(step[2]))
            if step[0] in eos:
                break
    finally:
        it.close()
    mx.synchronize(STREAM)
    elapsed = time.perf_counter() - t0
    decode_s = max(elapsed - (t_first - t0), 1e-9)
    decode_tps = (len(tokens) - 1) / decode_s if len(tokens) > 1 else 0.0
    return {
        "prompt_tokens": int(prompt_ids.size),
        "gen_tokens": len(tokens),
        "hit_cap": len(tokens) >= max_tokens,
        "decode_tps": round(decode_tps, 2),
        "acceptance_rate": round(sum(accepted) / len(accepted), 4) if accepted else 0.0,
        "peak_mlx_gib": round(mx.get_peak_memory() / (1024**3), 3),
        "elapsed_s": round(elapsed, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--cooldown", type=float, default=6.0)
    parser.add_argument("--batch-breather", type=float, default=15.0)
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on prompts to screen this invocation")
    args = parser.parse_args()

    dataset = json.loads(args.prompts.read_text())
    prompts = dataset["prompts"]

    done_ids = set()
    if args.resume and args.out.exists():
        for line in args.out.read_text().splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["id"])

    todo = [p for p in prompts if p["id"] not in done_ids]
    if args.limit > 0:
        todo = todo[:args.limit]

    print(f"Total prompts: {len(prompts)} | Already screened: {len(done_ids)} | Running now: {len(todo)}", flush=True)
    if not todo:
        summarize(args.out)
        return

    locked = json.loads(MANIFEST.read_text())
    target, tokenizer = load(str(WORKSPACE / locked["target"]["path"]))
    draft, _ = load(str(WORKSPACE / locked["draft_primary"]["path"]))

    # Light warmup
    _ = run_one(target, draft, tokenizer, todo[0]["prompt"], max_tokens=16, k=args.k)
    gc.collect()
    time.sleep(3.0)

    consecutive_warns = 0
    with args.out.open("a") as fout:
        for idx, item in enumerate(todo, 1):
            res = run_one(target, draft, tokenizer, item["prompt"], args.max_tokens, args.k)
            warn, _ = check_thermal_warning()
            record = {
                "id": item["id"],
                "category": item["category"],
                "subtask": item["subtask"],
                "k": args.k,
                "max_tokens": args.max_tokens,
                "thermal_warning": warn,
                **res,
            }
            fout.write(json.dumps(record) + "\n")
            fout.flush()
            flag = "SHORT" if res["gen_tokens"] < 220 else "OK"
            print(
                f"[{idx:2d}/{len(todo)}] {item['id']:14s} | gen={res['gen_tokens']:3d} ({flag:5s}) "
                f"| alpha={res['acceptance_rate']:.3f} | {res['decode_tps']:5.1f} tok/s | {res['elapsed_s']:4.1f}s",
                flush=True,
            )
            if warn:
                consecutive_warns += 1
                print(f"  [!] Thermal warning detected (#{consecutive_warns}); cooling 25s...", flush=True)
                time.sleep(25.0)
                if consecutive_warns >= 2:
                    print("  [!] Stopping early to protect hardware. Re-run with --resume once cool.", flush=True)
                    break
            else:
                consecutive_warns = 0
                if idx < len(todo):
                    pause = args.batch_breather if (idx % args.batch_size == 0) else args.cooldown
                    time.sleep(pause)

    summarize(args.out)


def summarize(out_path: Path):
    rows = [json.loads(line) for line in out_path.read_text().splitlines() if line.strip()]
    print("\n=== Screening Summary ===")
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    for cat in ("structured", "reasoning", "creative"):
        cat_rows = by_cat.get(cat, [])
        if not cat_rows:
            continue
        gens = [r["gen_tokens"] for r in cat_rows]
        alphas = [r["acceptance_rate"] for r in cat_rows]
        short = [r["id"] for r in cat_rows if r["gen_tokens"] < 220]
        print(
            f"{cat:10s}: n={len(cat_rows):2d} | gen_tokens min/med={min(gens)}/{int(statistics.median(gens))} "
            f"| alpha med={statistics.median(alphas):.3f} (range {min(alphas):.3f}-{max(alphas):.3f}) "
            f"| short(<220): {short}"
        )


if __name__ == "__main__":
    main()
