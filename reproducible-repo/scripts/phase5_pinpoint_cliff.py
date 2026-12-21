"""Phase 5.1: Fine-Grained M3 Verify-Latency Cliff Pinpoint (k = 1..12).

Runs 12 instrumented diagnostic sweeps (k = 1, 2, ..., 12) on structured_01
(256-token decode, 100% offline, 6.5 GiB MLX cap, Low Power Mode) to pinpoint
the exact integer k where Apple M3 unified-memory verification latency jumps
and save the calibrated 12-point step-cost curve for Phase 5.2 hw_aware dynamic-k.
"""
import gc
import inspect
import json
import os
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
from mlx_lm.generate import speculative_generate_step

WORKSPACE = Path(__file__).resolve().parent.parent
PHASE5_DIR = Path(__file__).resolve().parent
MANIFEST = WORKSPACE / "phase-1-scope-and-literature" / "models_locked.json"
PROMPTS_FILE = WORKSPACE / "phase-3-dataset-and-calibration" / "prompts_v1_locked.json"
OUT_DIR = PHASE5_DIR / "results"
STREAM = mx.new_stream(mx.gpu)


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


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mx.set_memory_limit(int(6.5 * (1024**3)))
    mx.set_cache_limit(512 * (1024**2))

    pre = telemetry()
    print("=== Phase 5.1 Cliff Pinpoint Pre-Flight ===", flush=True)
    print(f"Power : {pre['power_source']}", flush=True)
    print(f"Swap  : {pre['swap']}", flush=True)
    print(f"Therm : {'WARNING' if pre['thermal_warning'] else 'Clean (no warnings)'}", flush=True)

    locked = json.loads(MANIFEST.read_text())
    target, tokenizer = load(str(WORKSPACE / locked["target"]["path"]))
    draft, _ = load(str(WORKSPACE / locked["draft_primary"]["path"]))
    eos = set(tokenizer.eos_token_ids)

    dataset = json.loads(PROMPTS_FILE.read_text())
    item = next(p for p in dataset["prompts"] if p["id"] == "structured_01")
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": item["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_ids = mx.array(tokenizer.encode(text), dtype=mx.uint32)
    max_tokens = 256

    results = {}
    t_start = time.perf_counter()

    for k in range(1, 13):
        samples = []
        gen = instrumented_generator(samples)
        mx.synchronize(STREAM)
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        t_first = None
        ntoks = 0
        it = gen(prompt_ids, target, draft_model=draft, num_draft_tokens=k,
                 stream=STREAM, max_tokens=max_tokens, prefill_step_size=512)
        try:
            for step in it:
                if t_first is None:
                    t_first = time.perf_counter()
                tok = int(step[0])
                ntoks += 1
                if tok in eos or ntoks >= max_tokens:
                    break
        finally:
            it.close()
        mx.synchronize(STREAM)
        t_end = time.perf_counter()
        peak_gib = mx.get_peak_memory() / (1024**3)
        mx.clear_cache()
        gc.collect()

        full_rounds = [s for s in samples if s[0] == k]
        d_ms = [s[1] * 1000.0 for s in full_rounds]
        v_ms = [s[2] * 1000.0 for s in full_rounds]
        tot_ms = [(s[1] + s[2]) * 1000.0 for s in full_rounds]
        decode_tps = (ntoks - 1) / max(t_end - t_first, 1e-6)
        tel = telemetry()

        row = {
            "k": k,
            "full_rounds": len(full_rounds),
            "gen_tokens": ntoks,
            "decode_tps": round(decode_tps, 2),
            "draft_ms_mean": round(statistics.mean(d_ms), 2),
            "draft_ms_median": round(statistics.median(d_ms), 2),
            "verify_ms_mean": round(statistics.mean(v_ms), 2),
            "verify_ms_median": round(statistics.median(v_ms), 2),
            "total_ms_median": round(statistics.median(tot_ms), 2),
            "peak_mlx_gib": round(peak_gib, 3),
            "thermal_warning": tel["thermal_warning"],
        }
        results[str(k)] = row
        print(
            f"[k={k:2d}/12 | {(time.perf_counter()-t_start)/60:4.1f}m] "
            f"d_med={row['draft_ms_median']:6.2f}ms | v_med={row['verify_ms_median']:6.2f}ms | "
            f"tot_med={row['total_ms_median']:6.2f}ms | {row['decode_tps']:5.1f} tok/s | "
            f"rounds={row['full_rounds']:3d} | mem={row['peak_mlx_gib']:.2f}G",
            flush=True,
        )

    out_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "prompt_id": "structured_01",
        "max_tokens": max_tokens,
        "pair": "primary (Qwen2.5-7B + 0.5B)",
        "power_mode": "macOS Low Power Mode",
        "by_k": results,
    }
    out_path = OUT_DIR / "cliff_pinpoint.json"
    out_path.write_text(json.dumps(out_payload, indent=2) + "\n")
    print(f"\nSaved {out_path} in {(time.perf_counter()-t_start)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
