"""
Run any local Ollama model and calculate all benchmark metrics:
  - Time to first token (TTFT)
  - Total response latency
  - Tokens per second
  - Prompt / completion token counts
  - Ollama process memory usage (RSS, MB)

Usage:
    # single prompt
    python run_model.py --model llama3.2:3b --prompt "Explain a hash map."

    # several prompts inline, no file needed (repeat --prompt as many times as you want)
    python run_model.py --model llama3.2:3b \
        --prompt "Explain a hash map." \
        --prompt "Write a Python palindrome check." \
        --prompt "What is TCP vs UDP?"

    # 15-20 prompts from a file (one prompt per line) -- best option for a full batch
    python run_model.py --model phi4-mini --file prompts.txt

    # file + extra inline prompts combined
    python run_model.py --model phi4-mini --file prompts.txt --prompt "One more question."

    # save results to CSV
    python run_model.py --model mistral:7b --file prompts.txt --out results.csv

    # different temperature
    python run_model.py --model llama3.2:3b --prompt "Write a haiku." --temperature 0
"""

import argparse
import csv
import json
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Optional

import psutil
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"


@dataclass
class RunMetrics:
    model: str
    prompt: str
    response_text: str

    ttft_seconds: float
    total_duration_seconds: float

    load_duration_seconds: float
    prompt_eval_duration_seconds: float
    generation_duration_seconds: float

    prompt_tokens_per_second: float
    generation_tokens_per_second: float

    prompt_tokens: int
    completion_tokens: int

    memory_mb: Optional[float]

    error: Optional[str] = None

def get_ollama_memory_mb() -> Optional[float]:
    """Sum RSS memory (MB) across any running process with 'ollama' in its name."""
    total = 0
    found = False
    for proc in psutil.process_iter(["name", "memory_info"]):
        try:
            if "ollama" in (proc.info["name"] or "").lower():
                total += proc.info["memory_info"].rss
                found = True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return round(total / (1024 * 1024), 1) if found else None


def run_once(model: str, prompt: str, temperature: float = 0.7) -> RunMetrics:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {"temperature": temperature},
    }

    start = time.perf_counter()

    first_token_time = None
    full_text = ""
    final_chunk = None

    try:
        with requests.post(
            OLLAMA_URL,
            json=payload,
            stream=True,
            timeout=300,
        ) as resp:

            resp.raise_for_status()

            for line in resp.iter_lines():

                if not line:
                    continue

                chunk = json.loads(line)

                if first_token_time is None and chunk.get("response"):
                    first_token_time = time.perf_counter()

                full_text += chunk.get("response", "")

                if chunk.get("done"):
                    final_chunk = chunk

    except Exception as e:
        return RunMetrics(
            model=model,
            prompt=prompt,
            response_text="",

            ttft_seconds=0,
            total_duration_seconds=0,

            load_duration_seconds=0,
            prompt_eval_duration_seconds=0,
            generation_duration_seconds=0,

            prompt_tokens_per_second=0,
            generation_tokens_per_second=0,

            prompt_tokens=0,
            completion_tokens=0,

            memory_mb=None,

            error=str(e),
        )

    end = time.perf_counter()

    ttft = (
        first_token_time - start
        if first_token_time
        else end - start
    )

    total_duration = end - start

    # ---------- Ollama metrics ----------

    prompt_tokens = final_chunk.get("prompt_eval_count", 0)
    completion_tokens = final_chunk.get("eval_count", 0)

    load_duration = final_chunk.get("load_duration", 0) / 1e9
    prompt_eval_duration = final_chunk.get("prompt_eval_duration", 0) / 1e9
    generation_duration = final_chunk.get("eval_duration", 0) / 1e9

    prompt_tps = (
        prompt_tokens / prompt_eval_duration
        if prompt_eval_duration > 0
        else 0
    )

    generation_tps = (
        completion_tokens / generation_duration
        if generation_duration > 0
        else 0
    )

    return RunMetrics(
        model=model,
        prompt=prompt,
        response_text=full_text,

        ttft_seconds=round(ttft, 3),
        total_duration_seconds=round(total_duration, 3),

        load_duration_seconds=round(load_duration, 3),
        prompt_eval_duration_seconds=round(prompt_eval_duration, 3),
        generation_duration_seconds=round(generation_duration, 3),

        prompt_tokens_per_second=round(prompt_tps, 2),
        generation_tokens_per_second=round(generation_tps, 2),

        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,

        memory_mb=get_ollama_memory_mb(),
    )


def print_result(r: RunMetrics, show_response=True):

    print("-" * 60)

    print(f"Model:                 {r.model}")
    print(f"Prompt:                {r.prompt}")

    if r.error:
        print(r.error)
        return

    if show_response:
        print(f"Response:              {r.response_text[:200]}")

    print()

    print(f"TTFT:                  {r.ttft_seconds:.3f} s")
    print(f"Total latency:         {r.total_duration_seconds:.3f} s")

    print()

    print(f"Load time:             {r.load_duration_seconds:.3f} s")
    print(f"Prompt eval time:      {r.prompt_eval_duration_seconds:.3f} s")
    print(f"Generation time:       {r.generation_duration_seconds:.3f} s")

    print()

    print(f"Prompt tokens:         {r.prompt_tokens}")
    print(f"Completion tokens:     {r.completion_tokens}")

    print()

    print(f"Prompt TPS:            {r.prompt_tokens_per_second:.2f}")
    print(f"Generation TPS:        {r.generation_tokens_per_second:.2f}")

    print()

    if r.memory_mb:
        print(f"CPU RAM (RSS):         {r.memory_mb:.1f} MB")

def print_summary(results: list[RunMetrics]):
    ok = [r for r in results if not r.error]
    if not ok:
        print("\nNo successful runs to summarize.")
        return
    print("\n" + "=" * 60)
    print(f"SUMMARY across {len(ok)} run(s) — model: {ok[0].model}")
    print("=" * 60)
    for label, values in [
        ("TTFT (s)", [r.ttft_seconds for r in ok]),
        ("Total duration (s)", [r.total_duration_seconds for r in ok]),
        ("Tokens/sec", [r.tokens_per_second for r in ok]),
        ("Completion tokens", [r.completion_tokens for r in ok]),
    ]:
        print(
            f"{label:<20} avg={statistics.mean(values):.2f}  "
            f"min={min(values):.2f}  max={max(values):.2f}"
        )
    mems = [r.memory_mb for r in ok if r.memory_mb is not None]
    if mems:
        print(f"{'Memory (MB)':<20} avg={statistics.mean(mems):.1f}  max={max(mems):.1f}")


def save_csv(results: list[RunMetrics], path: str):
    rows = [{"timestamp": datetime.now().isoformat(timespec="seconds"), **asdict(r)} for r in results]
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} result(s) to {path}")


def format_eta(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}m{secs:02d}s"


def main():
    parser = argparse.ArgumentParser(description="Benchmark any local Ollama model.")
    parser.add_argument("--model", required=True, help="Model name as shown by `ollama list`")
    parser.add_argument(
        "--prompt",
        action="append",
        help="A prompt to run. Repeat this flag to pass several prompts inline "
        '(e.g. --prompt "..." --prompt "..." --prompt "..."). Combines with --file if both given.',
    )
    parser.add_argument("--file", help="Path to a text file with one prompt per line (good for 15-20+ prompts)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--out", help="Optional CSV path to save results")
    parser.add_argument("--quiet", action="store_true", help="Don't print full response text")
    args = parser.parse_args()

    if not args.prompt and not args.file:
        parser.error("Provide --prompt (repeatable) and/or --file")

    prompts = []
    if args.file:
        prompts.extend(line.strip() for line in open(args.file) if line.strip())
    if args.prompt:
        prompts.extend(args.prompt)

    if not prompts:
        parser.error("No prompts found — check your --file path or --prompt values")

    print(f"Running {len(prompts)} prompt(s) against '{args.model}'...")

    results = []
    run_times = []
    for i, p in enumerate(prompts, 1):
        remaining = len(prompts) - i + 1
        eta_str = ""
        if run_times:
            avg = statistics.mean(run_times)
            eta_str = f" (ETA ~{format_eta(avg * remaining)})"
        print(f"\n[{i}/{len(prompts)}]{eta_str} Running...")

        t0 = time.perf_counter()
        r = run_once(args.model, p, temperature=args.temperature)
        run_times.append(time.perf_counter() - t0)

        print_result(r, show_response=not args.quiet)
        results.append(r)

    if len(results) > 1:
        print_summary(results)

    if args.out:
        save_csv(results, args.out)


if __name__ == "__main__":
    main()