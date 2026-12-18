"""Experiment runner. Everything runs locally; there are no paid calls.

    python -m research.harness.run research/configs/<name>.json             # run (resumes, uses the cache)
    python -m research.harness.run research/configs/<name>.json --estimate  # workload estimate, no model calls
    python -m research.harness.run research/configs/<name>.json --summarize # rescore saved samples

Outputs go to research/results/<name>/: samples.jsonl (every sample with its answer and token
usage), summary.json and summary.md. Model responses are cached in research/cache/ (not
versioned), so rerunning a config only computes what is missing.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

from . import aggregate as agg
from .backends import Cached, Ollama, Simulated
from .datasets import Item, load
from .methods import run_method
from .scoring import is_correct

ROOT = Path(__file__).resolve().parents[1]


def _rules(spec: list[str]) -> dict[str, Any]:
    out = {}
    for r in spec:
        if r == "first":
            out[r] = agg.rule_first
        elif r == "last":
            out[r] = agg.rule_last
        elif r.startswith("vote@"):
            out[r] = agg.rule_vote(int(r[5:]))
        elif r.startswith("stop"):  # stop<m>@<cap>
            m, cap = r[4:].split("@")
            out[r] = agg.rule_stop(int(m), int(cap))
        else:
            raise ValueError(r)
    return out


def _items(cfg: dict) -> list[Item]:
    items: list[Item] = []
    for bench, n in cfg["benchmarks"].items():
        items.extend(load(bench, n, seed=cfg.get("subset_seed", 0)))
    return items


def _backend(cfg: dict, items: list[Item], run: int, method: str):
    b = cfg["backend"]
    if b["type"] == "simulated":
        by_q = {it.question: (it.answer, it.kind) for it in items}

        def oracle(user: str):
            for q, v in by_q.items():
                if q in user:
                    return v
            return None
        return Simulated(oracle, p_correct=b.get("p_correct", 0.6), seed=run)
    if b["type"] == "ollama":
        inner = Ollama(b["model"], temperature=b.get("temperature", 0.7),
                       max_tokens=b.get("max_tokens", 2048), num_ctx=b.get("num_ctx", 4096),
                       think=b.get("think"))
        safe = b["model"].replace(":", "_").replace("/", "_")
        return Cached(inner, ROOT / "cache" / f"{safe}.jsonl", salt=f"run{run}|{method}")
    raise ValueError(b["type"])


MIN_FREE_DISK_GB = 3.0


def _pause_reason() -> str | None:
    """Why the run should not start a new job right now, or None if it can."""
    if shutil.disk_usage(ROOT).free / 1024**3 < MIN_FREE_DISK_GB:
        return f"less than {MIN_FREE_DISK_GB:.0f} GB free on disk"
    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, check=False).stdout
    except FileNotFoundError:  # not macOS
        return None
    return "on battery" if "Battery Power" in out else None


def _wait_until_safe() -> None:
    """Pause while the Mac runs on battery or the disk is nearly full."""
    paused = False
    while (reason := _pause_reason()) is not None:
        if not paused:
            print(f"  {time.strftime('%H:%M')} {reason}, pausing", file=sys.stderr, flush=True)
            paused = True
        time.sleep(60)
    if paused:
        print(f"  {time.strftime('%H:%M')} conditions ok again, resuming", file=sys.stderr, flush=True)


def execute(cfg: dict, out_dir: Path) -> None:
    items = _items(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_path = out_dir / "samples.jsonl"
    done = set()
    if samples_path.exists():
        for line in samples_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["run"], r["method"], r["item"]))
    # Jobs are interleaved item by item, so a run stopped halfway still compares the methods
    # on the same items.
    jobs = []
    for run in range(cfg.get("runs", 1)):
        backends = {m: _backend(cfg, items, run, m) for m in cfg["methods"]}
        for it in items:
            for method, k in cfg["methods"].items():
                if (run, method, it.id) not in done:
                    jobs.append((run, method, k, it, backends[method]))
    print(f"{len(jobs)} jobs to run ({len(done)} already done)", file=sys.stderr)
    write_lock = threading.Lock()
    t0, calls0 = time.time(), 0

    def job(m, it, b, k):
        _wait_until_safe()
        return run_method(m, it, b, k)

    with ThreadPoolExecutor(max_workers=cfg.get("workers", 2)) as pool, samples_path.open("a") as f:
        futs = {pool.submit(job, m, it, b, k): (run, m, it) for run, m, k, it, b in jobs}
        for n, fut in enumerate(as_completed(futs), 1):
            run, m, it = futs[fut]
            try:
                samples, error = [asdict(s) for s in fut.result()], None
            except (ConnectionError, OSError):
                raise  # infrastructure problem (e.g. Ollama down): stop, the run can be resumed
            except Exception as e:  # noqa: BLE001 (a crash inside the method counts as a failed item)
                samples, error = [], f"{type(e).__name__}: {e}"
            rec = {"run": run, "method": m, "item": it.id, "benchmark": it.benchmark,
                   "kind": it.kind, "gold": it.answer, "meta": it.meta,
                   "samples": samples, "error": error}
            with write_lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            calls0 += sum(not s["meta"].get("cached") for s in samples)
            if n % 10 == 0:
                mins = (time.time() - t0) / 60
                rate = calls0 / mins if mins else 0.0
                print(f"  {time.strftime('%H:%M')} {n}/{len(jobs)} jobs, {calls0} new calls, "
                      f"{rate:.1f} calls/min", file=sys.stderr, flush=True)


def summarize(cfg: dict, out_dir: Path) -> dict:
    recs = [json.loads(line) for line in (out_dir / "samples.jsonl").read_text().splitlines()]
    runs = sorted({r["run"] for r in recs})
    benches = list(cfg["benchmarks"]) + ["ALL"]
    table: dict[tuple, dict[str, Any]] = {}
    per_item: dict[tuple, float] = {}  # (method, rule, run, item) -> correct
    for method in cfg["methods"]:
        for rule_name, rule in _rules(cfg["rules"][method]).items():
            for bench in benches:
                accs, toks, outs, calls, lats, confs, cors, errs = [], [], [], [], [], [], [], []
                n_items = 0
                for run in runs:
                    rs = [r for r in recs if r["method"] == method and r["run"] == run
                          and (bench == "ALL" or r["benchmark"] == bench)]
                    if not rs:
                        continue
                    n_items = max(n_items, len(rs))
                    ok_run, tok, tout_sum, ncall, lat = [], 0, 0, 0, 0.0
                    for r in rs:
                        answers = [s["answer"] for s in r["samples"]]
                        pred, used = rule(answers, r["kind"])
                        ok = is_correct(pred, r["gold"], r["kind"])
                        ok_run.append(ok)
                        per_item[(method, rule_name, run, r["item"])] = float(ok)
                        used_s = r["samples"][:used]
                        tin = sum(s["meta"]["tokens_in"] for s in used_s)
                        tout = sum(s["meta"]["tokens_out"] for s in used_s)
                        tok += tin + tout
                        tout_sum += tout
                        ncall += len(used_s)
                        lat += sum(s["meta"]["latency_s"] for s in used_s)
                        if rule_name.startswith(("vote", "stop")) and used > 1:
                            confs.append(agg.vote(answers[:used], r["kind"])[1])
                            cors.append(ok)
                    accs.append(sum(ok_run) / len(ok_run))
                    errs.append(sum(bool(r.get("error")) for r in rs) / len(rs))
                    toks.append(tok / len(rs))
                    outs.append(tout_sum / len(rs))
                    calls.append(ncall / len(rs))
                    lats.append(lat / len(rs))
                if not accs:
                    continue
                mu, sd = agg.mean_std(accs)
                table[(method, rule_name, bench)] = {
                    "acc_mean": mu, "acc_std": sd, "runs": len(accs), "n_items": n_items,
                    "calls_per_item": agg.mean_std(calls)[0],
                    "tokens_per_item": agg.mean_std(toks)[0],
                    "output_tokens_per_item": agg.mean_std(outs)[0],
                    "latency_per_item_s": agg.mean_std(lats)[0],
                    "ece_vote_share": agg.ece(confs, cors) if confs else None,
                    "crash_rate": agg.mean_std(errs)[0],
                }
    comps = {}
    ref = tuple(cfg.get("reference", ["cot", "first"]))
    items_all = sorted({r["item"] for r in recs})
    for (method, rule_name, bench) in table:
        if bench != "ALL" or (method, rule_name) == ref:
            continue
        # Average each item over runs first: runs of the same item are not independent.
        a, b = [], []
        for item in items_all:
            both = [run for run in runs if (method, rule_name, run, item) in per_item
                    and (*ref, run, item) in per_item]
            if both:
                a.append(sum(per_item[(method, rule_name, run, item)] for run in both) / len(both))
                b.append(sum(per_item[(*ref, run, item)] for run in both) / len(both))
        if a:
            d, lo, hi = agg.paired_bootstrap(a, b)
            comps[f"{method}/{rule_name} - {ref[0]}/{ref[1]}"] = {"delta": d, "ci95": [lo, hi], "n": len(a)}
    summary = {"config": cfg, "results": {"|".join(k): v for k, v in table.items()},
               "paired_vs_reference": comps}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = ["| method | rule | benchmark | n | accuracy % (mean ± sd over runs) | calls/item | tokens/item | output tokens/item | seconds/item | ECE | crash % |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (method, rule_name, bench), v in sorted(table.items(), key=lambda x: (x[0][2] != "ALL", x[0][2], x[0][0], x[0][1])):
        e = f"{v['ece_vote_share']:.3f}" if v["ece_vote_share"] is not None else ""
        lines.append(f"| {method} | {rule_name} | {bench} | {v['n_items']} | {100 * v['acc_mean']:.1f} ± {100 * v['acc_std']:.1f}"
                     f" | {v['calls_per_item']:.2f} | {v['tokens_per_item']:.0f} | {v['output_tokens_per_item']:.0f}"
                     f" | {v['latency_per_item_s']:.1f} | {e} | {100 * v['crash_rate']:.0f} |")
    lines += ["", ("Paired difference vs reference, accuracy points, 95% bootstrap CI over items "
                   "(each item averaged over runs):"), ""]
    for name, c in comps.items():
        lines.append(f"- {name}: {100 * c['delta']:+.1f} [{100 * c['ci95'][0]:+.1f}, {100 * c['ci95'][1]:+.1f}] (n={c['n']})")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    return summary


def estimate(cfg: dict) -> dict:
    """Count calls and prompt tokens with the simulated backend, then turn the assumed output
    tokens per call and the measured local throughput into an expected wall-clock time."""
    sim_cfg = {**cfg, "backend": {"type": "simulated"}}
    items = _items(cfg)
    out_tok = cfg["assumed_output_tokens_per_call"]
    tps = cfg["measured_output_tokens_per_s"]
    prefill_tps = cfg.get("measured_prompt_tokens_per_s", 1000)
    per_method, total_s = {}, 0.0
    for method, k in cfg["methods"].items():
        calls = tin = 0
        for run in range(cfg.get("runs", 1)):
            b = _backend(sim_cfg, items, run, method)
            for it in items:
                for s in run_method(method, it, b, k):
                    calls += 1
                    tin += s.meta["tokens_in"]
        o = out_tok.get(method, out_tok["default"])
        secs = calls * o / tps + tin / prefill_tps
        per_method[method] = {"calls": calls, "tokens_in": tin, "tokens_out": calls * o,
                              "hours": round(secs / 3600, 2)}
        total_s += secs
    return {"per_method": per_method, "total_hours": round(total_s / 3600, 2),
            "note": "single stream; parallel requests can shorten this"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--estimate", action="store_true")
    g.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out_dir = ROOT / "results" / cfg["name"]
    if args.estimate:
        print(json.dumps(estimate(cfg), indent=2))
        return
    if not args.summarize:
        execute(cfg, out_dir)
    summarize(cfg, out_dir)
    print((out_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()
