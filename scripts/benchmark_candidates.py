#!/usr/bin/env python3
"""Run fixed-FR3 candidate removals from identical saved, varying assemblies."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from fr_jenga.benchmark import run_benchmark


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark-pilot.json"))
    parser.add_argument("--output", type=Path, default=Path("results/benchmark-pilot"))
    parser.add_argument("--assemblies", type=int, help="Override accepted assembly count for smoke checks")
    parser.add_argument("--resume", action="store_true", help="Continue identical-source/config JSONL evidence")
    parser.add_argument("--workers", type=int, default=4, help="Isolated rollout processes (default: 4)")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.assemblies is not None:
        config["accepted_assemblies"] = args.assemblies
    summary = run_benchmark(config, args.output, resume=args.resume, workers=args.workers,
                            progress=lambda message: print(message, flush=True))
    print(f"Report: {args.output / 'report.md'}", flush=True)
    return 0 if summary["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
