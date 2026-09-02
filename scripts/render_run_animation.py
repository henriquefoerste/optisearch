#!/usr/bin/env python3
"""Render a Manim (Community Edition) animation of an optisearch evolution
run: every candidate as a colored circle labeled with its fitness, with each
generation showing crossover forming a new child from two parents, the least
fit dying off (no offspring), and immigrants entering the population.

Usage:
    python scripts/render_run_animation.py experiments/runs/tier1_mnist.jsonl
    python scripts/render_run_animation.py RUN.jsonl --start-gen 0 --max-generations 10 -q high -p

Needs `manim` installed (not a core optisearch dependency -- see
requirements-viz.txt): `pip install -r requirements-viz.txt`.

A run with many generations/large populations produces a LONG, SLOW-to-render
video (a single Manim `Text`/`Circle` mobject per candidate per generation) --
use --start-gen/--end-gen/--max-generations to animate a slice, and -q low
for a fast preview before committing to a full render.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCENE_FILE = REPO_ROOT / "optisearch" / "viz" / "scene.py"
SCENE_NAME = "EvolutionScene"

_QUALITY_FLAGS = {
    "low": "-ql",
    "medium": "-qm",
    "high": "-qh",
    "4k": "-qk",
}


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_file", type=Path, help="telemetry JSONL file, e.g. experiments/runs/tier1_mnist.jsonl")
    parser.add_argument(
        "--start-gen", type=int, default=None, help="first generation to animate (default: earliest in file)"
    )
    parser.add_argument(
        "--end-gen", type=int, default=None, help="last generation to animate, inclusive (default: latest in file)"
    )
    parser.add_argument(
        "--max-generations",
        type=int,
        default=None,
        help="animate at most this many generations starting at --start-gen (default 0); overrides --end-gen",
    )
    parser.add_argument(
        "--seconds-per-generation",
        type=float,
        default=2.5,
        help=(
            "pacing multiplier: each generation's animation duration already scales with its population size "
            "and event count (a busy 32-individual generation takes longer than a quiet one), and 2.5 is the "
            "baseline that scaling uses -- pass e.g. 1.25 to play everything twice as fast, or 5 for half speed"
        ),
    )
    parser.add_argument(
        "-q", "--quality", choices=sorted(_QUALITY_FLAGS), default="medium", help="render quality (default: medium)"
    )
    parser.add_argument(
        "-o", "--output-file", default=None, help="output filename, e.g. run.mp4 (default: derived from run_file)"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=None, help="where rendered media goes (default: experiments/animations/<stem>)"
    )
    parser.add_argument("-p", "--preview", action="store_true", help="open the video once done (passes -p to manim)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)

    if not args.run_file.exists():
        print(f"error: run file not found: {args.run_file}", file=sys.stderr)
        return 1

    start_gen = args.start_gen
    end_gen = args.end_gen
    if args.max_generations is not None:
        start_gen = start_gen if start_gen is not None else 0
        end_gen = start_gen + args.max_generations - 1

    out_dir = args.out_dir or (REPO_ROOT / "experiments" / "animations" / args.run_file.stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_file = args.output_file or f"{args.run_file.stem}.mp4"

    env = os.environ.copy()
    env["OPTISEARCH_RUN_FILE"] = str(args.run_file.resolve())
    env["OPTISEARCH_SECONDS_PER_GEN"] = str(args.seconds_per_generation)
    if start_gen is not None:
        env["OPTISEARCH_START_GEN"] = str(start_gen)
    if end_gen is not None:
        env["OPTISEARCH_END_GEN"] = str(end_gen)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)

    cmd = [
        sys.executable,
        "-m",
        "manim",
        _QUALITY_FLAGS[args.quality],
        "--media_dir",
        str(out_dir),
        "-o",
        output_file,
        str(SCENE_FILE),
        SCENE_NAME,
    ]
    if args.preview:
        cmd.append("-p")

    print(f"Animating generations [{start_gen if start_gen is not None else 'first'}, "
          f"{end_gen if end_gen is not None else 'last'}] of {args.run_file} ...")
    result = subprocess.run(cmd, cwd=REPO_ROOT, env=env)
    if result.returncode != 0:
        return result.returncode

    rendered = sorted(out_dir.rglob(output_file))
    if rendered:
        print(f"Rendered: {rendered[-1]}")
    else:
        print(f"manim exited 0 but no {output_file!r} was found under {out_dir} -- check its output above.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
