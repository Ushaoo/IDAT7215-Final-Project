"""Run the comparison and report workflows from the packaged source folder."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / "01_Original_Experiment"
EXTENSION = ROOT / "02_Grouped_Experiment"
SAVED = EXTENSION / "grouped" / "results"
MODELS = ("mobilenet_v3_small", "mobilenet_v2", "resnet50", "vgg16")


def run(*args):
    env = os.environ.copy()
    search = [str(ORIGINAL), str(EXTENSION)]
    if env.get("PYTHONPATH"):
        search.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(search)
    subprocess.run([sys.executable, *map(str, args)], cwd=ORIGINAL, env=env, check=True)


def original_review(out):
    records = ORIGINAL / "m8" / "results"
    run(
        "m8/blind_review/stats_blind_review.py",
        "--sheets-dir",
        records,
        "--mapping",
        records / "blind_key.csv",
        "--out-dir",
        out,
    )


def grouped_figures(out, results):
    run("-m", "grouped.report_figures", "--output", out, "--results", results)


def grouped_train(data, cache, out, device):
    for arg in ("smis_source.zip", "kaggle_source.zip"):
        if not (data / arg).is_file():
            raise FileNotFoundError(data / arg)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use a new output directory: {out}")
    run("-m", "grouped.prepare", data, cache, out)
    run("-m", "grouped.features", data, cache, "--device", device)
    run("-m", "grouped.train", cache, out, *MODELS)
    run("-m", "grouped.reference", cache, out)
    run("-m", "grouped.summarize", out)
    run("-m", "grouped.diagnostics", data, cache, out, "--device", device)
    run("-m", "grouped.check_results", out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    modes.add_parser("original-review").add_argument("output", type=Path)
    figures = modes.add_parser("grouped-figures")
    figures.add_argument("output", type=Path)
    figures.add_argument("--results", type=Path, default=SAVED)
    modes.add_parser("verify-grouped")
    full = modes.add_parser("grouped-train")
    for key in ("data", "cache", "output"):
        full.add_argument(key, type=Path)
    full.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = p.parse_args()
    if args.mode == "verify-grouped":
        run("-m", "grouped.check_results", SAVED, "--verify-only")
    elif args.mode == "original-review":
        original_review(args.output.resolve())
    elif args.mode == "grouped-figures":
        grouped_figures(args.output.resolve(), args.results.resolve())
    else:
        grouped_train(
            args.data.resolve(),
            args.cache.resolve(),
            args.output.resolve(),
            args.device,
        )


if __name__ == "__main__":
    main()
