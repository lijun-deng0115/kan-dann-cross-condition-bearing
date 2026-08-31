#!/usr/bin/env python3
"""Unified entry point for the Paderborn KAN-DANN study.

  python main.py install
  python main.py globalnorm preprocess
  python main.py globalnorm run
  python main.py globalnorm render
  python main.py legacy all --skip-test
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
REQUIREMENTS = REPO_ROOT / "requirements.txt"

PROTOCOL_DIRS = {
    "globalnorm": REPO_ROOT / "globalnorm",
    "legacy": REPO_ROOT / "legacy_per_window",
}

PROTOCOL_IDS = {
    "globalnorm": "uda_srcval_globalnorm",
    "legacy": "uda_srcval_per_window",
}

PUBLISHED_RESULTS = {
    "globalnorm": REPO_ROOT / "results" / "globalnorm",
    "legacy": REPO_ROOT / "results" / "legacy",
}

MAIN_SUITE = "main_multisplit"
PROTOCOL_COMMANDS = (
    "check-data",
    "preprocess",
    "run",
    "render",
    "tables",
    "figures",
    "test",
    "sync",
    "all",
)


def protocol_root(name: str) -> Path:
    if name not in PROTOCOL_DIRS:
        raise ValueError(f"Unknown protocol {name!r}; choose from {sorted(PROTOCOL_DIRS)}")
    root = PROTOCOL_DIRS[name]
    if not root.is_dir():
        raise FileNotFoundError(f"Protocol directory not found: {root}")
    return root


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd or REPO_ROOT, check=True)


def run_python(protocol: str, relative_script: str, args: list[str] | None = None) -> None:
    root = protocol_root(protocol)
    script = root / relative_script
    if not script.is_file():
        raise FileNotFoundError(f"Script not found: {script}")
    run_cmd([sys.executable, str(script), *(args or [])], cwd=root)


def suite_csv_paths(protocol: str) -> tuple[Path, Path]:
    protocol_id = PROTOCOL_IDS[protocol]
    suite_root = protocol_root(protocol) / "results" / protocol_id / MAIN_SUITE
    return (
        suite_root / f"all_runs_{MAIN_SUITE}.csv",
        suite_root / "tables" / f"summary_{MAIN_SUITE}.csv",
    )


def sync_published_results(protocol: str) -> None:
    all_runs_src, summary_src = suite_csv_paths(protocol)
    if not all_runs_src.is_file():
        raise FileNotFoundError(
            f"Missing run export: {all_runs_src}\n"
            f"Run `python main.py {protocol} run` first."
        )
    if not summary_src.is_file():
        raise FileNotFoundError(
            f"Missing summary export: {summary_src}\n"
            f"Run `python main.py {protocol} render` first."
        )

    out_dir = PUBLISHED_RESULTS[protocol]
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(all_runs_src, out_dir / f"all_runs_{MAIN_SUITE}.csv")
    shutil.copy2(summary_src, out_dir / f"summary_{MAIN_SUITE}.csv")
    print(f"Published results -> {out_dir}", flush=True)


def cmd_install(_args: argparse.Namespace) -> None:
    if not REQUIREMENTS.is_file():
        raise FileNotFoundError(f"Missing {REQUIREMENTS}")
    run_cmd([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
    run_cmd([sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS)])
    print("\nInstall complete. Next:", flush=True)
    print("  python main.py globalnorm check-data", flush=True)
    print("  python main.py globalnorm preprocess", flush=True)
    print("  python main.py globalnorm run", flush=True)


def cmd_check_data(protocol: str, _args: argparse.Namespace) -> None:
    run_python(protocol, "scripts/check_raw_data.py")


def cmd_preprocess(protocol: str, args: argparse.Namespace) -> None:
    extra: list[str] = []
    if args.raw:
        extra.extend(["--raw", args.raw])
    if args.out:
        extra.extend(["--out", args.out])
    run_python(protocol, "scripts/preprocess.py", extra)


def cmd_run(protocol: str, args: argparse.Namespace) -> None:
    extra: list[str] = []
    if args.methods:
        extra.extend(["--methods", *args.methods])
    if args.tasks:
        extra.extend(["--tasks", *args.tasks])
    if args.seeds:
        extra.extend(["--seeds", *[str(s) for s in args.seeds]])
    if args.split_seed is not None:
        extra.extend(["--split-seed", str(args.split_seed)])
    if args.force_train:
        extra.append("--force-train")
    run_python(protocol, "scripts/run_paderborn_8seed.py", extra)


def cmd_render(protocol: str, _args: argparse.Namespace) -> None:
    """Aggregate results and regenerate paper tables + figures."""
    run_python(protocol, "scripts/generate_tables.py")


def cmd_test(protocol: str, _args: argparse.Namespace) -> None:
    run_cmd([sys.executable, "-m", "pytest", "tests", "-q"], cwd=protocol_root(protocol))


def cmd_sync(protocol: str, _args: argparse.Namespace) -> None:
    sync_published_results(protocol)


def cmd_all(protocol: str, args: argparse.Namespace) -> None:
    if args.preprocess:
        cmd_preprocess(protocol, args)
    cmd_run(protocol, args)
    cmd_render(protocol, args)
    cmd_sync(protocol, args)
    if not args.skip_test:
        cmd_test(protocol, args)


def add_protocol_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--raw", type=str, default=None, help="raw .mat root for preprocess")
    parser.add_argument("--out", type=str, default=None, help="processed output root for preprocess")
    parser.add_argument("--methods", nargs="+", default=None, help="subset of methods for run/all")
    parser.add_argument("--tasks", nargs="+", default=None, help="subset of tasks for run/all")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="train seeds for run/all")
    parser.add_argument("--split-seed", type=int, default=None, help="fixed split seed for run/all")
    parser.add_argument("--force-train", action="store_true", help="retrain even if checkpoints exist")
    parser.add_argument("--preprocess", action="store_true", help="with all: preprocess before training")
    parser.add_argument("--skip-test", action="store_true", help="with all: skip pytest")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Paderborn KAN-DANN unified runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py install\n"
            "  python main.py globalnorm preprocess\n"
            "  python main.py globalnorm run\n"
            "  python main.py globalnorm render\n"
            "  python main.py legacy run --force-train\n"
            "  python main.py globalnorm all --skip-test\n"
        ),
    )
    sub = parser.add_subparsers(dest="action", required=True)

    p_install = sub.add_parser("install", help="install pinned dependencies from requirements.txt")
    p_install.set_defaults(_kind="install")

    for name, help_text in (
        ("globalnorm", "main manuscript protocol (source-train global z-score)"),
        ("legacy", "supplementary protocol (per-window z-score)"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument(
            "command",
            choices=PROTOCOL_COMMANDS,
            help=(
                "check-data | preprocess | run | render (tables+figures) | "
                "tables | figures | test | sync | all"
            ),
        )
        add_protocol_flags(p)
        p.set_defaults(_kind="protocol", protocol=name)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args._kind == "install":
        cmd_install(args)
        return

    protocol = args.protocol
    handlers = {
        "check-data": cmd_check_data,
        "preprocess": cmd_preprocess,
        "run": cmd_run,
        "render": cmd_render,
        "tables": cmd_render,
        "figures": cmd_render,
        "test": cmd_test,
        "sync": cmd_sync,
        "all": cmd_all,
    }
    handlers[args.command](protocol, args)


if __name__ == "__main__":
    main()
