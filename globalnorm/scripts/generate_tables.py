#!/usr/bin/env python3
"""Generate paper CSV tables from globalnorm main_multisplit results."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.paper_figures import generate_all
from src.protocol import PROTOCOL_VERSION, protocol_figures, protocol_logs
from src.results_pipeline import pipeline_aggregate, validate_paper_suite

MAIN_SUITE = "main_multisplit"


def main() -> None:
    info = pipeline_aggregate(PROTOCOL_VERSION, experiment_suite=MAIN_SUITE)
    validate_paper_suite(info["aggregate"])
    fig_dir = protocol_figures(PROTOCOL_VERSION, MAIN_SUITE)
    summary = protocol_logs(PROTOCOL_VERSION, MAIN_SUITE) / f"summary_{MAIN_SUITE}.json"
    if not summary.exists():
        raise FileNotFoundError(f"Missing main_multisplit summary: {summary}")
    json_path = summary
    generate_all(json_path=json_path, out_dir=fig_dir, experiment_suite=MAIN_SUITE)
    print(f"Tables/figures -> {fig_dir}", flush=True)
    print(f"Raw runs: {len(info.get('raw', []))}", flush=True)


if __name__ == "__main__":
    main()
