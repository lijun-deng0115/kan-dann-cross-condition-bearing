# Main experiment (`globalnorm`)

Source-train global z-score normalization. The revision runner uses raw-record-grouped splitting and keeps its outputs separate from the historical window-random suite.

```bash
python main.py install
python main.py globalnorm preprocess
python main.py globalnorm run
python main.py globalnorm render
```

Revision smoke test and full sweeps:

```bash
python -u scripts/audit_record_splits.py
python -u scripts/run_record_grouped.py --suite main --tasks A --seeds 42 --methods source_kan
nohup python -u scripts/run_record_grouped.py --suite main > record_main.log 2>&1 &
nohup python -u scripts/run_record_grouped.py --suite factorial > record_factorial.log 2>&1 &
python -u scripts/analyze_record_grouped.py
python -u scripts/generate_revision_figures.py
```

`generate_revision_figures.py` reads the completed record-grouped CSV tables and
writes the main-results bar chart, controlled-factorial heatmap, and interaction
forest plot to `results/paper_figures/`. Every figure is exported as a 600 dpi
PNG and as a vector PDF. The heatmap uses one external shared colorbar so it
cannot overlap task panels, row labels, or cell annotations.

Re-run preprocessing first: revision runs require `record_id.npy` and `records.json` for every condition. Do not reuse old processed arrays that contain only `X.npy` and `y.npy`.

See the [repository README](../README.md). Config lives in `config.py` (required by `src/` and `scripts/`).
