# Paderborn dataset (shared by globalnorm and legacy)

This directory is the **single default location** for Paderborn bearing data used by both protocols. Do not commit raw `.mat` files or processed `.npy` arrays to git.

| Subfolder | Contents |
| --- | --- |
| `raw/` | Official `.mat` files from the Paderborn data centre |
| `processed/` | Generated arrays plus raw-record provenance per operating condition |
| `cwru/` | Optional CWRU auxiliary benchmark (not required for the main paper sweep) |

Preprocessing is identical for the primary (`globalnorm`) and supplementary (`legacy`) protocols. Normalization differs only during training. See the [repository README](../README.md) for the full experimental design.

---

## What it is

University of Paderborn bearing damage data. This repository uses nine bearing codes mapped to nine fault classes under four operating conditions (cross-condition transfer tasks).

**Paper / licence**

- Lessmeier et al., PHM Europe 2016 — https://doi.org/10.36001/phme.2016.v3i1.1577
- Licence: **CC BY-NC 4.0** (non-commercial research only)
- Data centre: https://groups.uni-paderborn.de/kat/BearingDataCenter/

---

## Download and layout

Download the authorized official files from the data centre. Extract each bearing archive so that `.mat` files live under `raw/<bearing>/`:

```
data/raw/
├── K001/   N15_M07_F10_K001_1.mat  ...
├── KI01/
├── KA01/
└── ...
```

Check coverage (either protocol works; paths resolve to this folder):

```bash
python main.py globalnorm check-data
```

Build processed arrays once; both protocols reuse them:

```bash
python main.py globalnorm preprocess
```

Each condition folder under `processed/` must contain `X.npy`, `y.npy`, `bearing_id.npy`, `record_id.npy`, and `records.json` before running revision experiments. `record_id.npy` maps every window back to its source `.mat` measurement record. Sampling is capped per class without replacement; preprocessing never manufactures duplicate windows.

---

## Notes

- Raw data and processed arrays are **not** redistributed with this repository.
- Re-run preprocessing after updating from the historical code because old processed arrays do not contain record provenance.
- The record-grouped main protocol prevents windows from one `.mat` record from crossing subsets.
- Training outputs still live separately under `globalnorm/results/` and `legacy_per_window/results/`.
- Fill `metadata/dataset_manifest.csv` on the data host if you need file-level SHA256 records.
