# Controlled KAN/MLP Study for Domain-Adversarial Bearing Fault Diagnosis

Companion code for:

> **A Controlled Study of KAN and MLP Classifier Heads for Domain-Adversarial Bearing Fault Diagnosis**
> Lijun Deng, Kaiwen Deng, and Shifeng Wang

**Affiliations:** Hunan Industry Polytechnic, Changsha, China; Southwest University, Chongqing, China
**Corresponding author:** Kaiwen Deng — [kaiwen-deng0727@outlook.com](mailto:kaiwen-deng0727@outlook.com)

This repository implements a controlled unsupervised domain adaptation (UDA) study on the [Paderborn bearing dataset (KAt)](https://groups.uni-paderborn.de/kat/BearingDataCenter/). The revision protocol uses **raw-measurement-record-grouped splitting**: overlapping windows from one `.mat` record can never cross training, validation, or test subsets.

| Role | Directory | Normalization | Paper |
| --- | --- | --- | --- |
| Main experiment | `globalnorm/` | source-train global z-score | Manuscript |
| Supplementary analysis | `legacy_per_window/` | per-window z-score | Supplementary Material |

Both protocols share `data/` and are reported separately. Do **not** pool their results.

---

## Repository layout

```
.
├── main.py                 # install / run / render entry point
├── requirements.txt        # pinned dependencies
├── data/                   # shared raw .mat + processed .npy (not in git)
├── globalnorm/             # main experiment code + config.py
├── legacy_per_window/      # supplementary experiment code + config.py
├── results/
│   ├── record_grouped_main/       # primary 216-run revision results
│   ├── record_grouped_factorial/  # 72-run controlled factorial additions
│   ├── record_grouped_analysis/   # interaction and split-sensitivity tables
│   ├── globalnorm/                # historical window-random summaries
│   └── legacy/                    # supplementary historical summaries
├── metadata/
├── LICENSE                 # MIT (code only)
└── README.md
```

Each protocol folder keeps its own `config.py` (protocol ID, paths, hyper-parameters). There is a single root `requirements.txt`.

---

## Quick start

**Python 3.10+** recommended.

```bash
python -m venv .venv

# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

python main.py install
```

`install` runs `pip install -r requirements.txt` with pinned versions. The default PyPI torch wheel is CPU; for GPU training, install the matching **torch==2.10.0** CUDA build from https://pytorch.org afterward.

### 1. Data

Download authorized Paderborn `.mat` files from the [KAt Bearing Data Center](https://groups.uni-paderborn.de/kat/BearingDataCenter/) (**CC BY-NC 4.0**) into:

```
data/raw/<bearing>/*.mat
```

See [`data/README.md`](data/README.md).

### 2. Preprocess once (shared)

```bash
python main.py globalnorm check-data
python main.py globalnorm preprocess
```

Writes `data/processed/<condition>/{X.npy,y.npy,bearing_id.npy,record_id.npy,records.json}` for all four conditions. Sampling is without replacement. The `record_id.npy` and manifest files are mandatory for the revision experiments.

### 3. Revision experiments (record-grouped)

Audit all 24 task/seed splits without training, then run one inexpensive pipeline check:

```bash
cd globalnorm
python -u scripts/audit_record_splits.py
python -u scripts/run_record_grouped.py --suite main --tasks A --seeds 42 --methods source_kan
```

Only after that command completes and its JSON contains `record_overlap_detected: false`, run the full sweeps:

```bash
# Nine reported methods: 9 methods x 3 tasks x 8 seeds = 216 runs
nohup python -u scripts/run_record_grouped.py --suite main > record_main.log 2>&1 &

# Three missing cells needed to complete the controlled 2 x 3 matrix = 72 runs
nohup python -u scripts/run_record_grouped.py --suite factorial > record_factorial.log 2>&1 &

# After both sweeps finish: paired interaction and split-sensitivity tables
python -u scripts/analyze_record_grouped.py
```

Monitor without starting another process:

```bash
tail -f record_main.log
find results/uda_srcval_globalnorm/record_grouped_main/logs -name '*.json' ! -name 'train_norm*' | wc -l
```

Outputs are isolated from the historical window-random results:

```
globalnorm/results/uda_srcval_globalnorm/record_grouped_main/
globalnorm/results/uda_srcval_globalnorm/record_grouped_factorial/
```

Every completed run writes aggregate metrics, a confusion-matrix CSV, a per-class recall CSV, split-record counts, and explicit target-test audit fields.

### 4. Historical window-random sensitivity commands

**Historical global-normalization suite:**

```bash
python main.py globalnorm run
python main.py globalnorm render
python main.py globalnorm sync
```

**Supplementary sensitivity analysis:**

```bash
python main.py legacy run
python main.py legacy render
python main.py legacy sync
```

**One-shot pipeline** (train → tables/figures → sync → test):

```bash
python main.py globalnorm all --skip-test
python main.py legacy all --skip-test
```

---

## Commands

| Command | Description |
| --- | --- |
| `python main.py install` | Install pinned dependencies |
| `python main.py <p> check-data` | Scan raw `.mat` coverage |
| `python main.py <p> preprocess` | Build shared `data/processed/` |
| `python main.py <p> run` | 8-seed main multisplit sweep (216 runs) |
| `python main.py <p> render` | Aggregate results; regenerate tables **and** figures |
| `python main.py <p> tables` | Alias of `render` |
| `python main.py <p> figures` | Alias of `render` |
| `python main.py <p> sync` | Copy CSVs to `results/<p>/` |
| `python main.py <p> test` | Run protocol unit tests |
| `python main.py <p> all` | run → render → sync → test |

`<p>` is `globalnorm` or `legacy`.

Useful flags for `run` / `all`: `--methods`, `--tasks`, `--seeds`, `--split-seed`, `--force-train`, `--preprocess`, `--skip-test`.

---

## Experiment design (paper-aligned)

### Transfer tasks

| Task | Source | Target | Shift |
| --- | --- | --- | --- |
| A | `N15_M07_F10` | `N09_M07_F10` | Speed 1500 → 900 rpm |
| B | `N15_M07_F10` | `N15_M01_F10` | Torque 0.7 → 0.1 N·m |
| C | `N15_M07_F10` | `N15_M07_F04` | Radial force 1000 → 400 N |

### Nine compared methods

| Code | Paper label |
| --- | --- |
| `source_kan` | Source-only KAN |
| `dann_fc` | DANN-FC |
| `dann_fc_ln` | DANN-FC-LN |
| `dann_mlp_matched` | Matched MLP-DANN |
| `cdan_concat` | CDAN-concat |
| `cdan_multilinear` | CDAN-multilinear |
| `deep_coral` | Deep CORAL |
| `kan_no_grl` | KAN + domain loss, no GRL |
| `kan_dann` | **KAN-DANN** |

Seeds: `7, 42, 123, 456, 2024, 3407, 8888, 31415` (9 × 3 × 8 = **216** runs per protocol). Checkpoint selection uses **source-validation accuracy** only; the target test set is evaluated once afterward.

### Validity boundaries

The revision results are **record-grouped cross-operating-condition transfer**. They are not unseen-bearing or unseen-machine generalization because bearing identity defines the nine classes. Historical window-random results remain available only for split-sensitivity analysis. The statistical unit for seed-level inference is `n=8`, not the number of overlapping windows. Full numerical reproduction requires authorized Paderborn data access.

### Controlled interaction matrix

The factorial analysis uses the same CNN feature extractor and compares KAN with a parameter-matched MLP under source-only, DANN, and multilinear CDAN alignment. The added methods are `source_mlp_matched`, `cdan_multilinear_kan`, and `cdan_multilinear_mlp_matched`. The interaction is evaluated as `(KAN-aligned - KAN-source) - (MLP-aligned - MLP-source)` using paired seeds.

### Recent external baselines

Recent external architectures must be reported separately from the shared-backbone controls. Tang et al. (Applied Sciences, 2024, DOI `10.3390/app14167254`) is not represented by a renamed in-repository model: its MTF/CWT/RP image fusion, KA-ResNet, MK-MMD, and CDAN+E pipeline would require a faithful independent implementation. No placeholder result or simplified surrogate is produced by this repository.

---

## Machine-readable results

The primary evidence for the revised manuscript is:

```
results/record_grouped_main/all_runs_record_grouped_main.csv
results/record_grouped_main/tables/summary_record_grouped_main.csv
results/record_grouped_factorial/all_runs_record_grouped_factorial.csv
results/record_grouped_factorial/tables/summary_record_grouped_factorial.csv
results/record_grouped_analysis/interaction_effects.csv
results/record_grouped_analysis/split_sensitivity.csv
```

The primary suite contains 216 completed runs. The factorial additions contain
72 completed runs. Per-run JSON audit records, per-class recall CSV files, and
confusion-matrix CSV files are included.

Each primary run records the split strategy and target-test audit information,
including `record_overlap_detected: false`, `target_test_evaluations: 1`,
`target_test_used_for_selection: false`, and source-validation checkpoint
selection.

The files under `results/globalnorm/` and `results/legacy/` are retained only
as historical window-random sensitivity artifacts. They are not the primary
results of the revised manuscript and must not be pooled with the
record-grouped results.

Raw Paderborn data, processed NPY arrays, model checkpoints, caches, binary
archives, and plain-text training logs are excluded from git.

---

## Citation

```bibtex
@article{deng2026kandann,
  title   = {A Controlled Study of KAN and MLP Classifier Heads for Domain-Adversarial Bearing Fault Diagnosis},
  author  = {Deng, Lijun and Deng, Kaiwen and Wang, Shifeng},
  journal = {IEEE Access},
  year    = {2026},
  note    = {under review}
}
```

## Licence

Code: [MIT](LICENSE). Paderborn data retain the original provider terms (Lessmeier et al., PHM Europe 2016, [doi:10.36001/phme.2016.v3i1.1577](https://doi.org/10.36001/phme.2016.v3i1.1577)).
