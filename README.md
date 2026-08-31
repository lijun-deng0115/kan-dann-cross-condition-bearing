# KAN-DANN: Cross-Operating-Condition Bearing Fault Diagnosis

Companion code for:

> **KAN-Based Domain-Adversarial Transfer for Cross-Operating-Condition Bearing Fault Diagnosis**  
> Lijun Deng, Kaiwen Deng, and Shifeng Wang

**Affiliations:** Hunan Industry Polytechnic, Changsha, China; Southwest University, Chongqing, China  
**Corresponding author:** Kaiwen Deng — [kaiwen-deng0727@outlook.com](mailto:kaiwen-deng0727@outlook.com)

This repository implements a controlled unsupervised domain adaptation (UDA) study on the [Paderborn bearing dataset (KAt)](https://groups.uni-paderborn.de/kat/BearingDataCenter/). A shared 1-D CNN backbone is paired with nine classifier/alignment variants—including **KAN-DANN**—and evaluated on three operating-condition transfer tasks under a target-label-isolated protocol.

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
│   ├── globalnorm/         # published main CSV summaries
│   └── legacy/             # published supplementary CSV summaries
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

Writes `data/processed/<condition>/{X.npy,y.npy}` for all four conditions. The legacy protocol reuses the same arrays.

### 3. Run by protocol

**Main manuscript:**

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

Results are **window-level** cross-condition transfer, not machine-/bearing-/file-level or industrial deployment generalization. Full numerical reproduction requires authorized Paderborn data access.

---

## Published results

```
results/globalnorm/all_runs_main_multisplit.csv
results/globalnorm/summary_main_multisplit.csv
results/legacy/all_runs_main_multisplit.csv
results/legacy/summary_main_multisplit.csv
```

Raw data, processed NPY arrays, checkpoints, caches, and logs are excluded from git.

---

## Citation

```bibtex
@article{deng2026kandann,
  title   = {KAN-Based Domain-Adversarial Transfer for Cross-Operating-Condition Bearing Fault Diagnosis},
  author  = {Deng, Lijun and Deng, Kaiwen and Wang, Shifeng},
  journal = {IEEE Access},
  year    = {2026},
  note    = {under review}
}
```

## Licence

Code: [MIT](LICENSE). Paderborn data retain the original provider terms (Lessmeier et al., PHM Europe 2016, [doi:10.36001/phme.2016.v3i1.1577](https://doi.org/10.36001/phme.2016.v3i1.1577)).
