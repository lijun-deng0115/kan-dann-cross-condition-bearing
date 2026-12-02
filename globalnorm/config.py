"""KAN-DANN cross-condition transfer on Paderborn (Scheme A)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_PROCESSED = REPO_ROOT / "data" / "processed"
RESULTS = ROOT / "results"
# Experiment outputs live under results/uda_srcval_globalnorm/
CHECKPOINTS = RESULTS / "checkpoints"
FIGURES = RESULTS / "figures"
LOGS = RESULTS / "logs"

# ---------------------------------------------------------------------------
# Experiment protocol
# ---------------------------------------------------------------------------
PROTOCOL_VERSION = "uda_srcval_globalnorm"

# ---------------------------------------------------------------------------
# Optimal 9-class set (one bearing = one class, balanced IR/OR, mix of
# artificial + real). Do NOT use 3 healthy bearings as 3 classes: K001-K006
# are the same health state and will collapse under domain shift.
# ---------------------------------------------------------------------------
CLASS_MAP = {
    "K001": 0,  # healthy (run-in reference)
    "KI01": 1,  # inner-race artificial, EDM L1
    "KI03": 2,  # inner-race artificial, engraver L1
    "KI07": 3,  # inner-race artificial, engraver L2
    "KA01": 4,  # outer-race artificial, EDM L1
    "KA03": 5,  # outer-race artificial, engraver L2
    "KA07": 6,  # outer-race artificial, drilling L1
    "KI04": 7,  # inner-race real pitting
    "KA04": 8,  # outer-race real pitting
}

CLASS_NAMES = [
    "K001(H)",
    "KI01(IR-A)",
    "KI03(IR-A)",
    "KI07(IR-A)",
    "KA01(OR-A)",
    "KA03(OR-A)",
    "KA07(OR-A)",
    "KI04(IR-R)",
    "KA04(OR-R)",
]

NUM_CLASSES = len(CLASS_MAP)

CONDITIONS = {
    "N15_M07_F10": {"id": 0, "rpm": 1500, "torque": 0.7, "force": 1000},
    "N09_M07_F10": {"id": 1, "rpm": 900, "torque": 0.7, "force": 1000},
    "N15_M01_F10": {"id": 2, "rpm": 1500, "torque": 0.1, "force": 1000},
    "N15_M07_F04": {"id": 3, "rpm": 1500, "torque": 0.7, "force": 400},
}

TASKS = {
    "A": {
        "source": "N15_M07_F10",
        "target": "N09_M07_F10",
        "shift": "speed 1500->900 rpm",
    },
    "B": {
        "source": "N15_M07_F10",
        "target": "N15_M01_F10",
        "shift": "torque 0.7->0.1 Nm",
    },
    "C": {
        "source": "N15_M07_F10",
        "target": "N15_M07_F04",
        "shift": "radial force 1000->400 N",
    },
}

# Preprocess
FS = 64000
WINDOW = 2048
HOP = 1024
SAMPLES_PER_CLASS = 1000
VIBRATION_KEYS = ("vibration_1", "vibration", "acc", "accelerometer")

# Unsupervised DA split (per class, per condition, from 1000 samples).
# Target labeled windows are held out and not used in training; selection uses source val.
N_SRC_TRAIN = 800
N_SRC_VAL = 200
N_TGT_LABELED = 100   # held-out (not used in unsupervised training)
N_TGT_TEST = 200
N_TGT_UNLABELED = 700  # domain alignment (unlabeled target)

# Train
SEED = 42
SEEDS = [42, 123, 456]
PAPER_SEEDS = [42, 123, 456, 7, 2024, 3407, 8888, 31415]
EPOCHS = 100
EARLY_STOP_PATIENCE = 15
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0
LAMBDA_SCHEDULE = "dann"  # "dann" (sigmoid) or "linear"
KAN_GRID = 5
KAN_SPLINE_ORDER = 3
KAN_GRID_HEAD = 3  # second KAN layer, as in the scheme
CORAL_WEIGHT = 1.0  # Deep CORAL alignment term

# Stability / sensitivity experiment defaults
FIXED_SPLIT_SEED = 42
STABILITY_TRAIN_SEEDS = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
]
STABILITY_METHODS = ["dann_fc", "dann_fc_ln", "dann_mlp_matched", "kan_dann"]
KAN_SENSITIVITY_GRIDS = [3, 5, 7]
KAN_SENSITIVITY_ORDERS = [2, 3, 4]
KAN_SENSITIVITY_SEEDS = [42, 123, 456]

# All registered training methods (CLI / build_model)
ALL_METHODS = [
    "source_cnn",
    "source_kan",
    "source_mlp_matched",
    "dann_fc",
    "dann_fc_ln",
    "dann_mlp_matched",
    "dann_tft",
    "cdan_concat",
    "cdan_multilinear",
    "cdan_multilinear_kan",
    "cdan_multilinear_mlp_matched",
    "deep_coral",
    "mcd",
    "kan_dann",
    "kan_no_grl",
]

KAN_METHODS = {"source_kan", "kan_dann", "kan_no_grl", "cdan_multilinear_kan"}

# Controlled 2 (classifier) x 3 (alignment) matrix used in the revision.
FACTORIAL_METHODS = [
    "source_kan",
    "source_mlp_matched",
    "kan_dann",
    "dann_mlp_matched",
    "cdan_multilinear_kan",
    "cdan_multilinear_mlp_matched",
]

METHOD_LABELS = {
    "source_kan": "Source-only KAN",
    "source_mlp_matched": "Source-only matched MLP",
    "dann_fc": "DANN (FC)",
    "dann_fc_ln": "DANN (FC + LayerNorm)",
    "dann_mlp_matched": "DANN (matched MLP)",
    "cdan_concat": "CDAN (concat)",
    "cdan_multilinear": "CDAN (multilinear)",
    "cdan_multilinear_kan": "CDAN (multilinear, KAN)",
    "cdan_multilinear_mlp_matched": "CDAN (multilinear, matched MLP)",
    "deep_coral": "Deep CORAL",
    "kan_no_grl": "KAN + domain loss, no GRL",
    "kan_dann": "KAN-DANN",
}

# Extra experiments (revision plan)
# White-noise SNR on the training-normalized input. This 3-layer 1D-CNN
# collapses below ~8 dB (see logs); the paper curve uses 8-32 dB so accuracy
# recovers toward the clean ~96% score.
SNR_LEVELS = [8, 12, 16, 20, 24, 28, 32]
COMPLEXITY_METHODS = [
    "source_kan", "dann_fc", "dann_fc_ln", "dann_mlp_matched",
    "cdan_concat", "cdan_multilinear", "deep_coral", "kan_dann",
]
NOISE_METHODS = ["dann_fc", "kan_dann"]
EXTRA_METHODS = [
    "dann_fc",
    "dann_fc_ln",
    "dann_mlp_matched",
    "source_kan",
    "kan_no_grl",
    "kan_dann",
    "cdan_concat",
    "cdan_multilinear",
    "deep_coral",
]

# Figures: 600 dpi PNG + EPS vector (IEEE Access)
FIG_DPI = 600
FIG_FORMATS = ("png", "pdf", "eps")

METHODS = [
    "source_cnn",
    "source_kan",
    "dann_fc",
    "dann_fc_ln",
    "dann_mlp_matched",
    "cdan_concat",
    "cdan_multilinear",
    "deep_coral",
    "mcd",
    "kan_dann",
]

ABLATIONS = [
    "source_kan",    # KAN without domain adaptation
    "dann_fc",       # w/o KAN
    "kan_no_grl",    # domain loss remains active; gradient reversal disabled
    "kan_dann",      # full
]
