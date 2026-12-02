"""Protocol automated tests (run on Aliyun; uses tiny synthetic splits)."""

from __future__ import annotations

import json
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config as C
from src.dataset import apply_train_global_norm, build_dataloaders, compute_split_indices
from src.models import build_model, count_params, kan_dann_param_count, matched_mlp_param_info
from src.models.networks import coral_loss, grl
from src.protocol import PROTOCOL_VERSION, RunConfig, metadata_matches, should_skip_run, split_counts
from src.train import _dann_step, _forever, _maybe_update_best, train_coral, train_dann

RESULTS_ROOT = C.RESULTS
_BEFORE_SNAPSHOT: frozenset[str] | None = None


def _file_snapshot(root: Path) -> frozenset[str]:
    if not root.exists():
        return frozenset()
    return frozenset(str(p.relative_to(root)).replace("\\", "/") for p in root.rglob("*") if p.is_file())


def _capture_results_before() -> None:
    global _BEFORE_SNAPSHOT
    _BEFORE_SNAPSHOT = _file_snapshot(RESULTS_ROOT)


def setup_module() -> None:
    """Capture the results tree before pytest executes this module."""
    _capture_results_before()


@contextmanager
def _patched_results(tmp: Path):
    def _root(version=None):
        return tmp / (version or PROTOCOL_VERSION)

    with patch("src.protocol.protocol_root", _root):
        yield tmp


@contextmanager
def _tiny_split():
    """Shrink per-class counts so synthetic tests finish in seconds."""
    old = (C.N_SRC_TRAIN, C.N_SRC_VAL, C.N_TGT_LABELED, C.N_TGT_UNLABELED, C.N_TGT_TEST, C.BATCH_SIZE)
    C.N_SRC_TRAIN, C.N_SRC_VAL = 32, 8
    C.N_TGT_LABELED, C.N_TGT_UNLABELED, C.N_TGT_TEST = 8, 16, 8
    C.BATCH_SIZE = 8
    try:
        yield
    finally:
        (C.N_SRC_TRAIN, C.N_SRC_VAL, C.N_TGT_LABELED, C.N_TGT_UNLABELED, C.N_TGT_TEST, C.BATCH_SIZE) = old


def _make_synthetic_processed(tmp: Path, n_per_class: int = 80):
    for cond in C.CONDITIONS:
        d = tmp / cond
        d.mkdir(parents=True, exist_ok=True)
        xs, ys, records = [], [], []
        for label in range(C.NUM_CLASSES):
            xs.append(np.random.randn(n_per_class, 1, C.WINDOW).astype(np.float32))
            ys.append(np.full(n_per_class, label, dtype=np.int64))
            records.append(np.asarray([
                f"{cond}/class{label}/record{i // 8}" for i in range(n_per_class)
            ]))
        X = np.concatenate(xs)
        y = np.concatenate(ys)
        record_id = np.concatenate(records)
        perm = np.random.default_rng(0).permutation(len(X))
        np.save(d / "X.npy", X[perm])
        np.save(d / "y.npy", y[perm])
        np.save(d / "record_id.npy", record_id[perm])


def _row(
    suite: str,
    family: str,
    train_seed: int,
    split_seed: int = 42,
    kan_grid: int = 5,
    kan_order: int = 3,
    kan_grid_head: int = C.KAN_GRID_HEAD,
    acc: float = 0.9,
    method: str = "kan_dann",
    coral_weight: float = C.CORAL_WEIGHT,
):
    cfg = RunConfig(
        method=method, task="A", split_seed=split_seed, train_seed=train_seed,
        experiment_suite=suite, experiment_family=family, kan_grid=kan_grid,
        kan_order=kan_order, kan_grid_head=kan_grid_head, coral_weight=coral_weight,
    )
    expected = split_counts()
    actual = {
        "actual_n_source_train": expected["n_src_train_total"],
        "actual_n_source_val": expected["n_src_val_total"],
        "actual_n_target_labeled": expected["n_tgt_labeled_total"],
        "actual_n_target_unlabeled": expected["n_tgt_unlabeled_total"],
        "actual_n_target_test": expected["n_tgt_test_total"],
        "actual_per_class_counts": {},
    }
    return {
        **cfg.expected_metadata(),
        "method": method,
        "task": "A",
        "dataset": "paderborn",
        "split_seed": split_seed,
        "train_seed": train_seed,
        "experiment_suite": suite,
        "experiment_family": family,
        "protocol_version": PROTOCOL_VERSION,
        "kan_grid": kan_grid,
        "kan_order": kan_order,
        "kan_grid_head": kan_grid_head,
        "target_acc": acc,
        "target_f1": 0.85,
        "target_precision": 0.86,
        "target_recall": 0.84,
        "source_val_acc": 0.88,
        "best_epoch": 2,
        "parameter_count": 100,
        "actual_split_counts": actual,
        "completed": True,
    }


def _write_valid_skip_artifacts(cfg: RunConfig, ckpt: Path, logj: Path) -> None:
    metadata = cfg.expected_metadata()
    torch.save({**metadata, "state_dict": {}, "metrics": {}}, ckpt)
    logj.write_text(json.dumps({**metadata, "completed": True}), encoding="utf-8")


def test_forever_reiterates_dataloader():
    from torch.utils.data import DataLoader, TensorDataset

    ds = TensorDataset(torch.arange(10), torch.zeros(10))
    loader = DataLoader(ds, batch_size=3, shuffle=True)
    it = _forever(loader)
    assert len([next(it)[0].tolist() for _ in range(4)]) == 4


def test_split_seed_stable_across_train_seeds():
    with _tiny_split(), tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        _make_synthetic_processed(tmp)
        a = compute_split_indices("A", 42, tmp)
        b = compute_split_indices("A", 42, tmp)
        c = compute_split_indices("A", 99, tmp)
        assert a == b and a != c


def test_same_split_indices_all_methods():
    with _tiny_split(), tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        logs = tmp / "logs"
        _make_synthetic_processed(tmp)
        l1 = build_dataloaders("A", split_seed=42, train_seed=1, processed_root=tmp, logs_dir=logs)
        l2 = build_dataloaders("A", split_seed=42, train_seed=999, processed_root=tmp, logs_dir=logs)
        assert l1.split_indices == l2.split_indices


def test_record_grouped_split_has_no_record_overlap():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        _make_synthetic_processed(tmp)
        splits = compute_split_indices("A", 42, tmp, split_strategy="record_grouped")
        assert splits["split_audit"]["record_overlap_detected"] is False
        src = np.load(tmp / C.TASKS["A"]["source"] / "record_id.npy")
        tgt = np.load(tmp / C.TASKS["A"]["target"] / "record_id.npy")
        s_tr = set(src[splits["source_train_idx"]].tolist())
        s_va = set(src[splits["source_val_idx"]].tolist())
        assert not (s_tr & s_va)
        target_sets = [
            set(tgt[splits[key]].tolist())
            for key in ("target_labeled_idx", "target_unlabeled_idx", "target_test_idx")
        ]
        assert not (target_sets[0] & target_sets[1])
        assert not (target_sets[0] & target_sets[2])
        assert not (target_sets[1] & target_sets[2])


def test_record_grouped_split_requires_record_metadata():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        _make_synthetic_processed(tmp)
        (tmp / C.TASKS["A"]["source"] / "record_id.npy").unlink()
        try:
            compute_split_indices("A", 42, tmp, split_strategy="record_grouped")
        except FileNotFoundError as exc:
            assert "record_id.npy" in str(exc)
        else:
            raise AssertionError("missing record metadata must be rejected")


def test_factorial_models_build_with_expected_heads():
    for method in (
        "source_mlp_matched", "cdan_multilinear_kan", "cdan_multilinear_mlp_matched"
    ):
        model = build_model(method, C.NUM_CLASSES)
        assert count_params(model) > 0


def test_dann_step_no_target_labeled():
    device = torch.device("cpu")
    with _tiny_split(), tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        _make_synthetic_processed(tmp)
        model = build_model("kan_dann", C.NUM_CLASSES)
        loaders = build_dataloaders(
            "A", split_seed=42, train_seed=42, processed_root=tmp, logs_dir=tmp / "logs"
        )
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_m = __import__("src.utils", fromlist=["AverageMeter"]).AverageMeter()
        _dann_step(model, loaders, device, 1, 0.5, opt, loss_m)
        assert loss_m.count > 0


def test_checkpoint_selection_src_val_only():
    model = build_model("source_kan", C.NUM_CLASSES)
    best = {"score": -1.0}
    best, _ = _maybe_update_best(best, {"epoch": 1, "src_val_acc": 0.5, "loss": 0.0, "alpha": 0.0}, model)
    best, _ = _maybe_update_best(best, {"epoch": 2, "src_val_acc": 0.9, "loss": 0.0, "alpha": 0.0}, model)
    assert best["epoch"] == 2


def test_target_test_evaluated_once():
    calls = {"n": 0}

    def counted(model, loaders, device, mcd=False):
        calls["n"] += 1
        return {"accuracy": 0.5, "precision": 0.5, "recall": 0.5, "f1": 0.5}

    with patch("src.train._eval_target_test", counted):
        device = torch.device("cpu")
        with _tiny_split(), tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            _make_synthetic_processed(tmp)
            model = build_model("source_kan", C.NUM_CLASSES)
            loaders = build_dataloaders(
                "A", split_seed=42, train_seed=42, processed_root=tmp, logs_dir=tmp / "logs"
            )
            from src.train import train_source_only

            train_source_only(model, loaders, device, epochs=2, lr=1e-3)
            assert calls["n"] == 1


def test_load_target_test_matches_build_dataloaders():
    with _tiny_split(), tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        _make_synthetic_processed(tmp)
        loaders = build_dataloaders(
            "A", split_seed=42, train_seed=7, processed_root=tmp, logs_dir=tmp / "logs"
        )
        from src.dataset import load_target_test_raw

        X_te, y_te = load_target_test_raw("A", split_seed=42, processed_root=tmp)
        ds = loaders.target_test.dataset
        assert len(X_te) == len(ds)
        assert np.array_equal(y_te, ds.y.numpy())


def test_source_train_global_norm_is_applied_to_every_split():
    with _tiny_split(), tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        _make_synthetic_processed(tmp)
        loaders = build_dataloaders(
            "A", split_seed=42, train_seed=7, processed_root=tmp, logs_dir=tmp / "logs"
        )
        indices = loaders.split_indices
        src_name = C.TASKS["A"]["source"]
        tgt_name = C.TASKS["A"]["target"]
        X_s = np.load(tmp / src_name / "X.npy")
        X_t = np.load(tmp / tgt_name / "X.npy")
        s_tr = np.asarray(indices["source_train_idx"], dtype=np.int64)
        t_te = np.asarray(indices["target_test_idx"], dtype=np.int64)
        mean = float(X_s[s_tr].astype(np.float64).mean())
        std = float(X_s[s_tr].astype(np.float64).std()) + 1e-8

        expected_train = apply_train_global_norm(X_s[s_tr], mean, std)
        expected_test = apply_train_global_norm(X_t[t_te], mean, std)
        assert np.allclose(loaders.source_train.dataset.X.numpy(), expected_train)
        assert np.allclose(loaders.target_test.dataset.X.numpy(), expected_test)
        # Global normalization must not force each individual window to zero mean.
        window_means = loaders.target_test.dataset.X.numpy().mean(axis=-1)
        assert not np.allclose(window_means, 0.0, atol=1e-5)


def test_normalization_is_part_of_skip_metadata():
    cfg = RunConfig(method="kan_dann", task="A", experiment_suite="single_run")
    metadata = cfg.expected_metadata()
    assert metadata["normalization"] == "source_train_global_zscore"
    legacy = dict(metadata)
    del legacy["normalization"]
    assert not metadata_matches(legacy, cfg)


def test_suite_paths_example_output():
    """Document expected path isolation for identical method/task/split/train configs."""
    base = dict(method="kan_dann", task="A", split_seed=42, train_seed=42)
    cfgs = {
        "main_multisplit": RunConfig(**base, experiment_suite="main_multisplit", experiment_family="multi_split"),
        "fixed_split_stability": RunConfig(
            **base, experiment_suite="fixed_split_stability", experiment_family="fixed_split"
        ),
        "kan_sensitivity": RunConfig(
            **base,
            experiment_suite="kan_sensitivity",
            experiment_family="fixed_split",
            kan_grid=5,
            kan_order=3,
        ),
    }
    paths = {name: cfg.paths()[0] for name, cfg in cfgs.items()}
    assert paths["main_multisplit"] != paths["fixed_split_stability"]
    assert paths["main_multisplit"] != paths["kan_sensitivity"]
    assert "main_multisplit/checkpoints/main_multisplit__" in str(paths["main_multisplit"]).replace("\\", "/")
    assert "fixed_split_stability/checkpoints/fixed_split_stability__" in str(paths["fixed_split_stability"]).replace(
        "\\", "/"
    )
    assert "kan_sensitivity/checkpoints/kan_sensitivity__" in str(paths["kan_sensitivity"]).replace("\\", "/")


def test_suite_no_overwrite_on_disk():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        with _patched_results(tmp):
            base = dict(method="kan_dann", task="A", split_seed=42, train_seed=42)
            cfgs = [
                RunConfig(**base, experiment_suite="main_multisplit", experiment_family="multi_split"),
                RunConfig(**base, experiment_suite="fixed_split_stability", experiment_family="fixed_split"),
                RunConfig(
                    **base,
                    experiment_suite="kan_sensitivity",
                    experiment_family="fixed_split",
                    kan_grid=5,
                    kan_order=3,
                ),
            ]
            for cfg in cfgs:
                ckpt, logj, csvp = cfg.paths()
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                logj.parent.mkdir(parents=True, exist_ok=True)
                ckpt.write_bytes(b"ckpt")
                logj.write_text(json.dumps(cfg.expected_metadata()), encoding="utf-8")
                csvp.write_text("epoch\n", encoding="utf-8")
            assert all(c.paths()[0].exists() for c in cfgs)


def test_skip_not_cross_suite():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        main_cfg = RunConfig(
            method="kan_dann",
            task="A",
            split_seed=42,
            train_seed=42,
            experiment_suite="main_multisplit",
            experiment_family="multi_split",
        )
        stab_cfg = RunConfig(
            method="kan_dann",
            task="A",
            split_seed=42,
            train_seed=42,
            experiment_suite="fixed_split_stability",
            experiment_family="fixed_split",
        )
        ckpt = td / "m.pt"
        logj = td / "m.json"
        _write_valid_skip_artifacts(main_cfg, ckpt, logj)
        assert should_skip_run(logj, main_cfg, ckpt, force=False)
        assert not should_skip_run(logj, stab_cfg, ckpt, force=False)


def test_skip_rejects_missing_experiment_suite():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        cfg = RunConfig(
            method="kan_dann",
            task="A",
            split_seed=42,
            train_seed=7,
            experiment_suite="main_multisplit",
        )
        ckpt = td / "m.pt"
        logj = td / "m.json"
        torch.save({**cfg.expected_metadata(), "state_dict": {}, "metrics": {}}, ckpt)
        bad = cfg.expected_metadata()
        del bad["experiment_suite"]
        bad["completed"] = True
        logj.write_text(json.dumps(bad), encoding="utf-8")
        assert not should_skip_run(logj, cfg, ckpt, force=False)


def test_aggregate_main_multisplit_n8():
    from src.results_pipeline import aggregate_multiseed_runs

    rows = [
        _row("main_multisplit", "multi_split", ts, split_seed=ts, acc=0.9 + i * 0.001)
        for i, ts in enumerate([42, 123, 456, 7, 2024, 3407, 8888, 31415])
    ]
    agg = aggregate_multiseed_runs(rows)
    assert len(agg) == 1
    assert agg[0]["n_seeds"] == 8
    assert agg[0]["experiment_suite"] == "main_multisplit"


def test_aggregate_stability_n15():
    from src.results_pipeline import aggregate_multiseed_runs

    rows = [_row("fixed_split_stability", "fixed_split", ts) for ts in range(1, 16)]
    agg = aggregate_multiseed_runs(rows)
    assert len(agg) == 1
    assert agg[0]["n_seeds"] == 15


def test_aggregate_sensitivity_default_n3():
    from src.results_pipeline import aggregate_multiseed_runs

    rows = [
        _row("kan_sensitivity", "fixed_split", ts, kan_grid=5, kan_order=3)
        for ts in [42, 123, 456]
    ]
    agg = aggregate_multiseed_runs(rows)
    assert len(agg) == 1
    assert agg[0]["n_seeds"] == 3


def test_aggregate_mixed_suites_no_cross():
    from src.results_pipeline import aggregate_multiseed_runs

    rows = []
    rows += [
        _row("main_multisplit", "multi_split", ts, split_seed=ts)
        for ts in [42, 123, 456, 7, 2024, 3407, 8888, 31415]
    ]
    rows += [_row("fixed_split_stability", "fixed_split", ts) for ts in range(1, 16)]
    rows += [
        _row("kan_sensitivity", "fixed_split", ts, kan_grid=5, kan_order=3)
        for ts in [42, 123, 456]
    ]
    agg = aggregate_multiseed_runs(rows)
    assert len(agg) == 3
    by_suite = {a["experiment_suite"]: a["n_seeds"] for a in agg}
    assert by_suite == {
        "main_multisplit": 8,
        "fixed_split_stability": 15,
        "kan_sensitivity": 3,
    }


def test_paper_loader_main_multisplit_only():
    from src.paper_figures import _load_df

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "mixed_summary.json"
        rows = [
            {
                "experiment_suite": "main_multisplit",
                "protocol_version": PROTOCOL_VERSION,
                "method": "kan_dann",
                "task": "A",
                "mean_target_acc": 0.91,
                "std_target_acc": 0.02,
                "mean_target_f1": 0.88,
                "std_target_f1": 0.02,
                "mean_target_precision": 0.87,
                "std_target_precision": 0.02,
                "mean_target_recall": 0.86,
                "std_target_recall": 0.02,
                "n_seeds": 8,
            },
            {
                "experiment_suite": "fixed_split_stability",
                "protocol_version": PROTOCOL_VERSION,
                "method": "kan_dann",
                "task": "A",
                "mean_target_acc": 0.80,
                "std_target_acc": 0.05,
                "mean_target_f1": 0.78,
                "std_target_f1": 0.05,
                "mean_target_precision": 0.77,
                "std_target_precision": 0.05,
                "mean_target_recall": 0.76,
                "std_target_recall": 0.05,
                "n_seeds": 15,
            },
        ]
        path.write_text(json.dumps(rows), encoding="utf-8")
        try:
            _load_df(path, experiment_suite="main_multisplit")
        except ValueError:
            pass
        else:
            raise AssertionError("mixed-suite paper summary was accepted")
        path.write_text(json.dumps(rows[:1]), encoding="utf-8")
        df = _load_df(path, experiment_suite="main_multisplit")
        assert len(df) == 1
        assert float(df.iloc[0]["mean_target_acc"]) == 0.91


def test_deep_coral_routes_to_train_coral():
    from src.models import is_source_only, uses_coral

    assert uses_coral("deep_coral")
    assert not is_source_only("deep_coral")

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        with _patched_results(tmp):
            with patch("src.experiment.train_coral") as coral, patch(
                "src.experiment.train_source_only"
            ) as src_only, patch("src.experiment.build_dataloaders"), patch(
                "src.experiment.build_model"
            ), patch("src.experiment.set_seed"), patch(
                "src.experiment.get_device", return_value=torch.device("cpu")
            ), patch("src.experiment.load_train_global_norm", return_value={}), patch(
                "src.experiment.atomic_save_json"
            ), patch("src.experiment.torch.save"), patch(
                "src.experiment.torch.load", return_value={"state_dict": {}, "metrics": {}}
            ), patch("src.experiment.os.replace"), patch(
                "src.experiment._param_metadata", return_value=(1, 0.0)
            ), patch(
                "src.experiment.build_summary",
                return_value={
                    "source_val_acc": 0.5,
                    "best_epoch": 1,
                    "target_acc": 0.5,
                    "target_precision": 0.5,
                    "target_recall": 0.5,
                    "target_f1": 0.5,
                    "completed": True,
                },
            ):
                coral.return_value = (
                    [],
                    {
                        "epoch": 1,
                        "state": {},
                        "metrics": {
                            "src_val_acc": 0.5,
                            "tgt_test_acc": 0.5,
                            "tgt_precision": 0.5,
                            "tgt_recall": 0.5,
                            "tgt_f1": 0.5,
                        },
                    },
                )
                from src.experiment import run_experiment

                cfg = RunConfig(
                    method="deep_coral",
                    task="A",
                    split_seed=42,
                    train_seed=42,
                    experiment_suite="short_validation",
                    experiment_family="fixed_split",
                )
                run_experiment(cfg, force_train=True)
                assert coral.called
                assert not src_only.called


def test_grl_no_double_alpha():
    x = torch.randn(4, 128, requires_grad=True)
    alpha = 0.7
    grl(x, alpha).sum().backward()
    assert torch.allclose(x.grad, -torch.ones_like(x) * alpha)


def test_cdan_multilinear_shape_and_grad():
    model = build_model("cdan_multilinear", C.NUM_CLASSES)
    x = torch.randn(4, 1, C.WINDOW)
    logits, domain, _ = model(x, alpha=0.5)
    assert logits.shape == (4, C.NUM_CLASSES)
    assert domain.shape == (4, 1)
    assert model.discriminator[0].in_features == 128 * C.NUM_CLASSES
    (domain.sum() + logits.sum()).backward()


def test_coral_loss_zero_and_backward():
    f = torch.randn(8, 32)
    assert coral_loss(f, f).item() < 1e-6
    f1 = torch.randn(8, 32, requires_grad=True)
    f2 = torch.randn(8, 32, requires_grad=True)
    coral_loss(f1, f2).backward()
    assert f1.grad is not None


def test_protocol_skip_rejects_mismatch():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        cfg = RunConfig(
            method="kan_dann",
            task="A",
            split_seed=42,
            train_seed=7,
            experiment_suite="single_run",
        )
        ckpt = td / "m.pt"
        logj = td / "m.json"
        ckpt.write_bytes(b"x")
        bad = cfg.expected_metadata()
        bad["train_seed"] = 999
        bad["completed"] = True
        logj.write_text(json.dumps(bad), encoding="utf-8")
        assert not should_skip_run(logj, cfg, ckpt, force=False)


def test_new_methods_forward():
    for method in ["dann_fc_ln", "dann_mlp_matched", "cdan_concat", "cdan_multilinear", "deep_coral"]:
        m = build_model(method, C.NUM_CLASSES)
        logits, dom, _ = m(torch.randn(2, 1, C.WINDOW), alpha=0.5)
        assert logits.shape == (2, C.NUM_CLASSES)
        if method == "deep_coral":
            assert dom is None
        else:
            assert dom is not None


def test_matched_mlp_params_within_tol():
    ref = kan_dann_param_count(C.NUM_CLASSES)
    n = count_params(build_model("dann_mlp_matched", C.NUM_CLASSES))
    assert abs(n - ref) / ref * 100 <= 5.5


def test_matched_mlp_cache_is_keyed():
    a = matched_mlp_param_info(C.NUM_CLASSES, 5, 3, 3)
    b = matched_mlp_param_info(C.NUM_CLASSES, 7, 3, 3)
    c = matched_mlp_param_info(C.NUM_CLASSES + 1, 5, 3, 3)
    assert a["cache_key"] != b["cache_key"] != c["cache_key"]
    assert matched_mlp_param_info(C.NUM_CLASSES, 5, 3, 3) == a
    assert a["param_delta_pct"] <= 5.0
    assert b["param_delta_pct"] <= 5.0


def test_fingerprint_changes_with_training_definition_not_seed():
    base = dict(method="kan_dann", task="A", experiment_suite="single_run")
    a = RunConfig(**base, split_seed=1, train_seed=1)
    b = RunConfig(**base, split_seed=2, train_seed=2)
    assert a.config_fingerprint() == b.config_fingerprint()
    for changed in (
        RunConfig(**base, lr=a.lr * 2),
        RunConfig(**base, weight_decay=a.weight_decay * 2),
        RunConfig(**base, batch_size=a.batch_size * 2),
        RunConfig(**base, patience=a.patience + 1),
        RunConfig(**base, epochs=a.epochs + 1),
        RunConfig(**base, kan_grid=a.kan_grid + 2),
    ):
        assert changed.config_fingerprint() != a.config_fingerprint()
        assert changed.paths()[0] != a.paths()[0]


def test_non_paderborn_rejected():
    try:
        RunConfig(method="kan_dann", task="A", dataset="cwru")
    except NotImplementedError:
        pass
    else:
        raise AssertionError("non-Paderborn dataset was accepted by unified runner")


def test_insufficient_class_samples_rejected():
    with _tiny_split(), tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        _make_synthetic_processed(tmp, n_per_class=39)
        try:
            compute_split_indices("A", 42, tmp)
        except ValueError as exc:
            assert "actual=39" in str(exc) and "required=40" in str(exc)
        else:
            raise AssertionError("insufficient source class was silently accepted")


def test_insufficient_target_class_samples_rejected():
    with _tiny_split(), tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        _make_synthetic_processed(tmp)
        target = tmp / C.TASKS["A"]["target"]
        X, y = np.load(target / "X.npy"), np.load(target / "y.npy")
        class_zero = np.where(y == 0)[0]
        keep = np.ones(len(y), dtype=bool)
        keep[class_zero[31:]] = False
        np.save(target / "X.npy", X[keep])
        np.save(target / "y.npy", y[keep])
        try:
            compute_split_indices("A", 42, tmp)
        except ValueError as exc:
            assert "target class=0" in str(exc) and "actual=31" in str(exc)
        else:
            raise AssertionError("insufficient target class was silently accepted")


def test_coral_weights_do_not_aggregate_together():
    from src.results_pipeline import aggregate_multiseed_runs

    rows = []
    for weight in (0.1, 1.0):
        rows.extend(
            _row(
                "kan_sensitivity", "fixed_split", seed, method="deep_coral",
                coral_weight=weight,
            )
            for seed in (42, 123, 456)
        )
    agg = aggregate_multiseed_runs(rows)
    assert len(agg) == 2
    assert sorted(x["n_seeds"] for x in agg) == [3, 3]
    assert {x["coral_weight"] for x in agg} == {0.1, 1.0}


def test_aggregate_rejects_duplicate_seed_nan_and_config_mismatch():
    from src.results_pipeline import aggregate_multiseed_runs

    row = _row("main_multisplit", "multi_split", 42, split_seed=42)
    try:
        aggregate_multiseed_runs([row, dict(row)])
    except ValueError as exc:
        assert "Duplicate train_seed" in str(exc)
    else:
        raise AssertionError("duplicate seed was accepted")

    bad = dict(row)
    bad["target_acc"] = float("nan")
    try:
        aggregate_multiseed_runs([bad])
    except ValueError as exc:
        assert "NaN/inf" in str(exc)
    else:
        raise AssertionError("NaN metric was accepted")

    other = _row("main_multisplit", "multi_split", 123, split_seed=123)
    other["learning_rate"] *= 2
    # Force the damaged record into the same fingerprint group.
    other["config_fingerprint"] = row["config_fingerprint"]
    try:
        aggregate_multiseed_runs([row, other])
    except ValueError as exc:
        assert "Inconsistent learning_rate" in str(exc)
    else:
        raise AssertionError("inconsistent training config was accepted")


def test_skip_validates_completed_checkpoint():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        cfg = RunConfig(method="kan_dann", task="A", experiment_suite="single_run")
        ckpt, logj = td / "model.pt", td / "run.json"
        _write_valid_skip_artifacts(cfg, ckpt, logj)
        assert should_skip_run(logj, cfg, ckpt, force=False)
        ckpt.write_bytes(b"broken")
        assert not should_skip_run(logj, cfg, ckpt, force=False)
        _write_valid_skip_artifacts(cfg, ckpt, logj)
        data = json.loads(logj.read_text(encoding="utf-8"))
        data["completed"] = False
        logj.write_text(json.dumps(data), encoding="utf-8")
        assert not should_skip_run(logj, cfg, ckpt, force=False)


def test_strict_paper_loader_rejects_legacy():
    from src.paper_figures import _load_df

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "legacy.json"
        path.write_text(json.dumps([{"method": "kan_dann", "task": "A"}]), encoding="utf-8")
        try:
            _load_df(path, experiment_suite="main_multisplit")
        except ValueError:
            pass
        else:
            raise AssertionError("legacy paper data was accepted")


def test_short_train_paths():
    device = torch.device("cpu")
    with _tiny_split(), tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        _make_synthetic_processed(tmp)
        loaders = build_dataloaders(
            "A", split_seed=42, train_seed=42, processed_root=tmp, logs_dir=tmp / "logs"
        )
        for method in ["dann_fc_ln", "dann_mlp_matched", "cdan_multilinear", "deep_coral", "kan_dann"]:
            model = build_model(method, C.NUM_CLASSES).to(device)
            if method == "deep_coral":
                train_coral(model, loaders, device, epochs=1, lr=1e-3, coral_weight=C.CORAL_WEIGHT)
            else:
                train_dann(model, loaders, device, epochs=1, lr=1e-3)


def test_results_dir_unchanged():
    after = _file_snapshot(RESULTS_ROOT)
    assert _BEFORE_SNAPSHOT is not None
    assert after == _BEFORE_SNAPSHOT


if __name__ == "__main__":
    _capture_results_before()
    funcs = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in funcs:
        try:
            fn()
            print(f"OK  {fn.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
    print(f"\n{len(funcs) - failed}/{len(funcs)} passed")
    raise SystemExit(1 if failed else 0)
