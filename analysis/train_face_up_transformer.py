"""Train the face-up FT64, test whole placements, and publish a verified mobile graph."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

import train_surface_transformer as base
from prepare_face_up_dataset import CLASSES, DATA, ROOT, check, csv_write
from surface_transformer import SurfaceTransformer, preset_config
from train_surface_transformer_first_1500ms import FeatureBank
from verify_surface_2s import export_model


RUN = ROOT / "results/vibeplace/20261127-transformer-face-up-2s"
PREVIOUS = ROOT / "results/vibeplace/20261127-transformer-first-2s-v1/mobile"
EPOCHS = 7
PER_CLASS_EPOCH = 768
SEED = 20261127


def load_dataset(path):
    manifest = base.read_json(path / "manifest.json")
    check(manifest["input_seconds"] == [0, 2] and manifest["classes"] == CLASSES, "Wrong dataset")
    for file in ("index.csv", "features/tabular.npy"):
        check(base.digest(path / file) == manifest["sha256"][file], "Input checksum mismatch: " + file)
    with (path / "index.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    x = np.load(path / "features/tabular.npy", allow_pickle=False)
    y, groups, folds = (np.array([int(r[key]) for r in rows]) for key in ("class_index", "group_index", "fold"))
    source = np.array([r["source"] for r in rows])
    check(x.shape == (len(rows), 108) and len(rows) == manifest["records"]
          and x.dtype == np.float32 and np.isfinite(x).all(), "Invalid feature matrix")
    check(len({r["record_id"] for r in rows}) == len(rows)
          and len(np.unique(groups)) == manifest["placements"], "Invalid record/placement identities")
    for i, r in enumerate(rows):
        check(int(r["row_index"]) == i and r["surface"] == CLASSES[y[i]]
              and r["screen_face"] == "face_up" and r["contact_side"] == "phone_back", "Misaligned index")
    for g in np.unique(groups):
        kept = np.flatnonzero(groups == g)
        check(len(set(folds[kept])) == len(set(y[kept])) == len(set(source[kept])) == 1
              and len({rows[i]["placement_id"] for i in kept}) == 1, "Split or mislabeled placement")
    return rows, {"tabular": x, "y": y}, groups, folds, source


def training_distribution(train, x, y, groups, source, rng):
    # Equal mass to surfaces, then available sources, then physical placements. Within each placement
    # shuffle without replacement before reusing a raw measurement, including across epoch boundaries.
    plan = [[] for _ in range(EPOCHS)]
    w = np.zeros(len(x), dtype=np.float64)
    for c in range(len(CLASSES)):
        cls = train[y[train] == c]
        sources = np.unique(source[cls])
        check(len(sources) > 0 and PER_CLASS_EPOCH % len(sources) == 0, "Training class unavailable")
        budget = PER_CLASS_EPOCH // len(sources)
        for s in sources:
            src = cls[source[cls] == s]
            labels = np.unique(groups[src])
            for j, group in enumerate(labels):
                ids = src[groups[src] == group]
                w[ids] = 1. / (len(CLASSES) * len(sources) * len(labels) * len(ids))
                quotas = [budget // len(labels) + int((j - e) % len(labels) < budget % len(labels))
                          for e in range(EPOCHS)]
                need = sum(quotas)
                if len(ids) == 1:
                    deck = np.full(need, ids[0], dtype=np.int64)
                else:
                    deck = np.concatenate([rng.permutation(ids) for _ in range(math.ceil(need / len(ids)))])
                pos = 0
                for epoch, n in enumerate(quotas):
                    plan[epoch].append(deck[pos:pos+n])
                    pos += n
    plan = [np.concatenate(parts) for parts in plan]
    check(all(np.array_equal(np.bincount(y[v], minlength=7), [PER_CLASS_EPOCH] * 7) for v in plan),
          "Unbalanced epoch")
    check(np.array_equal(np.unique(np.concatenate(plan)), np.sort(train)), "Training rows lost in sampling")
    weights = w[train]
    check(np.isclose(weights.sum(), 1), "Invalid normalization weights")
    values = x[train].astype(np.float64)
    mean = weights @ values
    std = np.sqrt(weights @ ((values - mean) ** 2))
    return plan, {"tabular_mean": mean.astype(np.float32), "tabular_std": np.maximum(std, 1e-6).astype(np.float32)}


def score(y, pred, groups, classes=CLASSES):
    correct = pred == y
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    np.add.at(matrix, (y, pred), 1)
    per_class = {}
    for c in np.unique(y):
        mask = y == c
        group_acc = [float(correct[groups == g].mean()) for g in np.unique(groups[mask])]
        f1 = 2 * matrix[c, c] / (matrix[c].sum() + matrix[:, c].sum())
        per_class[classes[c]] = {"correct": int(correct[mask].sum()), "records": int(mask.sum()),
                                 "placements": len(group_acc), "placement_accuracy": float(np.mean(group_acc)),
                                 "f1": float(f1),
                                 "predicted": {classes[i]: int(n) for i, n in enumerate(matrix[c]) if n}}
    return {"records": len(y), "correct": int(correct.sum()), "accuracy": float(correct.mean()),
            "placements": len(np.unique(groups)), "class_and_placement_balanced_accuracy":
            float(np.mean([s["placement_accuracy"] for s in per_class.values()])),
            "macro_f1_present_classes": float(np.mean([s["f1"] for s in per_class.values()])),
            "per_surface": per_class, "confusion_matrix": matrix.tolist()}


def fit(name, run, signature, train, test, bank, data, group, source, seed):
    directory = run / name
    directory.mkdir(exist_ok=True)
    tg, vg = np.unique(group[train]), np.unique(group[test])
    check(not np.intersect1d(tg, vg).size, "Physical placement leaked: " + name)
    if base.verify_marker(directory, "COMPLETED.json", signature):
        cp = torch.load(directory / "model.pt", weights_only=True, map_location="cpu")
        check(cp["train_groups"] == tg.tolist() and cp["test_groups"] == vg.tolist(), "Checkpoint split mismatch")
        return np.load(directory / "test_logits.npy", allow_pickle=False)
    base.seed_everything(seed)
    rng = np.random.default_rng(seed)
    plan, norm = training_distribution(train, data["tabular"], data["y"], group, source, rng)
    bank.set_normalization(norm)
    net = SurfaceTransformer(preset_config("ft64")).to(bank.device)
    opt = torch.optim.AdamW(net.parameters(), lr=base.SETTINGS["learning_rate"], weight_decay=base.SETTINGS["weight_decay"])
    weights = np.ones(PER_CLASS_EPOCH * len(CLASSES), np.float32)
    history = []
    for e, draw in enumerate(plan, 1):
        loss = base.train_epoch(net, opt, bank, draw, weights, rng)
        history.append(loss)
        print(f"{name} epoch {e}/{EPOCHS} loss={loss:.4f}", flush=True)
    pred = np.empty((0, 7), np.float32)
    if len(test):
        with torch.inference_mode():
            net.eval()
            pred = np.vstack([net(**bank.batch(idx, net)[0]).cpu().numpy() for idx in base.chunks(test)])
        check(np.isfinite(pred).all(), "Invalid predictions")
    base.save_torch(directory / "model.pt", {"state_dict": net.state_dict(), "model_config": preset_config("ft64"),
                    "classes": CLASSES, "normalization": {k: torch.from_numpy(v) for k, v in norm.items()},
                    "input_interval_seconds": [0, 2], "required_duration_seconds": 2, "seed": seed, "epochs": EPOCHS,
                    "train_groups": tg.tolist(), "test_groups": vg.tolist(), "signature": signature})
    base.write_json(directory / "fit.json", {"train_records": len(train), "test_records": len(test),
                    "train_groups": tg.tolist(), "test_groups": vg.tolist(), "loss": history})
    np.save(directory / "test_logits.npy", pred, allow_pickle=False)
    base.marker(directory, "COMPLETED.json", signature, ["model.pt", "fit.json", "test_logits.npy"])
    return pred


def frozen_predictions(x, previous):
    package = base.read_json(previous / "model_package.json")
    path = previous / package["model"]
    check(base.digest(path) == package["sha256"] and package["classes"] == CLASSES
          and package["interval_seconds"] == [0, 2], "Wrong historical model")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    return session.run(["logits"], {"tabular": x})[0].argmax(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--previous", type=Path, default=PREVIOUS)
    parser.add_argument("--previous-data", type=Path, help="Dataset used to train the comparison model")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.enabled = False
    torch.use_deterministic_algorithms(True)
    rows, data, group, folds, source = load_dataset(args.data)
    y, x = data["y"], data["tabular"]
    new, old = source == "guided", source == "legacy"
    unseen = new.copy()
    previous_data_hash = None
    if args.previous_data:
        previous_data_hash = base.digest(args.previous_data / "manifest.json")
        previous_run = base.read_json(args.previous.parent / "run.json")
        check(previous_run["dataset_sha256"] == previous_data_hash, "Previous training dataset mismatch")
        with (args.previous_data / "index.csv").open(encoding="utf-8") as stream:
            past = list(csv.DictReader(stream))
        old_ids = {r["record_id"] for r in past}
        old_places = {r["placement_id"] for r in past}
        unseen &= np.array([r["record_id"] not in old_ids and r["placement_id"] not in old_places for r in rows])
    bank = FeatureBank(data, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    args.run.mkdir(parents=True, exist_ok=True)
    config = {"data": str(args.data), "dataset_sha256": base.digest(args.data / "manifest.json"),
              "training_code_sha256": base.digest(Path(__file__)), "classes": CLASSES, "preset": "ft64",
              "previous_model_package_sha256": base.digest(args.previous / "model_package.json"),
              "previous_dataset_sha256": previous_data_hash,
              "comparison_scope": "Only guided records and placements absent from the comparison model's training set",
              "learned_parameters": SurfaceTransformer(preset_config("ft64")).learned_parameter_count(),
              "epochs": EPOCHS, "rows_per_surface_per_epoch": PER_CLASS_EPOCH, "seed": SEED,
              "optimizer": {k: base.SETTINGS[k] for k in ("learning_rate","weight_decay","label_smoothing","batch_size")},
              "balance": "equal per class, per available source within class, per placement within source; training-only weighted normalization",
              "field_test": "train all legacy plus earlier half of guided placements per surface, test later half from the same day",
              "group_cv": "two folds assigned before training, one legacy placement per class per fold, opposite chronological guided blocks",
              "selection": "fixed seven epochs for every fit, no held-out predictions used for tuning",
              "framework": str(torch.__version__), "device": str(bank.device)}
    if (args.run / "run.json").exists():
        check(base.read_json(args.run / "run.json") == config, "Existing experiment differs")
    base.write_json(args.run / "run.json", config)
    signature = base.digest(args.run / "run.json")
    later = np.flatnonzero(new & (folds == 1))
    early = np.flatnonzero(new & (folds == 0))
    for c in np.unique(y[later]):
        check(max(rows[i]["saved_at_utc"] for i in early if y[i] == c) <
              min(rows[i]["saved_at_utc"] for i in later if y[i] == c), "Future leakage in field evaluation")
    field = fit("field_holdout", args.run, signature, np.flatnonzero(old | (folds == 0)), later,
                bank, data, group, source, SEED)
    comparable = unseen[later]
    check(comparable.any(), "No independent later placements for the previous model comparison")
    frozen = frozen_predictions(x[unseen], args.previous)
    frozen_index = np.full(len(y), -1, int)
    frozen_index[unseen] = frozen
    metrics = {"field_later_new": score(y[later], field.argmax(1), group[later]),
               "field_later_comparable": score(y[later][comparable], field.argmax(1)[comparable], group[later][comparable]),
               "frozen_previous_on_same_later_new": score(y[later][comparable], frozen_index[later][comparable], group[later][comparable]),
               "frozen_previous_on_all_new": score(y[unseen], frozen, group[unseen])}
    base.write_json(args.run / "field_metrics.json", metrics)
    oof = np.full((len(y), 7), np.nan, np.float32)
    seen = np.zeros(len(y), int)
    for fold in (0, 1):
        test = np.flatnonzero(folds == fold)
        oof[test] = fit("fold_" + str(fold), args.run, signature, np.flatnonzero(folds != fold), test,
                        bank, data, group, source, SEED)
        seen[test] += 1
    check((seen == 1).all() and np.isfinite(oof).all(), "Incomplete out-of-fold coverage")
    prediction = oof.argmax(1)
    metrics.update(grouped_oof_all=score(y, prediction, group),
                   grouped_oof_guided=score(y[new], prediction[new], group[new]),
                   grouped_oof_legacy=score(y[old], prediction[old], group[old]))
    base.write_json(args.run / "metrics.json", metrics)
    field_index = {i: int(p) for i, p in zip(later, field.argmax(1), strict=True)}
    csv_write(args.run / "test_predictions.csv",
              [dict(record_id=r["record_id"], placement_id=r["placement_id"], source=r["source"], real_surface=r["surface"],
                    fold=r["fold"], out_of_fold=CLASSES[prediction[i]],
                    field_holdout=CLASSES[field_index[i]] if i in field_index else "",
                    previous=CLASSES[frozen_index[i]] if unseen[i] else "") for i, r in enumerate(rows)])
    fit("deployment", args.run, signature, np.arange(len(y)), np.array([], int), bank, data, group, source, SEED)
    cp = torch.load(args.run / "deployment/model.pt", weights_only=True, map_location="cpu")
    check(len(cp["train_groups"]) == len(np.unique(group)) and not cp["test_groups"], "Incomplete final fit")
    package = export_model(args.run, data, cp)
    base.marker(args.run, "COMPLETED.json", signature,
                ["metrics.json", "test_predictions.csv", "deployment/model.pt", "mobile/model_package.json", "mobile/" + package["model"]])
    print("Finished training, held-out evaluation and ONNX parity verification.", flush=True)


if __name__ == "__main__":
    main()
