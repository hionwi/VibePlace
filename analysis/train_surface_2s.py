"""Fresh FT64 training and four-fold, placement-held-out evaluation on continuous 2 s prefixes."""
import argparse
import math
from pathlib import Path
import socket

import train_surface_transformer as base
from train_surface_transformer_first_1500ms import FeatureBank, fit_normalization
from surface_transformer import SurfaceTransformer, preset_config
from prepare_surface_2s import CACHE, RUN
import numpy as np
import torch


def load_data(cache):
    m = base.read_json(cache / "manifest.json")
    if m["interval_seconds"] != [0, 2] or m["classes"] != base.EXPECTED_CLASSES or m["samples"] != 88200:
        raise ValueError("Feature contract mismatch")
    for filename, checksum in m["sha256"].items():
        if base.digest(cache / filename) != checksum:
            raise ValueError("Damaged cache file: " + filename)
    data = {k: np.load(cache / (k + ".npy"), allow_pickle=False) for k in ("tabular", "y", "groups", "pose")}
    x, y, g, p = (data[k] for k in ("tabular", "y", "groups", "pose"))
    if (x.shape != (27999, 108) or x.dtype != np.float32 or not np.isfinite(x).all()
            or not np.array_equal(g, 4 * y + p)
            or np.bincount(g).tolist() != [999] + [1000] * 27):
        raise ValueError("Unexpected data shape or placement counts")
    return data, m


def train_split(data, bank, train, valid, seed, epochs, path, signature):
    path.mkdir(parents=True, exist_ok=True)
    if base.verify_marker(path, "COMPLETED.json", signature):
        return base.read_json(path / "fit.json")["selected_epoch"]
    y, groups = data["y"], data["groups"]
    train_groups = np.unique(groups[train])
    valid_groups = np.unique(groups[valid]) if valid is not None else np.empty(0, dtype=int)
    if np.intersect1d(train_groups, valid_groups).size:
        raise ValueError("A placement group crosses the training/validation boundary")
    norm = fit_normalization(data, train)
    base.seed_everything(seed)
    rng = np.random.default_rng(seed)
    bank.set_normalization(norm)
    model = SurfaceTransformer(preset_config("ft64")).to(bank.device)
    opt = torch.optim.AdamW(model.parameters(), lr=base.SETTINGS["learning_rate"], weight_decay=base.SETTINGS["weight_decay"])
    weights = base.group_weights(groups[train])
    best, selected, history = None, epochs, []
    for epoch in range(1, epochs + 1):
        loss = base.train_epoch(model, opt, bank, train, weights, rng)
        row = {"epoch": epoch, "training_loss": loss}
        if valid is not None:
            score, _ = base.evaluate(model, bank, valid, y, groups)
            row.update(validation_accuracy=score["group_balanced_accuracy"], validation_loss=score["group_balanced_cross_entropy"])
            if base.better(score, best):
                best, selected = score, epoch
        history.append(row)
        if valid is not None and epoch - selected >= base.SETTINGS["patience"]:
            break
    files = ["fit.json"]
    if valid is None:
        base.save_torch(path / "model.pt", {
            "state_dict": model.state_dict(), "model_config": preset_config("ft64"),
            "normalization": {k: torch.tensor(v) for k, v in norm.items()},
            "classes": base.EXPECTED_CLASSES, "input_interval_seconds": [0, 2], "seed": seed, "epochs": epochs,
            "train_groups": train_groups.tolist(), "run_signature": signature})
        files.append("model.pt")
    base.write_json(path / "fit.json", {"seed": seed, "train_groups": train_groups.tolist(), "validation_groups": valid_groups.tolist(),
                                       "n_train": len(train), "n_validation": 0 if valid is None else len(valid),
                                       "selected_epoch": selected, "history": history})
    base.marker(path, "COMPLETED.json", signature, files)
    print(f"{path.parent.name}/{path.name} complete; selected epoch {selected} of {len(history)}", flush=True)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.enabled = False
    torch.use_deterministic_algorithms(True)
    data, manifest = load_data(args.cache)
    bank = FeatureBank(data, torch.device("cuda"))
    y, groups, pose = data["y"], data["groups"], data["pose"]
    args.run.mkdir(parents=True, exist_ok=True)
    import hashlib
    import json
    import surface_transformer
    import train_surface_transformer_first_1500ms as feature_code
    sources = [Path(__file__), Path(base.__file__), Path(surface_transformer.__file__), Path(feature_code.__file__)]
    config = {"interval_seconds": [0, 2], "class_order": manifest["classes"], "architecture": preset_config("ft64"),
              "parameter_count": SurfaceTransformer(preset_config("ft64")).learned_parameter_count(), "settings": base.SETTINGS,
              "cache_sha256": base.digest(args.cache / "manifest.json"), "source_sha256": {f.name: base.digest(f) for f in sources},
              "host": socket.gethostname(), "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
              "evaluation": "Outer test holds out an entire pose, one placement per class; inner validation uses one of the three remaining poses."}
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    config["signature"] = signature
    if (args.run / "run.json").exists() and base.read_json(args.run / "run.json") != config:
        raise ValueError("Existing experiment has a different source, cache or configuration")
    base.write_json(args.run / "run.json", config)
    if base.verify_marker(args.run, "COMPLETED.json", signature):
        return
    all_epochs = []
    for outer in range(4):
        outer_path = args.run / f"outer_{outer}"
        selected = []
        for inner in range(4):
            if inner == outer:
                continue
            train = np.flatnonzero((pose != outer) & (pose != inner))
            val = np.flatnonzero(pose == inner)
            selected.append(train_split(data, bank, train, val, base.SETTINGS["seed_base"] + 100 * outer + 10 * inner,
                                        base.SETTINGS["maximum_epochs"], outer_path / f"inner_{inner}", signature))
        all_epochs.extend(selected)
        train_split(data, bank, np.flatnonzero(pose != outer), None, base.SETTINGS["seed_base"] + 100 * outer + 99,
                    math.ceil(np.median(selected)), outer_path / "refit", signature)
    # No outer test predictions have been examined before the four refits and epoch choices are fixed.
    deploy_epochs = math.ceil(np.median(all_epochs))
    train_split(data, bank, np.arange(len(y)), None, base.SETTINGS["seed_base"] + 400, deploy_epochs,
                args.run / "deployment", signature)
    logits = np.full((len(y), 7), np.nan, dtype=np.float32)
    seen = np.zeros(len(y), dtype=int)
    by_fold = []
    for outer in range(4):
        val = np.flatnonzero(pose == outer)
        cp = torch.load(args.run / f"outer_{outer}/refit/model.pt", map_location="cpu", weights_only=True)
        if cp["run_signature"] != signature or set(cp["train_groups"]) & set(groups[val].tolist()):
            raise ValueError("Held-out group leakage or unexpected checkpoint")
        model = SurfaceTransformer(cp["model_config"]).to(bank.device)
        model.load_state_dict(cp["state_dict"])
        bank.set_normalization(cp["normalization"])
        score, logits[val] = base.evaluate(model, bank, val, y, groups)
        seen[val] += 1
        by_fold.append({"outer_pose": outer, "n": len(val), "accuracy": score["group_balanced_accuracy"], "refit_epochs": cp["epochs"]})
    if not np.all(seen == 1) or not np.isfinite(logits).all():
        raise ValueError("Incomplete out-of-fold test predictions")
    stats = base.metrics(y, logits, groups)
    stats.update(correct=int((logits.argmax(1) == y).sum()), by_fold=by_fold, deployment_epochs=deploy_epochs)
    np.savez_compressed(args.run / "oof_predictions.npz", logits=logits, y=y, groups=groups, pose=pose, parent_index=np.arange(len(y)))
    base.write_json(args.run / "metrics.json", stats)
    base.marker(args.run, "COMPLETED.json", signature, ["metrics.json", "oof_predictions.npz", "deployment/model.pt", "run.json"])
    print(f"Complete. Held-out group mean {stats['group_balanced_accuracy']:.6f}; macro F1 {stats['macro_f1']:.6f}", flush=True)


if __name__ == "__main__":
    main()
