"""Run the five MLP experiment groups from the original course submission."""
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .config import Config, set_seed
from .dataset import load_datasets, make_loaders, CLASS_NAMES
from .model import MLP, count_parameters
from .initialization import initialize_weights
from .trainer import fit
from .evaluation import evaluate

BASE = (350, 250, 150, 70)
GROUPS = ("architecture", "initialization", "learning_rate", "batch_size", "optimizer")


@dataclass(frozen=True)
class RunSpec:
    name: str
    hidden_sizes: tuple = BASE
    init: str = "he"
    lr: float = 0.001
    batch_size: int = 64
    optimizer: str = "sgd"
    momentum: float = 0.9


def specifications(group):
    if group == "architecture":
        return [RunSpec(f"wide_{h}", (h,)) for h in (250, 400, 550, 700)] + [
            RunSpec("deep_350_250_150_70", BASE),
            RunSpec("deep_300_300_300_200", (300, 300, 300, 200)),
            RunSpec("deep_220_x6", (220,) * 6),
            RunSpec("deep_270_220_240_190_210_160", (270, 220, 240, 190, 210, 160))]
    if group == "initialization":
        return [RunSpec(f"init_{name}", init=name) for name in ("random", "xavier", "he")]
    if group == "learning_rate":
        return [RunSpec(name, lr=value) for name, value in
                (("lr_1", 1.0), ("lr_0p1", 0.1), ("lr_0p01", 0.01), ("lr_0p001", 0.001))]
    if group == "batch_size":
        return [RunSpec(f"batch_{size}", batch_size=size) for size in (32, 64, 128, 256)]
    if group == "optimizer":
        return [RunSpec("optimizer_adam", batch_size=32, optimizer="adam", momentum=0),
                RunSpec("optimizer_sgd", batch_size=32, optimizer="sgd", momentum=0)]
    raise ValueError(f"Unknown experiment: {group}")


def build_model(spec, device):
    model = MLP(hidden_sizes=spec.hidden_sizes).to(device)
    model.apply(lambda module: initialize_weights(module, spec.init))
    return model


def build_optimizer(model, spec):
    if spec.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=spec.lr)
    return torch.optim.SGD(model.parameters(), lr=spec.lr, momentum=spec.momentum)


def save_confusion(matrix, path, title):
    pd.DataFrame(matrix, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(path.with_suffix(".csv"))
    fig, ax = plt.subplots(figsize=(8, 7))
    picture = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(10), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASS_NAMES)
    ax.set(xlabel="Predicted label", ylabel="True label", title=title)
    for i, j in np.ndindex(matrix.shape):
        ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                color="white" if matrix[i, j] > matrix.max() * .55 else "#1e293b", fontsize=8)
    fig.colorbar(picture, ax=ax, shrink=.8)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)


def run_experiment(group, config=None, data_root="data", out_dir="results/runs",
                   datasets_tuple=None, verbose=True):
    cfg = config or Config()
    specs = specifications(group)
    datasets_tuple = datasets_tuple if datasets_tuple is not None else load_datasets(data_root, cfg.val_fraction, cfg.seed)
    out = Path(out_dir) / group
    out.mkdir(parents=True, exist_ok=True)
    records, histories, winners = [], [], {}

    for spec in specs:
        set_seed(cfg.seed)
        train_loader, val_loader, _ = make_loaders(datasets_tuple, spec.batch_size, cfg.seed)
        model = build_model(spec, cfg.device)
        if verbose:
            print(f"\n--- {spec.name} ---")
        history, best_epoch = fit(model, train_loader, val_loader, build_optimizer(model, spec), cfg, verbose)
        frame = pd.DataFrame(history).assign(run=spec.name)
        histories.append(frame)
        val = evaluate(model, val_loader, cfg.device, include_confusion=True)
        save_confusion(val["confusion_matrix"], out / f"{spec.name}_validation_confusion",
                       f"{spec.name}: validation confusion matrix")
        record = {"run": spec.name, "hidden_sizes": ";".join(map(str, spec.hidden_sizes)),
                  "trainable_parameters": count_parameters(model), "initialization": spec.init,
                  "optimizer": spec.optimizer, "momentum": spec.momentum, "learning_rate": spec.lr,
                  "batch_size": spec.batch_size, "seed": cfg.seed,
                  "best_epoch": best_epoch, "validation_loss": val["loss"],
                  "validation_accuracy": val["accuracy"]}
        records.append(record)
        # Compare deep/wide winners independently; other studies select one configuration.
        selection = ("wide" if spec.name.startswith("wide") else "deep") if group == "architecture" else "overall"
        if selection not in winners or val["loss"] < winners[selection][0]["validation_loss"]:
            state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            winners[selection] = (record, spec, state)

    history = pd.concat(histories, ignore_index=True)
    history.to_csv(out / "loss_accuracy_history.csv", index=False)
    summary = pd.DataFrame(records).sort_values("validation_loss")
    summary.to_csv(out / "validation_metrics.csv", index=False)

    # No test-set metrics are consulted until all configurations are trained.
    tests = []
    for selection, (record, spec, state) in winners.items():
        set_seed(cfg.seed)
        _, _, test_loader = make_loaders(datasets_tuple, spec.batch_size, cfg.seed)
        selected = build_model(spec, cfg.device)
        selected.load_state_dict(state)
        result = evaluate(selected, test_loader, cfg.device, include_confusion=True)
        tests.append({**record, "selection": selection, "test_loss": result["loss"],
                      "test_accuracy": result["accuracy"]})
        torch.save(state, out / f"{selection}_best_model.pth")
        save_confusion(result["confusion_matrix"], out / f"{selection}_selected_test_confusion",
                       f"{spec.name}: held-out test confusion matrix")
    pd.DataFrame(tests).to_csv(out / "selected_test_metrics.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for run, sub in history.groupby("run", sort=False):
        axes[0].plot(sub.epoch, sub.train_loss, label=run)
        axes[1].plot(sub.epoch, sub.validation_loss, label=run)
    for ax, title in zip(axes, ("Training loss", "Validation loss")):
        ax.set(title=title, xlabel="Epoch", ylabel="Cross-entropy")
        ax.grid(alpha=.2)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "loss_comparison.png", dpi=150)
    plt.close(fig)
    return summary, pd.DataFrame(tests)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=GROUPS)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results/runs")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=Config().device)
    args = parser.parse_args()
    cfg = Config(epochs=args.epochs, seed=args.seed, device=args.device)
    summary, selected = run_experiment(args.experiment, cfg, args.data, args.out)
    print(summary.to_string(index=False))
    print("\nFinal held-out test results:")
    print(selected.to_string(index=False))


if __name__ == "__main__":
    main()
