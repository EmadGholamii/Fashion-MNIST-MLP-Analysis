"""Generate clear comparison charts from archived notebook loss logs."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

GROUPS = {
    "architecture": ("Architecture — deep vs. wide", "architecture.png"),
    "initialization": ("Weight initialization", "initialization.png"),
    "learning_rate": ("Learning-rate sensitivity", "learning_rate.png"),
    "batch_size": ("Batch-size sensitivity", "batch_size.png"),
    "optimizer": ("Adam vs. SGD", "optimizer.png")
}
LABELS = {
    "wide_250": "Wide 250", "wide_400": "Wide 400",
    "wide_550": "Wide 550", "wide_700": "Wide 700",
    "deep_350_250_150_70": "Deep 350–250–150–70",
    "deep_300_300_300_200": "Deep 300–300–300–200",
    "deep_220_x6": "Deep 220 × 6",
    "deep_270_220_240_190_210_160": "Deep 270–220–240–190–210–160",
    "init_he": "He", "init_xavier": "Xavier", "init_random": "Random",
    "lr_1": "LR 1.0", "lr_0p1": "LR 0.1", "lr_0p01": "LR 0.01", "lr_0p001": "LR 0.001",
    "batch_32": "Batch 32", "batch_64": "Batch 64", "batch_128": "Batch 128", "batch_256": "Batch 256",
    "optimizer_adam": "Adam", "optimizer_sgd": "SGD"
}
COLORS = ["#2563eb", "#0f766e", "#d97706", "#a855f7", "#dc2626", "#0891b2", "#475569", "#be185d"]


def main():
    archive = pd.read_csv(RESULTS / "historical_loss_history.csv")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.labelcolor": "#25354a",
                         "text.color": "#25354a", "figure.facecolor": "white"})
    for group, (title, filename) in GROUPS.items():
        sub = archive[archive.experiment == group]
        fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.8))
        for i, (name, runs) in enumerate(sub.groupby("run", sort=False)):
            label = LABELS[name]
            a.plot(runs.epoch, runs.train_loss, color=COLORS[i], linewidth=1.6, label=label)
            b.plot(runs.epoch, runs.test_loss, color=COLORS[i], linewidth=1.6, label=label)
        for ax, subtitle in [(a, "Training loss"), (b, "Test loss (historically called validation)")]:
            ax.set(title=subtitle, xlabel="Epoch", ylabel="Cross-entropy")
            ax.grid(alpha=.18)
            ax.set_axisbelow(True)
        handles, labels = a.get_legend_handles_labels()
        fig.suptitle(title, fontweight="bold", fontsize=15)
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .89),
                   ncol=2 if group == "architecture" else 4, frameon=False, fontsize=9)
        fig.text(.02, .015, "Archived course run — test data were reused during model selection.", fontsize=9, color="#64748b")
        fig.tight_layout(rect=(0, .06, 1, .72 if group == "architecture" else .80))
        fig.savefig(FIGURES / filename, dpi=170, bbox_inches="tight")
        plt.close(fig)
    # Dedicated comparison of the two models selected in the source report.
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    for i, name in enumerate(("deep_350_250_150_70", "wide_550")):
        sub = archive[archive.run == name]
        a.plot(sub.epoch, sub.train_loss, label=LABELS[name], color=COLORS[i])
        b.plot(sub.epoch, sub.test_loss, label=LABELS[name], color=COLORS[i])
    for ax, title in ((a, "Training loss"), (b, "Test loss")):
        ax.set(title=title, xlabel="Epoch", ylabel="Cross-entropy")
        ax.grid(alpha=.18)
    b.legend(fontsize=9)
    fig.suptitle("Selected deep and wide models — 413,070 vs. 438,360 parameters", fontweight="bold")
    fig.text(.02, .015, "Historical curves; selection used test loss and is not an independent estimate.", fontsize=9, color="#64748b")
    fig.tight_layout(rect=(0, .07, 1, .92))
    fig.savefig(FIGURES / "selected_architectures.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
