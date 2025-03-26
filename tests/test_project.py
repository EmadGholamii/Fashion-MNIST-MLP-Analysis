from pathlib import Path

import nbformat
import numpy as np
import torch
from torch.utils.data import TensorDataset

from src.config import Config, set_seed
from src.dataset import load_datasets, make_loaders
from src.evaluation import evaluate
from src.experiments import run_experiment, specifications, build_model
from src.model import MLP, count_parameters
from src.trainer import fit


def synthetic():
    generator = torch.Generator().manual_seed(7)
    def create(n):
        return TensorDataset(torch.randn(n, 1, 28, 28, generator=generator), torch.arange(n) % 10)
    return create(36), create(20), create(20)


def test_architectures_and_initializers():
    torch.set_num_threads(1)
    assert count_parameters(MLP((350, 250, 150, 70))) == 413070
    assert count_parameters(MLP((550,))) == 438360
    for group, n in (("architecture", 8), ("initialization", 3), ("learning_rate", 4),
                     ("batch_size", 4), ("optimizer", 2)):
        specs = specifications(group)
        assert len(specs) == n
        for spec in specs:
            set_seed(3)
            model = build_model(spec, "cpu")
            model.eval()
            assert model(torch.zeros(3, 1, 28, 28)).shape == (3, 10)
            assert all(torch.isfinite(p).all() for p in model.parameters())


def test_stratified_holdout(monkeypatch, tmp_path):
    class FakeFashion:
        def __init__(self, root, train, download, transform):
            self.targets = torch.arange(100 if train else 20) % 10
        def __len__(self):
            return len(self.targets)
        def __getitem__(self, i):
            return torch.zeros(1, 28, 28), self.targets[i]
    monkeypatch.setattr("src.dataset.datasets.FashionMNIST", FakeFashion)
    train, val, test = load_datasets(tmp_path, val_fraction=.2, seed=42)
    assert (len(train), len(val), len(test)) == (80, 20, 20)
    assert set(train.indices).isdisjoint(val.indices)
    assert all(list(val.dataset.targets[val.indices]).count(label) == 2 for label in range(10))
    assert train.dataset is not test


def test_training_and_evaluation():
    torch.set_num_threads(1)
    set_seed(42)
    cfg = Config(epochs=2, device="cpu")
    train, val, test = make_loaders(synthetic(), 8, cfg.seed)
    model = MLP(hidden_sizes=(16, 8))
    history, best_epoch = fit(model, train, val, torch.optim.SGD(model.parameters(), lr=.001), cfg, verbose=False)
    assert 1 <= best_epoch <= 2
    assert all(np.isfinite(row["train_loss"]) for row in history)
    final = evaluate(model, test, "cpu", include_confusion=True)
    assert 0 <= final["accuracy"] <= 1
    assert final["confusion_matrix"].shape == (10, 10)
    assert final["confusion_matrix"].sum() == 20
    assert np.isclose(evaluate(model, val, "cpu")["loss"], min(r["validation_loss"] for r in history))


def test_experiment_smoke(tmp_path):
    torch.set_num_threads(1)
    cfg = Config(epochs=1, device="cpu")
    summary, selected = run_experiment("optimizer", cfg, out_dir=tmp_path,
                                      datasets_tuple=synthetic(), verbose=False)
    assert len(summary) == 2 and len(selected) == 1
    assert "test_accuracy" not in summary.columns
    assert selected.test_accuracy.between(0, 1).all()
    assert (tmp_path / "optimizer" / "selected_test_metrics.csv").is_file()
    assert (tmp_path / "optimizer" / "overall_selected_test_confusion.png").is_file()


def test_notebook_format():
    paths = sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb"))
    assert len(paths) == 5
    for path in paths:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                compile(cell.source, str(path), "exec")
