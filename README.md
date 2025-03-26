# Fashion-MNIST | MLP Architecture & Training Analysis

A PyTorch study of multilayer perceptrons for Fashion-MNIST image classification, based on a Neural Computing and Deep Learning course project. The experiments compare depth and width, initialization strategies, learning rates, batch sizes, and optimizers.

## Project overview

The model flattens a 28 × 28 grayscale image and predicts one of ten clothing categories. Each hidden layer uses Linear → BatchNorm → ReLU → Dropout (0.3); the classifier outputs ten logits trained with cross-entropy loss.

| Experiment | Configurations from the original work |
|---|---|
| Architecture | 4 wide and 4 deep networks |
| Weight initialization | Random uniform, Xavier uniform, He uniform |
| Learning rate | 1.0, 0.1, 0.01, 0.001 |
| Batch size | 32, 64, 128, 256 |
| Optimizer | Adam and SGD (without momentum for this comparison) |

All 21 original runs trained for 150 epochs. The repository preserves their logged losses and confusion-matrix images, alongside a corrected evaluation implementation.

## Installation & dataset

Python 3.12 was used during development. A GPU is recommended for the full experiments; CPU execution is supported.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Fashion-MNIST is downloaded automatically through torchvision into `data/`. Its official training split contains 60,000 images and its test split contains 10,000 images. The updated implementation holds out 6,000 of the training images, stratified by class, for validation.

For CUDA support, choose the appropriate [PyTorch installation](https://pytorch.org/get-started/locally/).

## Reproduce the experiments

From the repository root:

```bash
python -m src.experiments architecture
python -m src.experiments initialization
python -m src.experiments learning_rate
python -m src.experiments batch_size
python -m src.experiments optimizer
```

For a quick exploratory run:

```bash
python -m src.experiments optimizer --epochs 2 --device cpu
```

The [five Jupyter notebooks](notebooks/) provide equivalent interactive entry points. New runs write histories, validation metrics, confusion matrices and final held-out test results for selected models to `results/runs/`. The checkpoints selected using validation loss are restored before evaluation.

## Historical course results

> These plots and values come from the original notebook's recorded outputs, not from retraining. The original code evaluated the official test set after every epoch and called it validation. As a result, its model comparisons and selected scores are exploratory rather than unbiased holdout estimates. The revised code separates validation and test data. New metrics may therefore differ.

### Deep vs. wide

The original report selected the deep network [350, 250, 150, 70] and the wide network [550]. The parameter counts, including biases and trainable BatchNorm scale/shift, differ by about 6.1% relative to the deep model.

| Architecture | Trainable parameters | Lowest historical test loss | Final test loss |
|---|---:|---:|---:|
| Deep: 350–250–150–70 | 413,070 | 0.2984 | 0.3064 |
| Wide: 550 | 438,360 | 0.3008 | 0.3309 |

![Deep vs wide historical comparison](results/figures/selected_architectures.png)

The historical deep model achieved a slightly lower observed test loss, while the wide model showed a widening train/test loss gap later in training. This suggests overfitting in that specific comparison; it is not a general claim that depth always wins.

[All eight architectures](results/figures/architecture.png) · [Original confusion matrices](results/confusion_matrices/)

### Initialization

![Historical initialization comparison](results/figures/initialization.png)

Xavier reached the lowest observed loss among the three initializers (0.2957 at epoch 99), while Random achieved the lowest final-epoch test loss (0.3055). This distinction matters: the minimum and final-epoch results need not rank methods in the same order.

### Learning-rate sensitivity

![Historical learning rate comparison](results/figures/learning_rate.png)

The highest learning rate, 1.0, failed to converge well in the recorded run. Rates 0.1 and 0.01 reached low losses earlier but showed increased test loss later. The 0.001 run had the lowest final loss among the four tested rates.

### Batch size

![Historical batch size comparison](results/figures/batch_size.png)

Batch size 32 had the lowest minimum and final recorded test losses in this experiment. Comparisons are at equal epoch counts, not equal numbers of optimizer updates or measured training times.

### Optimizer

![Historical optimizer comparison](results/figures/optimizer.png)

Adam converged faster in the recorded comparison, reaching a minimum observed test loss of 0.2754 at epoch 32, versus 0.3471 for plain SGD at epoch 149. Both used learning rate 0.001 and batch size 32; SGD momentum was disabled for this particular comparison.

### Archived results

- [Experiment-level loss summary](results/metrics.csv) — all 21 configurations.
- [Per-epoch loss history](results/historical_loss_history.csv) — 3,150 observations.
- [Original confusion matrices](results/confusion_matrices/) — all 21 final-epoch images, extracted from the submitted notebook.
- [Methodology and limitations](docs/methodology.md).

The original logs contain loss values, not per-epoch classification accuracy; the revised implementation records both loss and accuracy. The historical confusion matrices are retained as images, not presented as newly computed numerical tables.

## Repository layout

```text
src/          Model, data loading, initialization, training and evaluation
notebooks/    Five interactive experiment entry points
data/         Dataset instructions (downloaded data excluded)
results/      Original logs, regenerated comparison figures and matrices
docs/         Technical summary and limitations
tests/        Verification on synthetic data without downloading Fashion-MNIST
```

## Verification

```bash
python -m pytest -q
```

The included tests use synthetic examples. Full Fashion-MNIST retraining was not performed when preparing this portfolio package.

## References

- Xiao, H., Rasul, K., & Vollgraf, R. (2017). *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*. [Project and dataset](https://github.com/zalandoresearch/fashion-mnist).
- Glorot, X. & Bengio, Y. (2010). *Understanding the difficulty of training deep feedforward neural networks*.
- He, K., Zhang, X., Ren, S., & Sun, J. (2015). *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification*.
- Kingma, D. P. & Ba, J. (2015). *Adam: A Method for Stochastic Optimization*.

The source assignment and original Persian report are not redistributed. The source exercise prohibits sharing student work; retain this repository privately unless public portfolio distribution is authorized.
