# Historical results

The archived files are derived from the submitted 61-cell notebook. They contain 21 configurations × 150 epochs, all printed train/test losses, and all 21 original confusion-matrix images. Test data were called validation in the original code and repeatedly used for analysis, so none of these numbers is an independent final holdout estimate.

- metrics.csv: configuration, trainable parameter counts, minimum observed test loss and epoch, final losses.
- historical_loss_history.csv: original printed per-epoch loss values.
- figures/: regenerated comparisons based only on archived log values.
- confusion_matrices/: exact PNGs extracted from the original code-cell outputs at the final epoch of each run.

New runs are saved separately in results/runs/ (ignored by Git). Historical images cannot supply trustworthy per-epoch accuracy metrics; the new pipeline calculates accuracy directly.
