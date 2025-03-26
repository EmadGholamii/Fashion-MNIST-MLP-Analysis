# Methodology and limitations

## Model and experiment design

The source notebook used a 784-dimensional flattened input, repeated Linear, BatchNorm1d, ReLU and Dropout(0.3) layers, and a ten-dimensional output with cross-entropy. The revised implementation retains this model, all original hidden-size configurations, and the original initialization ranges.

The four wide models have hidden sizes 250, 400, 550 and 700. The four deep models use (350,250,150,70), (300,300,300,200), (220,220,220,220,220,220) and (270,220,240,190,210,160). Their parameter counts and logged loss metrics appear in results/metrics.csv. The report's reference to a 500-neuron selected wide model was a typo: the notebook used 550 neurons, with 438,360 trainable parameters including biases and BatchNorm, compared with 413,070 for the selected deep model.

## Initialization and optimization

The implementation follows the original three initialization strategies: Kaiming/He uniform with ReLU gain, Xavier uniform, and random uniform on [-0.1, 0.1]. Linear biases are initialized to zero. BatchNorm trainable scale and bias are initialized to one and zero. Although He is conventionally suited to ReLU, the historical logs showed the lowest observed test loss for Xavier in this single experiment.

The architecture, initialization, learning-rate and batch-size studies use SGD with momentum 0.9. The learning-rate study compares 1, 0.1, 0.01 and 0.001. Batch sizes 32, 64, 128 and 256 are studied at a fixed epoch count; smaller batches generally mean more optimizer updates per epoch, so comparisons are not compute-matched. The Adam/SGD comparison uses batch size 32, learning rate 0.001 and plain SGD (no momentum), as in the original notebook. These results cover a specific configuration and are not an optimizer ranking across all workloads.

## Evaluation correction

The submitted notebook trained on the official training split and evaluated the official test set at every epoch, calling it validation. It also used those curves for architecture and hyperparameter analysis. This can lead to optimistic selection bias.

The revised implementation:
- Uses a stratified validation split drawn only from the official training data.
- Sets a fixed random seed for Python, NumPy, Torch and loader shuffling.
- Records sample-weighted cross-entropy and accuracy for training and validation.
- Restores the epoch with lowest validation loss, computes validation confusion matrices, and selects configurations by validation loss.
- Evaluates selected models on the held-out test set after training all configurations in each predefined study. Do not then use test scores to tune another configuration.
- Writes fresh outputs separately from archived results.

The original training logged the mean of batch means rather than weighting by the number of examples. The archived CSV therefore preserves exactly the original printed values instead of relabeling or recomputing them. Original confusion matrices show test predictions after the final epoch, not at the minimum-loss epoch.

## Limitations

The preserved results were obtained from the supplied notebook, with no reproducible seed recorded in that notebook. Accuracy values were not logged per epoch, and neither gradient norms nor elapsed training times were recorded. Consequently conclusions about accuracy, vanishing gradients, hardware speed and optimizer efficiency beyond what the logs actually show need new experiments. Fixed-seed results can still differ by library version or hardware. Synthetic tests validate code and file generation, not real Fashion-MNIST accuracy.

No full new training run has been claimed. The optional official course files and personal details are intentionally excluded from this repository. Keep the repository private unless permission to share student work is confirmed.
