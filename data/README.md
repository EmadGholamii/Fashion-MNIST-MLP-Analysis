# Fashion-MNIST dataset

The experiments download the official training and test partitions using `torchvision.datasets.FashionMNIST`. No dataset files are bundled. The images are converted to tensors and normalized with mean 0.5 and standard deviation 0.5 as in the original implementation.

The revised implementation partitions the 60,000 training images into 54,000 training and 6,000 validation examples, stratified by class with seed 42. The official 10,000 test images are held out until after validation-based selection. Downloaded files are excluded from Git.

Dataset source: [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist). Follow the original dataset's terms and credit the authors when publishing results.
