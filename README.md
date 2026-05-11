# CIFAR-10 Image Classification with PyTorch

This project demonstrates an image classification task on the CIFAR-10 dataset using a Convolutional Neural Network (CNN) implemented in PyTorch.

## Table of Contents
- [Project Overview](#project-overview)
- [Requirements](#requirements)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Training Details](#training-details)
- [Evaluation and Results](#evaluation-and-results)
- [Visualizations](#visualizations)
- [Possible Causes of Misclassification](#possible-causes-of-misclassification)

## Project Overview

This repository contains the code for building, training, and evaluating a CNN for classifying images from the CIFAR-10 dataset. The project focuses on:
- Loading and preprocessing the CIFAR-10 dataset.
- Implementing a custom CNN architecture.
- Training the model with data augmentation and early stopping.
- Evaluating the model's performance using a confusion matrix and visualizing predictions.

## Requirements

The following tasks were addressed in this project:
- Load CIFAR-10 using PyTorch built-in datasets.
- Normalize the dataset properly.
- Perform an 80% – 20% train-validation split from the training data, ensuring data is shuffled before splitting.

## Dataset

The [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html) consists of 60,000 32x32 color images in 10 classes, with 6,000 images per class. There are 50,000 training images and 10,000 test images.

**Data Augmentation and Preprocessing:**
- Data augmentation (RandomCrop, RandomHorizontalFlip, RandomRotation) was applied to the training set.
- Both training and validation sets were transformed into PyTorch tensors and normalized using the CIFAR-10 mean and standard deviation.

## Model Architecture

The CNN architecture includes:
- **3 Convolutional Layers**: Each layer consists of a `Conv2d`, `BatchNorm2d`, `ReLU` activation, and `MaxPool2d`.
- **Dropout**: Applied in the fully connected layers to improve generalization.
- **Batch Normalization**: Added after convolutional layers to increase the speed of convergence.
- **Fully Connected Layers**: After flattening the output of the convolutional blocks, two fully connected layers are used, with `ReLU` activation and `Dropout` in between.
- **Output Layer**: A final linear layer with 10 outputs corresponding to the 10 CIFAR-10 classes. Softmax activation is implicitly handled by `nn.CrossEntropyLoss`.

## Training Details

- **Device**: Training was performed on a GPU (`cuda`) if available, otherwise on CPU.
- **Hyperparameters**:
    - `batch_size`: 128
    - `learning_rate`: 0.0001
    - `epochs`: 300 (with early stopping)
- **Loss Function**: `nn.CrossEntropyLoss`
- **Optimizer**: `Adam` with L2 regularization (`weight_decay=5e-3`)
- **Early Stopping**: Implemented with a `patience` of 20 epochs, monitoring the validation loss.

## Evaluation and Results

- **Best Validation Accuracy**: The model achieved a final validation accuracy of **85.08%**.
- **Best Epoch**: The best performance was observed at **epoch 123**.

## Visualizations

### Training History

The `training_history.png` plot illustrates the training and validation loss and accuracy over the epochs.

![Training and Validation History](training_history.png)

### Confusion Matrix

The `confusion_matrix.png` visualizes the model's performance on each class in the validation set.

![Confusion Matrix](confusion_matrix.png)

### Model Predictions

`predictions.png` shows a mix of correctly and incorrectly classified images with their true labels, predicted labels, and confidence scores.

![Model Predictions](predictions.png)

### Incorrect Predictions

`predictions_incorrect.png` specifically highlights some incorrectly classified images.

![Incorrect Predictions](predictions_incorrect.png)

### One Example Per Class

`one_per_class.png` displays one image from each CIFAR-10 class with its prediction.

![One Example Per Class](one_per_class.png)

## Possible Causes of Misclassification

1.  **Common Confusions**: The confusion matrix clearly shows significant misclassifications, especially between 'cat' and 'dog', indicating their visual similarity. There's also notable confusion between 'bird', 'deer', and sometimes 'airplane' or 'truck', highlighting difficulty with fine-grained distinctions and objects in varying contexts.
2.  **Feature Similarity**: Many incorrect predictions involve classes that are visually similar (e.g., 'deer' misclassified as 'horse' or 'bird').
3.  **Complex Backgrounds/Pose Variations**: CIFAR-10 images are small (32x32 pixels) and often contain complex backgrounds or objects in various poses, challenging the model's ability to extract definitive features. Partially obscured objects or unusual angles can lead to misclassification.
4.  **Generalization Issues**: Despite data augmentation, the model might still struggle with certain variations or edge cases not adequately represented in the training data.
