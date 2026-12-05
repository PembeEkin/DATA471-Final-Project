# Name: Ekin Alev
# Date: 2026-12-4
# Class: DATA 471
# Assignment: Final Project EuroSAT
# README.md 
# Task 15 Lead Ekin Alev

Running Predictions
Navigate to the task15_eurosat directory.
Run the following command to generate predictions:
python predict.py --input "<path-to-test.X>" --output task15.CT --device cuda:0 --batch-size 8
Replace <path-to-test.X> with the location of your test dataset.
The predicted class labels will be written to task15.CT.
The command above assumes a CUDA-compatible GPU. Additional dependencies and hardware requirements depend on the installed PyTorch environment.


Project Overview
This project focuses on classifying EuroSAT satellite images into 10 different land-use and land-cover categories using machine learning and deep learning.
Each image has dimensions of 64 × 64 pixels with three RGB channels. The goal was to develop a classification model that achieves a high Macro F1 score on the development dataset.
I initially experimented with color histogram features and traditional machine learning models before moving to convolutional neural networks (CNNs), specifically EfficientNet-B4.
The final submitted model combines two EfficientNet-B4 networks using weighted probability averaging and eight-view test-time augmentation (TTA).

Methodology
Feature Extraction and Initial Experiments
Initial experiments involved extracting RGB color histograms and evaluating traditional machine learning methods, including tree-based models and multilayer perceptrons.
Although histogram features capture color distributions, they do not preserve the spatial relationships between pixels. This limits their ability to represent more complex image features such as textures and shapes.

EfficientNet-B4
I experimented with EfficientNet-B0 before moving to EfficientNet-B4.
The original EfficientNet-B4 model was trained for 40 epochs, followed by an additional 20 epochs of fine-tuning.
Fine-tuning included random image transformations such as rotations and horizontal and vertical flips.

The training process used:
Optimizer: AdamW
Initial learning rate: 0.0001
Learning rate scheduling: Cosine annealing
Data augmentation: Random rotations and flips
Test-Time Augmentation (TTA)
To improve classification performance, I implemented test-time augmentation.

Each image is evaluated in eight orientations:
    Four rotations
    Four horizontally flipped counterparts
    The predicted class probabilities are averaged to generate the final prediction.

Final Ensemble:
The final model combines the predictions of the original and fine-tuned EfficientNet-B4 networks using weighted probability averaging:
Original EfficientNet-B4: 10%
Fine-tuned EfficientNet-B4: 90%
Eight-view TTA is applied to both models before their predictions are combined.