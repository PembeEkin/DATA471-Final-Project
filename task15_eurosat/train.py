# Name: Ekin Alev
# Date: 2026-12-3
# Class: DATA 471
# Assignment: Final Project EuroSAT
# Final EfficientNet-B4 CNN Training and Evaluation

from features import DATA_DIR, process_images, extract_features
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import f1_score
import joblib
import time
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models
import argparse

def evaluate_model(model, X_dev, y_dev):
    predictions = model.predict(X_dev)

    assert predictions.shape[0] == y_dev.shape[0], \
           "Number of images does not match number of labels"

    score = f1_score(y_dev, predictions, average="macro")
    print(score)

    return score

def load_cnn_dataset(split, feature_count= 24):
    
    if split not in ["train", "dev"]:
        raise ValueError("Invalid split name. Use 'train' or 'dev'.")

    if feature_count not in [0, 24, 240]:
        raise ValueError("Feature count must be 0, 24, or 240.")

    path = DATA_DIR / f"{split}.X"
    label_path = DATA_DIR / f"{split}.CT"

    images = []
    histograms = []

    with open(path, "r") as data:
        for line in data:
                # Process each line to extract image data
            pixels = np.fromstring(line, dtype=np.uint8, sep=" ")
            image = pixels.reshape(64, 64, 3)

            images.append(image)

            if feature_count > 0:
                # extract 240 features
                extracted = extract_features(image)
                histograms.append(extracted[:feature_count])

    # Convert images list  into numpy array
    images = np.stack(images)
    num_images = images.shape[0]
    histograms = np.array(histograms)

    if feature_count == 0:
        histograms = np.empty((num_images, 0), dtype=np.float32)
    else:
        histograms = np.stack(histograms).astype(np.float32)

    labels = np.loadtxt(label_path, dtype=int)

    assert images.shape[0] == labels.shape[0],\
           "Number of images does not match number of labels"
    assert histograms.shape[0] == labels.shape[0],\
           "Number of histograms does not match number of labels"
    assert histograms.shape[1] == feature_count,\
           "Number of histogram features does not match expected count"

    return images, histograms, labels

# EfficientNet-B4 CNN classifier
class EfficientNetClassifier(nn.Module):
    def __init__(self, feature_count=24):
        super().__init__()

        # Validate feature_count 0,24,240
        if feature_count not in [0, 24, 240]:
            raise ValueError("Feature count must be 0, 24, or 240.")
        # Store feature_count in the object
        self.feature_count = feature_count

        model = models.efficientnet_b4(weights=None)
        self.backbone = model

        # Find number of features produced
        num_features = self.backbone.classifier[-1].in_features

        # Replace its orginal classifier
        self.backbone.classifier = nn.Identity()

        # Create new classification layer
        self.head = nn.Linear(num_features + self.feature_count, 10)

    def forward(self, images, histograms):
        backbone_features = self.backbone(images)

        assert histograms.shape[1] == self.feature_count, \
            "Number of histogram features does not match expected count"

        combined = backbone_features
        if self.feature_count > 0:
            combined = torch.cat([backbone_features, histograms], dim=1)

        return self.head(combined)



def prepare_image_batch(images, device):

    images = images.to(device)
    # From Batch 64, 64, 3
    # To Batch,  3,  64, 64
    images = images.permute(0, 3, 1, 2)
    pixels = images.float()

    # Normalize pixel values to [0, 1] from 
    normalized_pixels = pixels.div_(255.0)

    return normalized_pixels


def evaluate_efficientnet(model, dev_loader, device):
    model.eval()

    predicted_labels = []
    actual_labels = []

    with torch.inference_mode():
        for images, histograms, labels in dev_loader:
            prepared_images = prepare_image_batch(images, device)
            histograms = histograms.to(device)
            logits = model(prepared_images, histograms)
            predicted = logits.argmax(dim=1)

            predicted_labels.extend(predicted.cpu().tolist())
            actual_labels.extend(labels.tolist())


    score = f1_score(actual_labels, predicted_labels, average="macro")
    print(score)
    return score



def train_efficientnet(device, feature_count=24, epochs=20, batch_size=64):

    # Set random seed for reproducibility
    torch.manual_seed(42)

    # Load training and development datasets
    train_images, train_histograms, train_labels = load_cnn_dataset(
        "train", feature_count
    )

    dev_images, dev_histograms, dev_labels = load_cnn_dataset(
        "dev", feature_count
    )

    # Convert histograms to PyTorch tensors
    train_histograms = torch.from_numpy(train_histograms).float()
    dev_histograms = torch.from_numpy(dev_histograms).float()

    # Calculate TRAINING normalization statistics
    histogram_mean = train_histograms.mean(dim=0)

    histogram_deviation = train_histograms.std(dim=0, unbiased=False)

    # Prevent division by zero or very small values
    histogram_deviation = torch.where(histogram_deviation < 1e-8, torch.ones_like(histogram_deviation), histogram_deviation)

    # Normalize training and development histograms
    normalize_histo_train = (train_histograms - histogram_mean) / histogram_deviation
    normalize_histo_dev = (dev_histograms - histogram_mean) / histogram_deviation

    # Convert images and labels to PyTorch tensors
    tensor_image = torch.from_numpy(train_images)
    tensor_histograms = normalize_histo_train
    tensor_labels = torch.from_numpy(train_labels).long()

    tensor_dev_image = torch.from_numpy(dev_images)
    tensor_dev_histograms = normalize_histo_dev
    tensor_dev_labels = torch.from_numpy(dev_labels).long()

    # TensorDatasets
    train_dataset = TensorDataset(tensor_image, tensor_histograms, tensor_labels)
    dev_dataset = TensorDataset(tensor_dev_image, tensor_dev_histograms, tensor_dev_labels)

    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False)

    # Initialize EfficientNet-B4
    model = EfficientNetClassifier(feature_count=feature_count).to(device)
    source_path = (Path(__file__).parent/"cnn_models"/"efficientnet_b4_60epochs_0_0.963372.pth")
    checkpoint = torch.load(source_path, map_location="cpu", weights_only=True)
    assert feature_count == 0
    assert checkpoint["model_name"] == "efficientnet_b4"
    model.load_state_dict(checkpoint["model_state_dict"]) 
    print("Loaded checkpoint development F1:", checkpoint["dev_macro_f1"])
    print("Training batches:", len(train_loader))
    print("Development batches:", len(dev_loader))
    print("Model device:", next(model.parameters()).device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00001)
    criterion = nn.CrossEntropyLoss()
    best_f1 = float(checkpoint["dev_macro_f1"])
    checkpoint_dir = Path(__file__).parent / "cnn_models"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = (checkpoint_dir/ f"efficientnet_b4_fintuned_{epochs}epochs_{feature_count}.pth")
    input_mode = (f"image+{feature_count}" if feature_count > 0 else "image")
    
    initial_f1 = evaluate_efficientnet(model, dev_loader, device)
    print(f"Initial loaded model F1: {initial_f1:.6f}")

    # Training
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for images, histograms, labels in train_loader:

            # Augment training images only
            images = images.clone()

            # Random horizontal flips
            horizontal = torch.rand(len(images)) < 0.5
            images[horizontal] = torch.flip(images[horizontal], dims=[2])

            # Random vertical flips
            vertical = torch.rand(len(images)) < 0.5
            images[vertical] = torch.flip(images[vertical], dims=[1])

            # Random rotations 0, 90, 180, 270, degrees
            rotations = torch.randint(0, 4, (len(images),))


            for k in (1, 2, 3):
                mask = rotations == k
                images[mask] = torch.rot90(images[mask], k=k, dims=[1, 2])


            # Prepare RGB images
            images = prepare_image_batch(images, device)

            # Move histogram features and labels to device
            histograms = histograms.to(device)
            labels = labels.to(device)

            # Clear gradients from previous batch
            optimizer.zero_grad()

            # Forward pass
            logits = model(images, histograms)

            # Calculate classification loss
            loss = criterion(logits, labels)

            # Backpropagation
            loss.backward()

            # Update model weights
            optimizer.step()

            # Accumulate training loss
            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch + 1}/{epochs} "
              f"- Training loss: {average_loss:.4f}"
              f"- Learning rate: {current_lr: 8f}")

        dev_f1 = evaluate_efficientnet(model,dev_loader,device)

        print(f"Development macro F1: {dev_f1:.6f}")
        if dev_f1 > best_f1:
            best_f1 = dev_f1
            checkpoint_dict = {
                "model_name": "efficientnet_b4",
                "input_mode": input_mode,
                "model_state_dict": model.state_dict(),
                "hist_mean": histogram_mean.cpu(),
                "hist_std": histogram_deviation.cpu(),
                "epoch": epoch + 1,
                "dev_macro_f1": dev_f1,
                "seed": 42,
                "small_image_stem": False
            }

            torch.save(checkpoint_dict,checkpoint_path)
            print(f"New best model saved: {checkpoint_path}")

        # cosine annueling
        scheduler.step()
    print(f"Best development macro F1: {best_f1:.6f}")
    
    return best_f1


def main():
    parser = argparse.ArgumentParser(description="EuroSAT EfficientNet-B4 Training")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    train_efficientnet(device=args.device, feature_count=0, epochs=args.epochs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()