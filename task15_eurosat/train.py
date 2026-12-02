from features import DATA_DIR, process_images, extract_features
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)
import joblib
import time
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models
import argparse

def load_dataset(split):

    # split the ither train or dev set
    if split == "train":
        # Build filepath for the image data
        path = DATA_DIR / "train.X"

        # Build filepath for label data
        label_path = DATA_DIR / "train.CT"

        # Process images into 240 features each
        processed_images = process_images(path)

        # Load the labels
        labels = np.loadtxt(label_path, dtype=int)

        # Verify the shapes match
        assert processed_images.shape[0] == labels.shape[0], \
        "Number of images does not match number of labels"
        
        assert processed_images.shape[1] == 240, \
        "Each image should have 240 features"

        return processed_images, labels
    elif split == "dev":
        path = DATA_DIR / "dev.X"

        label_path = DATA_DIR / "dev.CT"

        processed_images = process_images(path)

        labels = np.loadtxt(label_path, dtype=int)

        assert processed_images.shape[0] == labels.shape[0], \
        "Number of images does not match number of labels"

        assert processed_images.shape[1] == 240, \
        "Each image should have 240 features"

        return processed_images, labels
    else:
        raise ValueError("Invalid split name. Use 'train' or 'dev'.")



def train_model(X_train, y_train):
    model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    return model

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

# EfficientNet-B0 CNN classifier
class EfficientNetClassifier(nn.Module):
    def __init__(self, feature_count=24):
        super().__init__()

        # Validate feature_count 0,24,240
        if feature_count not in [0, 24, 240]:
            raise ValueError("Feature count must be 0, 24, or 240.")
        # Store feature_count in the object
        self.feature_count = feature_count

        model = models.efficientnet_b0(weights=None)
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

            # predicted = predicted.tolist()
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

    histogram_deviation = train_histograms.std(
        dim=0,
        unbiased=False
    )

    # Prevent division by zero or very small values
    histogram_deviation = torch.where(
        histogram_deviation < 1e-8,
        torch.ones_like(histogram_deviation),
        histogram_deviation
    )

    # Normalize training and development histograms
    normalize_histo_train = (
        train_histograms - histogram_mean
    ) / histogram_deviation

    normalize_histo_dev = (
        dev_histograms - histogram_mean
    ) / histogram_deviation

    # Convert images and labels to PyTorch tensors
    tensor_image = torch.from_numpy(train_images)
    tensor_histograms = normalize_histo_train
    tensor_labels = torch.from_numpy(train_labels).long()

    tensor_dev_image = torch.from_numpy(dev_images)
    tensor_dev_histograms = normalize_histo_dev
    tensor_dev_labels = torch.from_numpy(dev_labels).long()

    # TensorDatasets

    train_dataset = TensorDataset(
        tensor_image,
        tensor_histograms,
        tensor_labels
    )

    dev_dataset = TensorDataset(
        tensor_dev_image,
        tensor_dev_histograms,
        tensor_dev_labels
    )

    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    # Initialize EfficientNet-B0
    model = EfficientNetClassifier(
        feature_count=feature_count
    ).to(device)

    print("Training batches:", len(train_loader))
    print("Development batches:", len(dev_loader))
    print("Model device:", next(model.parameters()).device)
    # init Adam optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001
    )

    criterion = nn.CrossEntropyLoss()
    best_f1 = float("-inf")
    checkpoint_dir = Path(__file__).parent / "cnn_models"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = (
        checkpoint_dir
        / f"efficientnet_b0_retrained_{feature_count}.pth"
    )

    input_mode = (f"image+{feature_count}"
                  if feature_count > 0
                  else "image")

    # Training
    for epoch in range(epochs):

        model.train()

        total_loss = 0.0

        for images, histograms, labels in train_loader:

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
        print(f"Epoch {epoch + 1}/{epochs} "
              f"- Training loss: {average_loss:.4f}")

        dev_f1 = evaluate_efficientnet(model,dev_loader,device)

        print(f"Development macro F1: {dev_f1:.6f}")
        if dev_f1 > best_f1:

            best_f1 = dev_f1

            checkpoint_dict = {
                "model_name": "efficientnet_b0",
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

    print(f"Best development macro F1: {best_f1:.6f}")
    return best_f1



if __name__ == "__main__":


    # Command-line arguments

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--test",
        choices=[
            "cnn",
            "loader",
            "rf",
            "checkpoint",
            "evaluate",
            "all",
            "train"
        ],
        default="cnn"
    )

    parser.add_argument(
        "--features",
        type=int,
        choices=[0, 24, 240],
        default=24
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=1
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda:0", "cuda:1"],
        default=None
    )

    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be at least 1")


    # Select GPU or CPU
    # Prefer RTX PRO 6000 Blackwell automatically

    if args.device is not None:
        device = torch.device(args.device)

    elif torch.cuda.is_available():

        blackwell_index = None

        for i in range(torch.cuda.device_count()):
            gpu_name = torch.cuda.get_device_name(i)

            if "RTX PRO 6000" in gpu_name:
                blackwell_index = i
                break

        if blackwell_index is not None:
            device = torch.device(
                f"cuda:{blackwell_index}"
            )
        else:
            device = torch.device("cuda:0")

    else:
        device = torch.device("cpu")

    print("Selected device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device))
        print("CUDA version:", torch.version.cuda)

    # Reuse development data for the all test
    dev_data = None


    # TEST 1: EfficientNet architecture and preprocessing

    if args.test in ["cnn", "all"]:

        feature_counts = (
            [0, 24, 240]
            if args.test == "all"
            else [args.features]
        )

        for feature_count in feature_counts:

            model = EfficientNetClassifier(
                feature_count=feature_count
            ).to(device)

            model.eval()

            images = torch.randint(
                0,
                256,
                (2, 64, 64, 3),
                dtype=torch.uint8
            )

            histograms = torch.rand(
                2,
                feature_count
            ).to(device)

            prepared_images = prepare_image_batch(
                images,
                device
            )

            assert prepared_images.shape == (2, 3, 64, 64)
            assert prepared_images.dtype == torch.float32
            assert prepared_images.min().item() >= 0
            assert prepared_images.max().item() <= 1

            with torch.inference_mode():
                outputs = model(
                    prepared_images,
                    histograms
                )

            assert outputs.shape == (2, 10)
            assert torch.isfinite(outputs).all().item()

            print(
                f"PASS: CNN with {feature_count} features"
            )


    # TEST 2: CNN dataset loader

    if args.test in ["loader", "all"]:

        feature_count = (
            24 if args.test == "all"
            else args.features
        )

        for split, expected_count in [
            ("train", 18900),
            ("dev", 5400)
        ]:

            images, histograms, labels = load_cnn_dataset(
                split,
                feature_count=feature_count
            )

            assert images.shape == (
                expected_count, 64, 64, 3
            )

            assert histograms.shape == (
                expected_count, feature_count
            )

            assert labels.shape == (expected_count,)
            assert images.dtype == np.uint8
            assert histograms.dtype == np.float32

            print(
                f"PASS: {split} loader "
                f"with {feature_count} features"
            )

            if split == "dev" and feature_count == 24:
                dev_data = (
                    images,
                    histograms,
                    labels
                )


    # TEST 3: Random Forest training and evaluation

    if args.test == "rf":

        X_train, y_train = load_dataset("train")
        X_dev, y_dev = load_dataset("dev")

        start = time.perf_counter()

        trained_model = train_model(
            X_train,
            y_train
        )

        score = evaluate_model(
            trained_model,
            X_dev,
            y_dev
        )

        model_path = (
            Path(__file__).parent
            / "random_forest_model_240.joblib"
        )

        joblib.dump(
            trained_model,
            model_path,
            compress=3
        )

        loaded_model = joblib.load(model_path)

        assert np.array_equal(
            loaded_model.predict(X_dev),
            trained_model.predict(X_dev)
        )

        elapsed = time.perf_counter() - start

        print(f"PASS: Random Forest, F1={score:.6f}")
        print(f"Saved to: {model_path}")
        print(f"Training time: {elapsed:.2f} seconds")


    # TEST 4: Saved EfficientNet checkpoint
    # TEST 5: Development evaluation

    if args.test in ["checkpoint", "evaluate", "all"]:

        checkpoint_path = (
            Path(__file__).parent
            / "cnn_models"
            / "efficientnet_b0_blackwell_40epochs_24.pth"
        )

        assert checkpoint_path.is_file(), (
            f"Checkpoint not found: {checkpoint_path}"
        )

        # Only load checkpoint files you trust
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False
        )

        assert checkpoint["model_name"] == "efficientnet_b0"
        assert checkpoint["input_mode"] == "image+24"
        assert checkpoint["small_image_stem"] is False

        hist_mean = checkpoint["hist_mean"].float().cpu()
        hist_std = checkpoint["hist_std"].float().cpu()

        assert hist_mean.shape == (24,)
        assert hist_std.shape == (24,)
        assert torch.all(hist_std > 0).item()

        model = EfficientNetClassifier(
            feature_count=24
        )

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        model = model.to(device)
        model.eval()

        print("PASS: Trained EfficientNet weights loaded")
        print("Saved epoch:", checkpoint["epoch"])
        print("Saved macro F1:", checkpoint["dev_macro_f1"])

    
        # TEST 5: Recalculate development macro F1
    
        if args.test in ["evaluate", "all"]:

            if dev_data is None:
                dev_data = load_cnn_dataset(
                    "dev",
                    feature_count=24
                )

            images, histograms, labels = dev_data

            images_tensor = torch.from_numpy(images)

            histograms_tensor = torch.from_numpy(
                histograms
            ).float()

            labels_tensor = torch.from_numpy(
                labels
            ).long()

            # Normalize with saved training statistics
            histograms_tensor = (
                histograms_tensor - hist_mean
            ) / hist_std

            assert torch.isfinite(
                histograms_tensor
            ).all().item()

            dev_dataset = TensorDataset(
                images_tensor,
                histograms_tensor,
                labels_tensor
            )

            dev_loader = DataLoader(
                dev_dataset,
                batch_size=64,
                shuffle=False
            )

            assert len(dev_loader) == 85

            score = evaluate_efficientnet(
                model,
                dev_loader,
                device
            )

            saved_score = checkpoint["dev_macro_f1"]

            print(f"Calculated macro F1: {score:.6f}")
            print(f"Saved macro F1:      {saved_score:.6f}")
            print(
                f"Difference:          "
                f"{abs(score - saved_score):.8f}"
            )

            if abs(score - saved_score) < 0.0001:
                print("PASS: Checkpoint evaluation verified!")
            else:
                print(
                    "WARNING: Evaluation differs from "
                    "the original checkpoint score."
                )


    # TEST 6: Train EfficientNet-B0

    if args.test == "train":

        print("Starting EfficientNet-B0 training...")

        start = time.perf_counter()

        best_f1 = train_efficientnet(
            device=device,
            feature_count=args.features,
            epochs=args.epochs,
            batch_size=64
        )

        elapsed = time.perf_counter() - start

        print(
            f"Training completed. "
            f"Best macro F1: {best_f1:.6f}"
        )

        print(
            f"Total training time: {elapsed:.2f} seconds"
        )

    print("Selected tests completed.")

