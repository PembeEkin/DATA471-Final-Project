from features import DATA_DIR, process_images, extract_features
import numpy as np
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
        if self.feature_count >= 0:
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







if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--test",
        choices=["cnn", "loader", "rf"],
        default="cnn"
    )

    parser.add_argument(
        "--features",
        type=int,
        choices=[0, 24, 240],
        default=24
    )

    args = parser.parse_args()


    # TEST 1: EfficientNet architecture
    if args.test == "cnn":

        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


        model = EfficientNetClassifier(
            feature_count=args.features
        ).to(device)

        model.eval()

        # Simulate two RGB satellite images
        images = torch.randint(
            0, 256,
            (2, 64, 64, 3),
            dtype=torch.uint8
        )

        # Simulate histogram features
        histograms = torch.rand(2, args.features)

        # Prepare RGB images for the network
        prepared_images = prepare_image_batch(images, device)
        histograms = histograms.to(device)
        print("Image shape:", prepared_images.shape)
        

        with torch.no_grad():
            outputs = model(prepared_images, histograms)

        print("Prepared images:", prepared_images.shape)
        print("Histograms:", histograms.shape)
        print("CNN outputs:", outputs.shape)

        assert outputs.shape == (2, 10)
        assert torch.isfinite(outputs).all()

        print("EfficientNet architecture test passed!")

    # TEST 2: CNN dataset loading
    elif args.test == "loader":

        images, histograms, labels = load_cnn_dataset(
            "train",
            feature_count=args.features
        )

        print("Images:", images.shape)
        print("Histograms:", histograms.shape)
        print("Labels:", labels.shape)

        assert images.shape == (18900, 64, 64, 3)
        assert histograms.shape == (18900, args.features)
        assert labels.shape == (18900,)

        print("CNN dataset loading test passed!")


    # TEST 3: Random Forest
    elif args.test == "rf":

        X_train, y_train = load_dataset("train")
        X_dev, y_dev = load_dataset("dev")

        print("Training features:", X_train.shape)
        print("Development features:", X_dev.shape)

        start = time.perf_counter()

        trained_model = train_model(X_train, y_train)

        score = evaluate_model(trained_model, X_dev, y_dev)

        model_path = Path(__file__).parent / "random_forest_model_240.joblib"

        joblib.dump(trained_model, model_path, compress=3)

        loaded_model = joblib.load(model_path)

        assert np.array_equal(
            loaded_model.predict(X_dev),
            trained_model.predict(X_dev)
        )

        elapsed = time.perf_counter() - start

        print(f"Random Forest macro F1: {score:.4f}")
        print(f"Saved model: {model_path}")
        print(f"Completed in {elapsed:.2f} seconds")
