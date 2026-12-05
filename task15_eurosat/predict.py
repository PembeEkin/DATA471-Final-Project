# Name: Ekin Alev
# Date: 2026-12-3
# Class: DATA 471
# Assignment: Final Project EuroSAT
# Final EfficientNet-B4 Ensemble Prediction

from pathlib import Path
import argparse
import numpy as np
import torch
from features import DATA_DIR
from sklearn.metrics import f1_score
from train import (
    EfficientNetClassifier,
    prepare_image_batch,
)

MODEL_PATH = (Path(__file__).resolve().parent / "cnn_models" / "eurosat_b4_ensemble_0.973979.pth")

def load_ensemble(model_path, device):

    # Load the packaged checkpoint
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)

    if checkpoint["model_name"] != "efficientnet_b4_probability_ensemble":
        raise ValueError("Incorrect ensemble checkpoint")

    if checkpoint["feature_count"] != 0:
        raise ValueError("Expected image only EfficientNet-B4 models")

    if checkpoint["tta_views"] != 8:
        raise ValueError("Expected 8 view TTA configuration")

    # Reconstruct the original B4 model
    original_model = EfficientNetClassifier(feature_count=0)

    original_model.load_state_dict(checkpoint["original_state_dict"])

    # Reconstruct the fine-tuned B4 model
    finetuned_model = EfficientNetClassifier(feature_count=0)

    finetuned_model.load_state_dict(checkpoint["finetuned_state_dict"])

    # Move both models to the selected device
    original_model = original_model.to(device)
    finetuned_model = finetuned_model.to(device)

    # Disable training behavior
    original_model.eval()
    finetuned_model.eval()

    # Read the saved ensemble weights
    original_weight = checkpoint["original_weight"]
    finetuned_weight = checkpoint["finetuned_weight"]

    if abs(original_weight + finetuned_weight - 1.0) > 1e-6:
        raise ValueError("Ensemble weights must sum to 1")

    return (original_model, finetuned_model, original_weight, finetuned_weight)



def read_batches(input_path, batch_size):
    batch = []
    with open(input_path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            # Read the 12,288 RGB pixel values
            pixels = np.fromstring(line, dtype=np.float32, sep=" ")
            if pixels.size != 12288:
                raise ValueError(
                        f"Line {line_number}: expected 12288 pixels, "
                        f"received {pixels.size}")

            # Check for invalid numerical values
            if not np.all(np.isfinite(pixels)):
                raise ValueError(f"Invalid pixel values on line {line_number}")

            # Check that pixel values are between 0 and 255
            if np.any(pixels < 0) or np.any(pixels > 255):
                raise ValueError(f"Pixel values out of range on line {line_number}")

            # Check that all pixel values are whole numbers
            if np.any(pixels != np.floor(pixels)):
                raise ValueError(f"Non integer pixel values on line {line_number}")

            # Reconstruct the original image
            image = pixels.astype(np.uint8).reshape(64, 64, 3)

            batch.append(image)

            if len(batch) == batch_size:

                yield torch.from_numpy(np.stack(batch))

                batch.clear()

    if batch:
        yield torch.from_numpy(np.stack(batch))



# Apply TTA on the images
# Ensemble the models predictions together
@torch.inference_mode()
def predict_batch(model1, model2, weight1, weight2, images, device):

    # Use the same image preprocessing as training
    images = prepare_image_batch(images, device)

    # Both B4 models use zero histogram features
    histograms = torch.empty((images.shape[0], 0), dtype=torch.float32, device=device)

    # Four rotations
    original = images
    rotated90 = torch.rot90(images, k=1, dims=(2, 3))
    rotated180 = torch.rot90(images, k=2, dims=(2, 3))
    rotated270 = torch.rot90(images, k=3, dims=(2, 3))
    views = [original, rotated90, rotated180, rotated270]

    # Four horizontally flipped rotations
    flippedOrginal = torch.flip(original, dims=(3,))
    flipped90 = torch.flip(rotated90,dims=(3,))
    flipped180 = torch.flip(rotated180,dims=(3,))
    flipped270 = torch.flip(rotated270,dims=(3,))
    flipped_views = [flippedOrginal, flipped90, flipped180, flipped270]
    views.extend(flipped_views)

    # Accumulate class probabilities separately
    total_prob1 = torch.zeros((images.shape[0], 10), device=device)
    total_prob2 = torch.zeros_like(total_prob1)

    for view in views:
        logits1 = model1(view, histograms)
        logits2 = model2(view, histograms)
        total_prob1 += torch.softmax(logits1, dim=1)
        total_prob2 += torch.softmax(logits2, dim=1)

    # Average across eight views
    avg1 = total_prob1 / len(views)
    avg2 = total_prob2 / len(views)

    ensemble_probs = (weight1 * avg1 + weight2 * avg2)
    predictions = ensemble_probs.argmax(dim=1)

    return predictions.cpu().tolist()


def predict_file(input_path, output_path, model_path, device, batch_size):

    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    model1, model2, weight1, weight2, = load_ensemble(model_path, device)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    prediction_count = 0

    with output_path.open("w", encoding="utf-8", newline="\n") as output_file:  
        for images in read_batches(input_path, batch_size):
            predictions = predict_batch(model1, model2, weight1, 
                                        weight2, images, device)
            for prediction in predictions:
                output_file.write(f"{prediction}\n")

            prediction_count += len(predictions)

            # Print progress every 400 images
            if prediction_count % 500 == 0:
                print(f"Processed {prediction_count} images", flush=True)

        if prediction_count == 0:
            raise ValueError("Input file contains no images")

    print(f"Wrote {prediction_count} predictions")
    print(f"Output: {output_path}")

    return prediction_count


def main():

    parser = argparse.ArgumentParser(description="Final EuroSAT EfficientNet-B4 ensemble predictor")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path)
    source.add_argument("--split", choices=["train", "dev"])
    parser.add_argument("--output", type=Path, default=Path("task15.CT"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--labels", type=Path, default=None)

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    device = torch.device(args.device)

    input_path = (DATA_DIR / f"{args.split}.X" 
                  if args.split else args.input)

    model_path = MODEL_PATH

    count = predict_file( input_path, args.output, model_path, device, args.batch_size)

    # Development evaluation 
    label_path = args.labels

    if label_path is None and args.split:
        label_path = DATA_DIR / f"{args.split}.CT"

    if label_path is not None:

        true_labels = np.loadtxt(label_path, dtype=int, ndmin=1)
        predictions = np.loadtxt(args.output, dtype=int, ndmin=1)

        if len(true_labels) != count:
            raise ValueError("Prediction count does not match labels")

        score = f1_score(true_labels, predictions, average="macro")

        print(f"Development macro F1: {score:.6f}")


if __name__ == "__main__":
    main()

