"""
Training script for subject-specific hand gesture recognition (HGR)
using MobileNetV3-Large and CLAHE-preprocessed forearm B-mode ultrasound images.

Expected directory structure (round-level split):
    ./data/Subject_1/
        ├── Train/  (Round 1: 10 gesture class subfolders)
        └── Val/    (Round 2: 10 gesture class subfolders)
"""

import os

# Workaround for OpenMP runtime conflict on Windows environments
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import time
from datetime import datetime

import cv2
import numpy as np
import scipy.io
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


class CLAHETransform:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE) to grayscale images."""

    def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8)):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def __call__(self, img):
        img_np = np.array(img)
        if len(img_np.shape) == 3:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit,
            tileGridSize=self.tile_grid_size
        )
        img_clahe = clahe.apply(img_np)
        return Image.fromarray(img_clahe)


def train_model():
    # ==================== Configuration ====================
    root_dir = "./data/Subject_1"
    save_dir = "./outputs/Subject_1"
    os.makedirs(save_dir, exist_ok=True)

    best_model_path = os.path.join(save_dir, "best_model.pth")
    log_save_path = os.path.join(save_dir, "training_log.mat")
    train_dir = os.path.join(root_dir, "Train")
    val_dir = os.path.join(root_dir, "Val")

    batch_size = 32
    num_epochs = 20
    learning_rate = 0.001
    num_workers = 2  # Set to 0 if multiprocessing issues occur on Windows

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ==================== Data Preprocessing ====================
    # Pipeline: 1-ch grayscale -> CLAHE -> 3-ch replication -> (augmentation for Train) -> Resize -> Normalize
    data_transforms = {
        "Train": transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            CLAHETransform(clip_limit=2.0, tile_grid_size=(8, 8)),
            transforms.Grayscale(num_output_channels=3),
            transforms.RandomRotation(degrees=15, fill=0),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), fill=0),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ]),
        "Val": transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            CLAHETransform(clip_limit=2.0, tile_grid_size=(8, 8)),
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ]),
    }

    # ==================== Data Loading ====================
    image_datasets = {
        "Train": datasets.ImageFolder(train_dir, data_transforms["Train"]),
        "Val": datasets.ImageFolder(val_dir, data_transforms["Val"]),
    }

    dataloaders = {
        "Train": DataLoader(
            image_datasets["Train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        ),
        "Val": DataLoader(
            image_datasets["Val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ),
    }

    dataset_sizes = {x: len(image_datasets[x]) for x in ["Train", "Val"]}
    class_names = image_datasets["Train"].classes

    print(f"Classes found ({len(class_names)}): {class_names}")
    print(f"Training samples: {dataset_sizes['Train']}, Validation samples: {dataset_sizes['Val']}")

    # ==================== Model Setup ====================
    print("Initializing pretrained MobileNetV3-Large...")
    model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, len(class_names))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    # ==================== Training Loop ====================
    best_acc = 0.0
    start_time = time.time()

    for epoch in range(num_epochs):
        print("-" * 40)
        current_time = datetime.now().strftime("%H:%M:%S")
        print(f"[{current_time}] Epoch {epoch + 1}/{num_epochs}")

        for phase in ["Train", "Val"]:
            if phase == "Train":
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "Train"):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == "Train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = (running_corrects.double() / dataset_sizes[phase]).item()

            print(f"{phase} Loss: {epoch_loss:.6f} | Acc: {epoch_acc:.6f}")

            if phase == "Train":
                history["train_loss"].append(epoch_loss)
                history["train_acc"].append(epoch_acc)
            else:
                history["val_loss"].append(epoch_loss)
                history["val_acc"].append(epoch_acc)

                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    torch.save(model.state_dict(), best_model_path)
                    print(f">>> Best model updated and saved to: {best_model_path}")

        scheduler.step()

    time_elapsed = time.time() - start_time
    print(f"\nTraining complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s")
    print(f"Best Val Acc: {best_acc:.4f}")

    # ==================== Save Training Log ====================
    scipy.io.savemat(log_save_path, history)
    print(f"Training history saved to: {log_save_path}")
    print("Saved keys: train_loss, train_acc, val_loss, val_acc")


if __name__ == "__main__":
    try:
        train_model()
    except Exception as e:
        print(f"Error during training: {e}")