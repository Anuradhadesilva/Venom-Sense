import argparse
import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import numpy as np
import os

# Device setup
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using device: Apple MPS GPU")
else:
    device = torch.device("cpu")
    print(f"Using device: {device}")

def build_eval_transform(img_size=224):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

def evaluate(data_dir="snake_dataset", checkpoint_path="models/snake_classifier_best.pth", batch_size=16, img_size=224):
    test_data_dir = os.path.join(data_dir, 'test')
    if not os.path.exists(test_data_dir):
        print(f"Error: 'test' folder not found at {test_data_dir}")
        return

    print(f"Loading test data from: {test_data_dir}")
    t_eval = build_eval_transform(img_size=img_size)
    test_ds = datasets.ImageFolder(root=test_data_dir, transform=t_eval)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=4)
    
    class_names = test_ds.classes
    num_classes = len(class_names)
    print(f"Found {num_classes} classes: {class_names}")

    # Load model architecture (must match train_snakes.py)
    model = models.mobilenet_v3_large(weights=None)
    in_features = model.classifier[0].in_features
    model.classifier = nn.Sequential(
        nn.Linear(in_features, 1280),
        nn.Hardswish(),
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(1280, num_classes)
    )
    
    # Load trained weights
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds)
    accuracy = accuracy_score(all_labels, all_preds)

    print("\n--- Evaluation Results ---")
    print("Confusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names, digits=4, zero_division=0))
    print(f"\nTotal Test Accuracy: {accuracy:.4f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="snake_dataset")
    ap.add_argument("--checkpoint", type=str, default="models/snake_classifier_best.pth")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--img_size", type=int, default=224)
    args = ap.parse_args()
    evaluate(args.data_dir, args.checkpoint, args.batch_size, args.img_size)