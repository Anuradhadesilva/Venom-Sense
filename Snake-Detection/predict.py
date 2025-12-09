import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms, datasets
from PIL import Image
import os

# Device
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using device: Apple MPS GPU")
else:
    device = torch.device("cpu")
    print(f"Using device: {device}")

def build_eval_transform(img_size=224):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

def load_model(num_classes, checkpoint_path, device):
    model = models.mobilenet_v3_large(weights=None)
    in_features = model.classifier[0].in_features
    model.classifier = nn.Sequential(
        nn.Linear(in_features, 1280),
        nn.Hardswish(),
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(1280, num_classes)
    )
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def predict_image(path, model, transform, class_names, device):
    img = Image.open(path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1).cpu().numpy().squeeze()
        idx = probs.argmax()
    return class_names[idx], float(probs[idx])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_path", type=str, required=True, help="Path to one image.")
    ap.add_argument("--data_dir",   type=str, default="snake_dataset", help="Path to data to get class names")
    ap.add_argument("--checkpoint", type=str, default="models/snake_classifier_best.pth")
    ap.add_argument("--img_size",   type=int, default=224)
    args = ap.parse_args()

    # Get class names from the 'train' folder
    try:
        train_ds = datasets.ImageFolder(root=os.path.join(args.data_dir, 'train'))
        class_names = train_ds.classes
        print(f"Loaded classes: {class_names}")
    except Exception as e:
        print(f"Error loading classes from {args.data_dir}/train: {e}")
        exit()

    model = load_model(len(class_names), args.checkpoint, device)
    transform = build_eval_transform(img_size=args.img_size)

    try:
        label, conf = predict_image(args.image_path, model, transform, class_names, device)
        print(f"\n--- Prediction ---")
        print(f"Image: {args.image_path}")
        print(f"Result: {label}")
        print(f"Confidence: {conf:.2%}")
    except Exception as e:
        print(f"Error predicting {args.image_path}: {e}")