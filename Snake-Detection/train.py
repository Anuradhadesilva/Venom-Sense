import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader

# --- Device Setup ---
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using device: Apple MPS GPU")
else:
    device = torch.device("cpu")
    print(f"Using device: {device}")

# --- Transforms ---
def build_transforms(img_size=224, augment=True):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    if augment:
        transform_train = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        transform_train = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    transform_eval = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    
    return transform_train, transform_eval

# --- Data Loaders ---
def get_loaders(data_dir, t_train, t_eval, batch_size):
    train_dir = os.path.join(data_dir, 'train')
    test_dir = os.path.join(data_dir, 'test')

    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"Train directory not found: {train_dir}")
    
    if not os.path.exists(test_dir):
        print(f"Warning: Test directory not found. Using train data for validation.")
        test_dir = train_dir

    train_dataset = datasets.ImageFolder(root=train_dir, transform=t_train)
    val_dataset = datasets.ImageFolder(root=test_dir, transform=t_eval)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    
    print(f"Classes found: {train_dataset.classes}")
    return train_loader, val_loader, train_dataset.classes

# --- Utils ---
def save_checkpoint(model, path):
    torch.save(model.state_dict(), path)

# --- Main Training Function ---
def train(data_dir, epochs, batch_size, lr, img_size, checkpoint_path):
    t_train, t_eval = build_transforms(img_size=img_size, augment=True)
    train_loader, val_loader, class_names = get_loaders(data_dir, t_train, t_eval, batch_size)
    
    num_classes = len(class_names)
    print(f"Training on {num_classes} classes.")

    # Load MobileNetV3
    weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V1
    model = models.mobilenet_v3_large(weights=weights)

    # Replace Head
    in_features = model.classifier[0].in_features
    model.classifier = nn.Sequential(
        nn.Linear(in_features, 1280),
        nn.Hardswish(),
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(1280, num_classes)
    )
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=2, factor=0.1)

    best_val_acc = 0.0
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    print("Starting training...")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        
        train_loss = running_loss / len(train_loader)

        model.eval()
        correct, total = 0, 0
        running_val_loss = 0.0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                running_val_loss += loss.item()
                preds = outputs.argmax(dim=1)
                total += labels.size(0)
                correct += (preds == labels).sum().item()
        
        val_loss = running_val_loss / len(val_loader)
        val_acc = correct / total if total else 0.0
        
        scheduler.step(val_loss)
        lr_curr = optimizer.param_groups[0]['lr']
        
        print(f"Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | LR: {lr_curr:.6f}")

        if val_acc > best_val_acc:
            save_checkpoint(model, checkpoint_path)
            best_val_acc = val_acc
            print(f"  ✔ Saved best model.")

    print(f"Done. Best Acc: {best_val_acc:.4f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="snake_dataset")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--checkpoint", type=str, default="models/snake_classifier_best.pth")
    args = ap.parse_args()
    train(args.data_dir, args.epochs, args.batch_size, args.lr, args.img_size, args.checkpoint)

#old one
# import os
# import argparse
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torchvision import models, transforms, datasets
# from torch.utils.data import DataLoader, random_split

# # --- Device Setup ---
# if torch.backends.mps.is_available():
#     device = torch.device("mps")
#     print("Using device: Apple MPS GPU")
# else:
#     device = torch.device("cpu")
#     print(f"Using device: {device}")

# # --- Transforms ---
# def build_transforms(img_size=224, augment=True):
#     mean = [0.485, 0.456, 0.406]
#     std  = [0.229, 0.224, 0.225]

#     # Training transform (with or without augmentation)
#     if augment:
#         transform_train = transforms.Compose([
#             transforms.Resize((img_size, img_size)),
#             transforms.RandomHorizontalFlip(),
#             transforms.RandomRotation(15),
#             transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
#             transforms.ToTensor(),
#             transforms.Normalize(mean, std),
#         ])
#     else:
#         transform_train = transforms.Compose([
#             transforms.Resize((img_size, img_size)),
#             transforms.ToTensor(),
#             transforms.Normalize(mean, std),
#         ])

#     # Evaluation transform (always no augmentation)
#     transform_eval = transforms.Compose([
#         transforms.Resize((img_size, img_size)),
#         transforms.ToTensor(),
#         transforms.Normalize(mean, std),
#     ])
    
#     # Return BOTH transforms as a tuple
#     return transform_train, transform_eval

# # --- Data Loaders ---
# def get_loaders(data_dir, t_train, t_eval, batch_size):
#     train_dir = os.path.join(data_dir, 'train')
#     test_dir = os.path.join(data_dir, 'test')

#     if not os.path.exists(train_dir):
#         raise FileNotFoundError(f"Train directory not found: {train_dir}")
#     if not os.path.exists(test_dir):
#         # Fallback: if 'test' doesn't exist, check for 'val' or split train
#         if os.path.exists(os.path.join(data_dir, 'val')):
#              test_dir = os.path.join(data_dir, 'val')
#         else:
#              print(f"Warning: Test directory not found at {test_dir}. Using train data for validation (not recommended).")
#              test_dir = train_dir

#     # ImageFolder expects structure: root/class_name/image.jpg
#     train_dataset = datasets.ImageFolder(root=train_dir, transform=t_train)
#     val_dataset = datasets.ImageFolder(root=test_dir, transform=t_eval)
    
#     train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
#     val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
#     # .classes is a list of the class names (folder names) found by ImageFolder
#     print(f"Classes: {train_dataset.classes}")
#     return train_loader, val_loader, train_dataset.classes

# # --- Utils ---
# def save_checkpoint(model, path):
#     torch.save(model.state_dict(), path)

# # --- Main Training Function ---
# def train(
#     data_dir="snake_dataset",
#     epochs=25, # Increased epochs for better accuracy
#     batch_size=16,
#     lr=1e-4,
#     img_size=224,
#     checkpoint_path="models/snake_classifier_best.pth",
# ):
#     # This line caused the error. Now build_transforms returns a tuple (train, eval)
#     t_train, t_eval = build_transforms(img_size=img_size, augment=True)
    
#     train_loader, val_loader, class_names = get_loaders(data_dir, t_train, t_eval, batch_size)
    
#     num_classes = len(class_names)
#     print(f"Number of classes: {num_classes}")
#     if num_classes != 7:
#         print(f"WARNING: Found {num_classes} classes, but expected 7. Check your '{data_dir}/train' folders.")

#     # Load MobileNetV3, pre-trained on ImageNet
#     weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V1
#     model = models.mobilenet_v3_large(weights=weights)

#     # Replace the final classifier layer for our number of classes
#     in_features = model.classifier[0].in_features
#     model.classifier = nn.Sequential(
#         nn.Linear(in_features, 1280),
#         nn.Hardswish(),
#         nn.Dropout(p=0.2, inplace=True),
#         nn.Linear(1280, num_classes) # Output layer for 7 classes
#     )
#     model.to(device)

#     criterion = nn.CrossEntropyLoss()
#     optimizer = optim.Adam(model.parameters(), lr=lr)
    
#     # Learning rate scheduler - Removed 'verbose=True' to fix TypeError
#     scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=2, factor=0.1)

#     best_val_acc = 0.0
#     os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

#     for epoch in range(1, epochs + 1):
#         # --- Training Phase ---
#         model.train()
#         running_loss = 0.0
#         for imgs, labels in train_loader:
#             imgs, labels = imgs.to(device), labels.to(device)
#             optimizer.zero_grad()
#             outputs = model(imgs)
#             loss = criterion(outputs, labels)
#             loss.backward()
#             optimizer.step()
#             running_loss += loss.item()
#         train_loss = running_loss / len(train_loader)

#         # --- Validation Phase ---
#         model.eval()
#         correct, total = 0, 0
#         running_val_loss = 0.0
#         with torch.no_grad():
#             for imgs, labels in val_loader:
#                 imgs, labels = imgs.to(device), labels.to(device)
#                 outputs = model(imgs)
#                 loss = criterion(outputs, labels)
#                 running_val_loss += loss.item()
#                 preds = outputs.argmax(dim=1)
#                 total += labels.size(0)
#                 correct += (preds == labels).sum().item()
        
#         val_loss = running_val_loss / len(val_loader)
#         val_acc = correct / total if total else 0.0
        
#         scheduler.step(val_loss) # Step scheduler on validation loss

#         print(f"Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

#         if val_acc > best_val_acc:
#             save_checkpoint(model, checkpoint_path)
#             best_val_acc = val_acc
#             print(f"  ✔ Saved best model (val_acc={val_acc:.4f}) to {checkpoint_path}")

#     print(f"Training complete. Best validation accuracy: {best_val_acc:.4f}")

# if __name__ == "__main__":
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--data_dir", type=str, default="snake_dataset", help="Path to the 'snake_dataset' folder")
#     ap.add_argument("--epochs", type=int, default=25)
#     ap.add_argument("--batch_size", type=int, default=16)
#     ap.add_argument("--lr", type=float, default=1e-4)
#     ap.add_argument("--img_size", type=int, default=224)
#     ap.add_argument("--checkpoint", type=str, default="models/snake_classifier_best.pth")
#     args = ap.parse_args()
#     train(args.data_dir, args.epochs, args.batch_size, args.lr, args.img_size, args.checkpoint)