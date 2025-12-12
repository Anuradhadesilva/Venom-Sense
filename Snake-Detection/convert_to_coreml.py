import torch
import torch.nn as nn
from torchvision import models, datasets
import coremltools as ct
import numpy as np
import os

# --- Config ---
IMG_SIZE = 224
PYTORCH_MODEL_PATH = "models/snake_classifier_best.pth"
COREML_MODEL_PATH = "models/SnakeClassifier.mlpackage"
DATA_DIR = "snake_dataset" 

print(f"Converting {PYTORCH_MODEL_PATH}...")

# 1. Get Classes
train_dir = os.path.join(DATA_DIR, 'train')
if not os.path.exists(train_dir):
    print("Error: Train folder missing.")
    exit()
    
train_ds = datasets.ImageFolder(root=train_dir)
class_labels = train_ds.classes
NUM_CLASSES = len(class_labels)
print(f"Classes: {class_labels}")

# 2. Rebuild Architecture
model = models.mobilenet_v3_large(weights=None)
in_features = model.classifier[0].in_features
model.classifier = nn.Sequential(
    nn.Linear(in_features, 1280),
    nn.Hardswish(),
    nn.Dropout(p=0.2, inplace=True),
    nn.Linear(1280, NUM_CLASSES)
)

# 3. Load Weights
model.load_state_dict(torch.load(PYTORCH_MODEL_PATH, map_location=torch.device('cpu')))
model.eval()

# 4. Normalization Wrapper
class NormalizationWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    def forward(self, x):
        x = x / 255.0
        x = (x - self.mean) / self.std
        return self.model(x)

wrapped_model = NormalizationWrapper(model)
wrapped_model.eval()

# 5. Trace
example_input = torch.rand(1, 3, IMG_SIZE, IMG_SIZE) * 255.0 
traced_model = torch.jit.trace(wrapped_model, example_input)

# 6. Convert
image_input = ct.ImageType(name="image", shape=(1, 3, IMG_SIZE, IMG_SIZE), color_layout=ct.colorlayout.RGB)
coreml_model = ct.convert(
    traced_model,
    inputs=[image_input],
    classifier_config=ct.ClassifierConfig(class_labels),
    convert_to="mlprogram"
)

# 7. Save
coreml_model.save(COREML_MODEL_PATH)
print(f"Saved to {COREML_MODEL_PATH}")

# import torch
# import torch.nn as nn
# from torchvision import models, datasets
# import coremltools as ct
# import numpy as np
# import os

# # --- Configuration ---
# IMG_SIZE = 224
# # Path to your trained PyTorch model
# PYTORCH_MODEL_PATH = "models/snake_classifier_best.pth"
# # Path to save the Core ML model (using .mlpackage extension)
# COREML_MODEL_PATH = "models/SnakeClassifier.mlpackage"
# DATA_DIR = "snake_dataset" 

# print(f"Starting conversion for {PYTORCH_MODEL_PATH}...")

# # --- 1. Get Class Names ---
# train_dir = os.path.join(DATA_DIR, 'train')
# if not os.path.exists(train_dir):
#     print(f"Error: Train folder not found at {train_dir}")
#     exit()

# train_ds = datasets.ImageFolder(root=train_dir)
# class_labels = train_ds.classes
# NUM_CLASSES = len(class_labels)
# print(f"Found {NUM_CLASSES} classes: {class_labels}")

# # --- 2. Re-build PyTorch model architecture ---
# print("Building MobileNetV3 architecture...")
# model = models.mobilenet_v3_large(weights=None)
# in_features = model.classifier[0].in_features
# model.classifier = nn.Sequential(
#     nn.Linear(in_features, 1280),
#     nn.Hardswish(),
#     nn.Dropout(p=0.2, inplace=True),
#     nn.Linear(1280, NUM_CLASSES)
# )

# # --- 3. Load your trained weights ---
# # Force load to CPU to ensure stability during export
# model.load_state_dict(torch.load(PYTORCH_MODEL_PATH, map_location=torch.device('cpu')))
# model.eval() 
# print("Loaded trained weights.")

# # --- 4. Define Normalization Wrapper ---
# class NormalizationWrapper(nn.Module):
#     def __init__(self, model):
#         super().__init__()
#         self.model = model
#         self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
#         self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        
#     def forward(self, x):
#         # 1. Convert 0-255 image to 0-1
#         x = x / 255.0
#         # 2. Normalize using ImageNet mean/std
#         x = (x - self.mean) / self.std
#         # 3. Pass to the actual model
#         return self.model(x)

# # Wrap your loaded model
# wrapped_model = NormalizationWrapper(model)
# wrapped_model.eval()

# # --- 5. Trace the model ---
# print("Tracing model...")
# # Simulate a "raw" image input (0-255)
# example_input = torch.rand(1, 3, IMG_SIZE, IMG_SIZE) * 255.0 
# traced_model = torch.jit.trace(wrapped_model, example_input)
# print("Model traced.")

# # --- 6. Define Core ML Input ---
# image_input = ct.ImageType(
#     name="image",
#     shape=(1, 3, IMG_SIZE, IMG_SIZE),
#     color_layout=ct.colorlayout.RGB
# )

# # --- 7. Convert to Core ML ---
# print("Converting model to Core ML...")
# # We explicitly set convert_to="mlprogram" which is the default for new versions
# # This requires saving as .mlpackage
# coreml_model = ct.convert(
#     traced_model,
#     inputs=[image_input],
#     classifier_config=ct.ClassifierConfig(class_labels),
#     convert_to="mlprogram" 
# )

# # --- 8. Set Metadata ---
# coreml_model.author = "Sri Lanka Snake ID Project"
# coreml_model.license = "Personal Use"
# coreml_model.short_description = "Identifies 7 snake classes."
# coreml_model.input_description["image"] = "Input image to be classified."
# coreml_model.output_description["classLabel"] = "Predicted snake species."

# # --- 9. Save ---
# # Ensure models directory exists (it should, since we read .pth from it)
# os.makedirs(os.path.dirname(COREML_MODEL_PATH), exist_ok=True)

# coreml_model.save(COREML_MODEL_PATH)
# print(f"\nSUCCESS! Model saved to {COREML_MODEL_PATH}")
# print("You can now drag this file (it looks like a folder) into your Xcode project.")