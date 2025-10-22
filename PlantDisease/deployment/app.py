# deployment.py

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import streamlit as st
import os
import json

# -------------------------------
# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------
# Redefine BaselineCNN
class BaselineCNN(nn.Module):
    def __init__(self, num_classes):
        super(BaselineCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

# -------------------------------
# Get model
def get_model(model_name, num_classes, pretrained=True):
    if model_name == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif model_name == "mobilenet_v2":
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif model_name == "baseline":
        model = BaselineCNN(num_classes)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    return model.to(device)

# -------------------------------
# Load all models dynamically
def load_models(num_classes, models_folder="models"):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    models_folder = os.path.join(script_dir, models_folder)

    if not os.path.exists(models_folder):
        raise FileNotFoundError(f"Models folder not found: {models_folder}")

    models_dict = {}
    files = os.listdir(models_folder)

    mapping = {
        "baseline": None,
        "resnet50": None,
        "efficientnet_b0": None,
        "mobilenet_v2": None
    }

    # Match filenames dynamically
    for f in files:
        f_lower = f.lower()
        for key in mapping:
            if key in f_lower:
                mapping[key] = f
                break

    # Load models
    for model_name, filename in mapping.items():
        if filename is None:
            print(f"⚠️ Warning: No file found for {model_name}")
            continue
        model = get_model(model_name, num_classes)
        path = os.path.join(models_folder, filename)
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        models_dict[model_name] = model
        print(f"✅ Loaded {model_name} from {filename}")

    return models_dict

# -------------------------------
# Load classes dynamically
def load_classes(classes_file="classes.json"):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    classes_path = os.path.join(script_dir, classes_file)

    if not os.path.exists(classes_path):
        raise FileNotFoundError(f"Classes file not found: {classes_path}")

    with open(classes_path, "r") as f:
        classes = json.load(f)
    return classes

# -------------------------------
# Image transform
def preprocess_image(image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    return transform(image).unsqueeze(0).to(device)

# -------------------------------
# Predict
def predict(models_dict, image, classes):
    img_tensor = preprocess_image(image)
    results = {}
    for name, model in models_dict.items():
        with torch.no_grad():
            output = model(img_tensor)
            probs = torch.softmax(output, dim=1)
            conf, pred_idx = torch.max(probs, 1)
            results[name] = {"class": classes[pred_idx.item()], "confidence": conf.item()}
    return results

# -------------------------------
# Streamlit interface
st.title("Plant Disease Classification - Multi-Model Comparison")

uploaded_file = st.file_uploader("Upload a leaf image", type=["jpg","jpeg","png"])
if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_container_width=True)

    # Load classes and models dynamically
    classes = load_classes()       # loads classes.json
    num_classes = len(classes)
    models_dict = load_models(num_classes)

    results = predict(models_dict, img, classes)

    st.subheader("Predictions and Confidence")
    for model_name, result in results.items():
        st.write(f"**{model_name}** → {result['class']} ({result['confidence']*100:.2f}%)")
