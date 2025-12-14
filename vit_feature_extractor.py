import torch
import numpy as np
from torchvision import transforms
from PIL import Image
import os
from transformers import ViTModel

# Load pretrained ViT
model = ViTModel.from_pretrained("google/vit-base-patch16-224")
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
])

def extract_features(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(image)
    return outputs.last_hidden_state[:, 0, :].numpy()  # CLS token

X, y = [], []
dataset_path = "data/train"

labels = os.listdir(dataset_path)

for label in labels:
    for img in os.listdir(os.path.join(dataset_path, label)):
        path = os.path.join(dataset_path, label, img)
        X.append(extract_features(path)[0])
        y.append(label)

np.save("features/vit_features.npy", {"X": X, "y": y})
print("✅ ViT Feature Extraction Completed")
