import cv2
import torch
from transformers import ViTModel
from torchvision import transforms
from PIL import Image
import joblib
import numpy as np

model = ViTModel.from_pretrained("google/vit-base-patch16-224")
model.eval()

classifier = joblib.load("models/svm_model.pkl")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
])

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    img = transform(img).unsqueeze(0)

    with torch.no_grad():
        features = model(img).last_hidden_state[:, 0, :].numpy()

    prediction = classifier.predict(features)[0]
    cv2.putText(frame, prediction, (30,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("IntelliRoad Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
