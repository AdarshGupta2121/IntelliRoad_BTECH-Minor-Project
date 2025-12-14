from sklearn.metrics import accuracy_score, classification_report
import joblib
import numpy as np

data = np.load("features/vit_features.npy", allow_pickle=True).item()
X, y = data["X"], data["y"]

models = {
    "SVM": joblib.load("models/svm_model.pkl"),
    "Random Forest": joblib.load("models/rf_model.pkl"),
    "Logistic Regression": joblib.load("models/lr_model.pkl")
}

for name, model in models.items():
    y_pred = model.predict(X)
    print(f"\n📊 {name} Results")
    print("Accuracy:", accuracy_score(y, y_pred))
    print(classification_report(y, y_pred))
