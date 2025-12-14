import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import joblib

data = np.load("features/vit_features.npy", allow_pickle=True).item()
X, y = data["X"], data["y"]

# SVM
svm = SVC(kernel='rbf', probability=True)
svm.fit(X, y)
joblib.dump(svm, "models/svm_model.pkl")

# Random Forest
rf = RandomForestClassifier(n_estimators=100)
rf.fit(X, y)
joblib.dump(rf, "models/rf_model.pkl")

# Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X, y)
joblib.dump(lr, "models/lr_model.pkl")

print("✅ ML Models Trained & Saved")
