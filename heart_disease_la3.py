import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.models import Sequential


# Reproducibility and the outputs
np.random.seed(42)
tf.random.set_seed(42)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# 2) Load UCI Heart Disease
# Dataset link:
# https://archive.ics.uci.edu/dataset/45/heart+disease

heart_disease = fetch_ucirepo(id=45)

X = heart_disease.data.features.copy()
y = heart_disease.data.targets.copy()

print("\nDataset overview:")
metadata = heart_disease.metadata
for key in ["name", "num_instances", "num_features", "target_col", "has_missing_values"]:
    print(f"{key}: {metadata.get(key)}")

print("\nFeature and target schema:")
print(heart_disease.variables)

print("\nNotes about this dataset:")
print("- UCI entry has 76 attributes in total, but standard experiments use 14.")
print("- Cleveland processed file is the common ML subset.")
print("- Target 'num' is 0..4 and is usually converted to binary presence/absence.")

print("\nFeature matrix shape:", X.shape)
print("Feature columns:", list(X.columns))
print("\nFirst five rows of features:")
print(X.head())
print("\nMissing values by column (before cleanup):")
print(X.isna().sum())
print("\nColumn data types (before cleanup):")
print(X.dtypes)


# 3) Target processing
# Standard binary setup:
# 0 = no disease
# 1,2,3,4 = disease present
if isinstance(y, pd.DataFrame):
    y = y.iloc[:, 0]

print("\nTarget distribution before conversion (raw values):")
print(y.value_counts(dropna=False).sort_index())

y = pd.to_numeric(y, errors="coerce")

print("\nTarget distribution after numeric conversion (0 to 4):")
print(y.value_counts(dropna=False).sort_index())

y_binary = (y > 0).astype(int)

print("\nTarget distribution after binary mapping:")
print(y_binary.value_counts().sort_index().rename(index={0: "No disease", 1: "Disease"}))



# 4) Missing values + feature typing
X = X.replace("?", np.nan)

for col in X.columns:
    if X[col].dtype == "object":
        try:
            X[col] = pd.to_numeric(X[col])
        except (ValueError, TypeError):
            pass

categorical_cols = [
    c for c in ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"] if c in X.columns
]
numeric_cols = [c for c in X.columns if c not in categorical_cols]

print("\nCategorical feature columns:", categorical_cols)
print("Numeric feature columns:", numeric_cols)


# 5) Split: train/val/test (70/15/15)
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X,
    y_binary,
    test_size=0.15,
    random_state=42,
    stratify=y_binary,
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.1765,  # 0.1765 of 85% ~= 15% of total
    random_state=42,
    stratify=y_train_full,
)

print("\nData split summary:")
print("Training set:", X_train.shape, y_train.shape)
print("Validation set:", X_val.shape, y_val.shape)
print("Test set:", X_test.shape, y_test.shape)


# 6) Preprocessing
numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, categorical_cols),
    ]
)

X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

if hasattr(X_train_processed, "toarray"):
    X_train_processed = X_train_processed.toarray()
    X_val_processed = X_val_processed.toarray()
    X_test_processed = X_test_processed.toarray()


# 7) TensorFlow/Keras model
input_dim = X_train_processed.shape[1]

model = Sequential(
    [
        Input(shape=(input_dim,)),
        Dense(32, activation="relu"),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dropout(0.2),
        Dense(1, activation="sigmoid"),
    ]
)

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])


# 8) Train with early stopping
early_stopping = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)

history = model.fit(
    X_train_processed,
    y_train,
    validation_data=(X_val_processed, y_val),
    epochs=100,
    batch_size=16,
    callbacks=[early_stopping],
    verbose=1,
)


# 9) Training curves
plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "loss_curve.png"), dpi=150)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Val Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "accuracy_curve.png"), dpi=150)
plt.close()


# 10) Test evaluation
test_loss, test_accuracy = model.evaluate(X_test_processed, y_test, verbose=0)
y_prob = model.predict(X_test_processed).ravel()
y_pred = (y_prob >= 0.5).astype(int)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
cm = confusion_matrix(y_test, y_pred)

print("\nTest set performance:")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy (Keras): {test_accuracy:.4f}")
print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1-score:  {f1:.4f}")
print("\nConfusion matrix:")
print(cm)
print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=["No Disease", "Disease"], zero_division=0))


# 11) Additional evaluation plots
# Confusion matrix heatmap
plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.colorbar()
tick_labels = ["No Disease", "Disease"]
tick_positions = np.arange(len(tick_labels))
plt.xticks(tick_positions, tick_labels)
plt.yticks(tick_positions, tick_labels)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=150)
plt.close()

# ROC curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"ROC AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random baseline")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "roc_curve.png"), dpi=150)
plt.close()

# Precision-Recall curve
prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_prob)
pr_auc = auc(rec_curve, prec_curve)

plt.figure(figsize=(7, 5))
plt.plot(rec_curve, prec_curve, label=f"PR AUC = {pr_auc:.3f}")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "precision_recall_curve.png"), dpi=150)
plt.close()

# Predicted probability distribution by true class
y_test_np = np.asarray(y_test)
plt.figure(figsize=(7, 5))
plt.hist(y_prob[y_test_np == 0], bins=12, alpha=0.7, label="True: No Disease")
plt.hist(y_prob[y_test_np == 1], bins=12, alpha=0.7, label="True: Disease")
plt.axvline(0.5, color="red", linestyle="--", label="Threshold = 0.5")
plt.xlabel("Predicted Probability (Disease)")
plt.ylabel("Count")
plt.title("Prediction Probability Distribution")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "prediction_probability_distribution.png"), dpi=150)
plt.close()


# 12) Save outputs
pd.DataFrame(
    {
        "Actual": y_test.values,
        "Predicted_Prob": y_prob,
        "Predicted_Class": y_pred,
    }
).to_csv(os.path.join(RESULTS_DIR, "test_predictions.csv"), index=False)

with open(os.path.join(RESULTS_DIR, "model_summary.txt"), "w", encoding="utf-8") as f:
    f.write("Heart Disease Deep Learning TensorFlow with Keras\n")
    f.write(f"Input dimension: {input_dim}\n")
    f.write(f"Test Loss: {test_loss:.4f}\n")
    f.write(f"Accuracy: {acc:.4f}\n")
    f.write(f"Precision: {prec:.4f}\n")
    f.write(f"Recall: {rec:.4f}\n")
    f.write(f"F1-score: {f1:.4f}\n\n")
    f.write("Confusion Matrix:\n")
    f.write(np.array2string(cm))
    f.write("\n\nClassification Report:\n")
    f.write(classification_report(y_test, y_pred, target_names=["No Disease", "Disease"], zero_division=0))

print(f"\nDone. All outputs were saved to: {RESULTS_DIR}")
