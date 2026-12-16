
from pathlib import Path
import urllib.request
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve
)
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv1D,
    MaxPooling1D,
    GlobalMaxPooling1D,
    Dense,
    Dropout,
    BatchNormalization
)
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

warnings.filterwarnings("ignore")

# ==========================================================
# NETWORK INTRUSION DETECTION USING DEEP LEARNING
# DATASET: UNSW-NB15
# MODEL: 1D CONVOLUTIONAL NEURAL NETWORK
# ==========================================================

print("=" * 65)
print("NETWORK INTRUSION DETECTION USING DEEP LEARNING")
print("UNSW-NB15 DATASET")
print("=" * 65)

# ----------------------------------------------------------
# STEP 1: CREATE DATASET FOLDER AND DOWNLOAD CSV FILES
# ----------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
DATA_DIR.mkdir(exist_ok=True)

TRAIN_FILE = DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_FILE = DATA_DIR / "UNSW_NB15_testing-set.csv"

TRAIN_URL = (
    "https://huggingface.co/datasets/Mouwiya/UNSW-NB15/"
    "resolve/main/UNSW_NB15_training-set.csv"
)

TEST_URL = (
    "https://huggingface.co/datasets/Mouwiya/UNSW-NB15-small/"
    "resolve/main/UNSW_NB15_testing-set.csv"
)


def download_dataset(url, destination):
    if destination.exists() and destination.stat().st_size > 1000:
        print(f"Already downloaded: {destination.name}")
        return

    print(f"\nDownloading {destination.name}...")
    try:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0"}
        )

        with urllib.request.urlopen(request, timeout=180) as response:
            with open(destination, "wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)

        if destination.stat().st_size < 1000:
            raise ValueError("Downloaded file is unexpectedly small.")

        print(f"Downloaded successfully: {destination.name}")

    except Exception as error:
        if destination.exists():
            destination.unlink()

        raise RuntimeError(
            f"Could not download {destination.name}.\n"
            "Check your internet connection and run the program again.\n"
            f"Download error: {error}"
        )


download_dataset(TRAIN_URL, TRAIN_FILE)
download_dataset(TEST_URL, TEST_FILE)

print("\nBoth dataset files are available.")

# ----------------------------------------------------------
# STEP 2: LOAD DATASETS
# ----------------------------------------------------------

print("\nSTEP 2: Loading datasets...")

train_df = pd.read_csv(TRAIN_FILE, low_memory=False)
test_df = pd.read_csv(TEST_FILE, low_memory=False)

# Clean column names
train_df.columns = train_df.columns.str.strip().str.lower()
test_df.columns = test_df.columns.str.strip().str.lower()

print("Training dataset shape:", train_df.shape)
print("Testing dataset shape:", test_df.shape)

# ----------------------------------------------------------
# STEP 3: CHECK REQUIRED COLUMNS
# ----------------------------------------------------------

if "label" not in train_df.columns:
    raise ValueError("The training CSV does not contain a 'label' column.")

if "label" not in test_df.columns:
    raise ValueError("The testing CSV does not contain a 'label' column.")

# Convert target labels to binary values
train_df["label"] = pd.to_numeric(
    train_df["label"], errors="coerce"
)

test_df["label"] = pd.to_numeric(
    test_df["label"], errors="coerce"
)

train_df = train_df.dropna(subset=["label"]).copy()
test_df = test_df.dropna(subset=["label"]).copy()

y_train_full = train_df["label"].astype(int)
y_test = test_df["label"].astype(int)

if not set(y_train_full.unique()).issubset({0, 1}):
    raise ValueError("Training labels must contain only 0 and 1.")

if not set(y_test.unique()).issubset({0, 1}):
    raise ValueError("Testing labels must contain only 0 and 1.")

print("\nClass distribution in training data:")
print(y_train_full.value_counts().sort_index())

# ----------------------------------------------------------
# STEP 4: PREPARE INPUT FEATURES
# ----------------------------------------------------------

print("\nSTEP 4: Preparing input features...")

# Remove target and identifier columns to avoid using them
# as model input.
columns_to_remove = ["label", "attack_cat", "id"]

X_train_full = train_df.drop(
    columns=columns_to_remove,
    errors="ignore"
)

X_test = test_df.drop(
    columns=columns_to_remove,
    errors="ignore"
)

# Make sure both datasets have the same feature columns
X_test = X_test.reindex(
    columns=X_train_full.columns
)

# Identify categorical and numerical features
categorical_columns = X_train_full.select_dtypes(
    include=["object", "category"]
).columns.tolist()

numerical_columns = [
    column for column in X_train_full.columns
    if column not in categorical_columns
]

# Convert numerical columns to numeric values
for column in numerical_columns:
    X_train_full[column] = pd.to_numeric(
        X_train_full[column], errors="coerce"
    )
    X_test[column] = pd.to_numeric(
        X_test[column], errors="coerce"
    )

# Clean categorical values
for column in categorical_columns:
    X_train_full[column] = (
        X_train_full[column]
        .fillna("missing")
        .astype(str)
    )

    X_test[column] = (
        X_test[column]
        .fillna("missing")
        .astype(str)
    )

print("Numerical features:", len(numerical_columns))
print("Categorical features:", len(categorical_columns))

# ----------------------------------------------------------
# STEP 5: PREPROCESS THE DATA
# ----------------------------------------------------------

print("\nSTEP 5: Preprocessing data...")

numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ],
    remainder="drop"
)

X_train_processed = preprocessor.fit_transform(X_train_full)
X_test_processed = preprocessor.transform(X_test)

X_train_processed = np.asarray(
    X_train_processed, dtype=np.float32
)

X_test_processed = np.asarray(
    X_test_processed, dtype=np.float32
)

# Replace any remaining invalid numerical values
X_train_processed = np.nan_to_num(X_train_processed)
X_test_processed = np.nan_to_num(X_test_processed)

print("Processed training shape:", X_train_processed.shape)
print("Processed testing shape:", X_test_processed.shape)

# ----------------------------------------------------------
# STEP 6: SPLIT TRAINING AND VALIDATION DATA
# ----------------------------------------------------------

print("\nSTEP 6: Splitting training and validation data...")

X_train, X_val, y_train, y_val = train_test_split(
    X_train_processed,
    y_train_full.to_numpy(),
    test_size=0.20,
    random_state=42,
    stratify=y_train_full.to_numpy()
)

# CNN expects three-dimensional input:
# samples, features, channels

X_train = X_train[..., np.newaxis]
X_val = X_val[..., np.newaxis]
X_test_cnn = X_test_processed[..., np.newaxis]

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Testing shape:", X_test_cnn.shape)

# ----------------------------------------------------------
# STEP 7: HANDLE CLASS IMBALANCE
# ----------------------------------------------------------

print("\nSTEP 7: Calculating class weights...")

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(class_id): float(weight)
    for class_id, weight in zip(classes, weights)
}

print("Class weights:", class_weights)

# ----------------------------------------------------------
# STEP 8: BUILD THE 1D-CNN MODEL
# ----------------------------------------------------------

print("\nSTEP 8: Building 1D-CNN model...")

tf.keras.utils.set_random_seed(42)

model = Sequential([
    Input(shape=(X_train.shape[1], 1)),

    Conv1D(
        filters=32,
        kernel_size=3,
        activation="relu",
        padding="same"
    ),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),

    Conv1D(
        filters=64,
        kernel_size=3,
        activation="relu",
        padding="same"
    ),
    BatchNormalization(),

    GlobalMaxPooling1D(),

    Dense(64, activation="relu"),
    Dropout(0.4),

    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ----------------------------------------------------------
# STEP 9: TRAIN THE MODEL
# ----------------------------------------------------------

print("\nSTEP 9: Training the 1D-CNN model...")

checkpoint_path = BASE_DIR / "best_unsw_cnn.keras"

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.00001
    ),

    ModelCheckpoint(
        filepath=str(checkpoint_path),
        monitor="val_loss",
        save_best_only=True
    )
]

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=256,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

# ----------------------------------------------------------
# STEP 10: EVALUATE THE MODEL
# ----------------------------------------------------------

print("\nSTEP 10: Evaluating the model on test data...")

probabilities = model.predict(
    X_test_cnn,
    batch_size=256,
    verbose=1
).ravel()

predictions = (probabilities >= 0.5).astype(int)

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(
    y_test, predictions, zero_division=0
)
recall = recall_score(
    y_test, predictions, zero_division=0
)
f1 = f1_score(
    y_test, predictions, zero_division=0
)

try:
    auc = roc_auc_score(y_test, probabilities)
except ValueError:
    auc = float("nan")

print("\n" + "=" * 55)
print("FINAL MODEL PERFORMANCE")
print("=" * 55)

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC-AUC   : {auc:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        target_names=["Normal", "Attack"],
        zero_division=0
    )
)

# ----------------------------------------------------------
# STEP 11: CONFUSION MATRIX
# ----------------------------------------------------------

print("\nSTEP 11: Creating confusion matrix...")

cm = confusion_matrix(y_test, predictions)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Attack"]
)

display.plot(values_format="d")
plt.title("UNSW-NB15 - Confusion Matrix")
plt.tight_layout()
plt.savefig(
    BASE_DIR / "confusion_matrix.png",
    dpi=300
)
plt.show()

# ----------------------------------------------------------
# STEP 12: ACCURACY AND LOSS GRAPHS
# ----------------------------------------------------------

print("\nSTEP 12: Creating training graphs...")

plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("1D-CNN Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(BASE_DIR / "accuracy_graph.png", dpi=300)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("1D-CNN Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(BASE_DIR / "loss_graph.png", dpi=300)
plt.show()

# ----------------------------------------------------------
# STEP 13: ROC CURVE
# ----------------------------------------------------------

print("\nSTEP 13: Creating ROC curve...")

if len(np.unique(y_test)) == 2:
    fpr, tpr, thresholds = roc_curve(y_test, probabilities)

    plt.figure(figsize=(8, 5))
    plt.plot(fpr, tpr, label=f"ROC-AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title("UNSW-NB15 - ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(BASE_DIR / "roc_curve.png", dpi=300)
    plt.show()

# ----------------------------------------------------------
# STEP 14: SAVE MODEL AND RESULTS
# ----------------------------------------------------------

print("\nSTEP 14: Saving model and results...")

model.save(BASE_DIR / "unsw_nb15_cnn_model.keras")

import joblib

joblib.dump(
    preprocessor,
    BASE_DIR / "unsw_nb15_preprocessor.pkl"
)

metrics = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ],
    "Value": [
        accuracy,
        precision,
        recall,
        f1,
        auc
    ]
})

metrics.to_csv(
    BASE_DIR / "model_performance.csv",
    index=False
)

prediction_results = pd.DataFrame({
    "Actual_Label": y_test.to_numpy(),
    "Predicted_Label": predictions,
    "Attack_Probability": probabilities
})

prediction_results.to_csv(
    BASE_DIR / "intrusion_predictions.csv",
    index=False
)

print("\n" + "=" * 65)
print("PROGRAM COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nSaved files:")
print("1. unsw_nb15_cnn_model.keras")
print("2. unsw_nb15_preprocessor.pkl")
print("3. model_performance.csv")
print("4. intrusion_predictions.csv")
print("5. confusion_matrix.png")
print("6. accuracy_graph.png")
print("7. loss_graph.png")
print("8. roc_curve.png")

print("\nDataset folder:", DATA_DIR)
print("Project folder:", BASE_DIR)
