"""Assignment-8: Handwritten Digit Recognition using ANN.

This script follows the assignment workflow for the MNIST CSV dataset from Kaggle.
Place the Kaggle CSV file (for example, mnist_train.csv) in the same folder as this script
or provide a custom path with --data-path.
"""

from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical

DATA_PATH = "mnist_train.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.2
EPOCHS = 10
BATCH_SIZE = 64


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Handwritten digit recognition using an ANN.")
    parser.add_argument(
        "--data-path",
        default=DATA_PATH,
        help="Path to the MNIST CSV file. Default: mnist_train.csv",
    )
    return parser.parse_args()


def load_dataset(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Download the Kaggle MNIST CSV file and place it next to this script, or update DATA_PATH."
        )
    return pd.read_csv(path)


def ensure_label_column(df: pd.DataFrame) -> pd.DataFrame:
    if "label" in df.columns:
        return df

    renamed = df.copy()
    first_column = renamed.columns[0]
    renamed = renamed.rename(columns={first_column: "label"})
    return renamed


def summarize_dataset(df: pd.DataFrame) -> None:
    print("Dataset dimensions:")
    print(df.shape)
    print()
    print("Summary information:")
    df.info()
    print()
    print("Class distribution:")
    print(df["label"].value_counts().sort_index())


def display_basic_understanding(df: pd.DataFrame) -> None:
    print("First five records:")
    print(df.head())
    print()
    print("Input features:")
    print([column for column in df.columns if column != "label"])
    print()
    print("Target variable:")
    print("label")
    print()
    print("Descriptive statistics:")
    print(df.describe())


def show_sample_digit(df: pd.DataFrame) -> None:
    sample_row = df.iloc[0]
    label = sample_row["label"]
    image = sample_row.drop("label").values.reshape(28, 28)

    plt.figure(figsize=(4, 4))
    plt.imshow(image, cmap="gray")
    plt.title(f"Sample handwritten digit: {label}")
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def preprocess_data(df: pd.DataFrame):
    print("Missing values per column:")
    print(df.isnull().sum())
    print()

    X = df.drop(columns=["label"]).astype("float32")
    y = df["label"].astype("int64")

    X = X / 255.0
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    y_train_cat = to_categorical(y_train, num_classes=10)
    y_test_cat = to_categorical(y_test, num_classes=10)

    return X_train, X_test, y_train, y_test, y_train_cat, y_test_cat


def build_model(input_dim: int) -> Sequential:
    model = Sequential(
        [
            Dense(128, activation="relu", input_dim=input_dim),
            Dense(64, activation="relu"),
            Dense(10, activation="softmax"),
        ]
    )
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def plot_training_history(history) -> None:
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("Accuracy vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("Loss vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.show()


def evaluate_model(model, X_test, y_test, y_test_cat) -> None:
    test_loss, test_accuracy = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    print()

    y_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(cm)
    print()

    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    print()

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.show()

    print("Observations:")
    print("1. The model should learn the digit patterns well because the MNIST dataset is clean and balanced.")
    print("2. The two hidden layers help the network learn nonlinear relationships that a single layer would miss.")
    print("3. Confusion is usually higher between visually similar digits such as 3 and 5 or 4 and 9.")
    print("4. Training accuracy should rise while loss should fall across epochs, showing steady learning.")


def print_project_map() -> None:
    print("Project sections:")
    print("1. Data understanding")
    print("2. Preprocessing")
    print("3. ANN model development")
    print("4. Evaluation")
    print("5. Conclusion")
    print()


def main() -> None:
    args = parse_args()
    df = ensure_label_column(load_dataset(args.data_path))

    print_project_map()
    display_basic_understanding(df)
    summarize_dataset(df)
    show_sample_digit(df)

    X_train, X_test, y_train, y_test, y_train_cat, y_test_cat = preprocess_data(df)

    model = build_model(X_train.shape[1])
    model.summary()

    history = model.fit(
        X_train,
        y_train_cat,
        validation_split=0.1,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1,
    )

    plot_training_history(history)
    evaluate_model(model, X_test, y_test, y_test_cat)

    conclusion = (
        "The ANN successfully classifies handwritten digits by learning patterns from normalized pixel values. "
        "The hidden layers are important because they help the model capture nonlinear relationships between pixels, "
        "which improves recognition performance. A major advantage of deep learning over traditional machine learning "
        "is its ability to automatically learn useful features from raw data with less manual feature engineering. "
        "One limitation of ANN is that it may require more computation and can overfit if the architecture or training "
        "setup is not chosen carefully."
    )
    print()
    print("Conclusion:")
    print(conclusion)


if __name__ == "__main__":
    main()
