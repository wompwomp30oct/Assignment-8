# Assignment 8: Handwritten Digit Recognition using ANN

## Overview
This project builds an Artificial Neural Network to classify handwritten digits from the MNIST CSV dataset. It follows a complete machine learning workflow: loading the data, understanding the dataset, preprocessing, model training, evaluation, and reporting results.

## Objective
Develop a digit recognition system for a postal service organization so handwritten postal-code digits can be identified automatically.

## Dataset
Kaggle MNIST in CSV: https://www.kaggle.com/datasets/oddrationale/mnist-in-csv

The dataset is not included in this repository. Download it locally and place the CSV file beside the script, or pass a custom path when running the program.

## Project Structure
```text
assignment8/
├── Assignment-8.py
└── README.md
```

## Libraries Used
- Pandas for data loading and inspection
- NumPy for numerical operations
- Matplotlib for visualization
- Seaborn for the confusion matrix heatmap
- Scikit-learn for train/test split and evaluation metrics
- TensorFlow / Keras for ANN modeling

## Workflow Diagram
```mermaid
flowchart TD
	A[Load MNIST CSV] --> B[Inspect Data]
	B --> C[Check Missing Values]
	C --> D[Split Features and Labels]
	D --> E[Normalize Pixels]
	E --> F[Train/Test Split]
	F --> G[One-Hot Encode Labels]
	G --> H[Build ANN Model]
	H --> I[Train for 10 Epochs]
	I --> J[Evaluate on Test Set]
	J --> K[Confusion Matrix / Report / Plots]
```

## Model Architecture
```mermaid
flowchart LR
	A[784 Input Pixels] --> B[Dense 128, ReLU]
	B --> C[Dense 64, ReLU]
	C --> D[Dense 10, Softmax]
```

## Data Understanding
The dataset contains 784 input features, each representing one grayscale pixel from a 28×28 image. The target variable is the digit label ranging from 0 to 9.

The script displays:
- The first five records
- Input feature columns
- Target variable name
- Dataset dimensions
- Summary information
- One sample handwritten digit image

## Preprocessing
The preprocessing pipeline performs the following steps:
1. Checks for missing values.
2. Separates features and target labels.
3. Normalizes pixel values to the range 0-1.
4. Splits the data into 80% training and 20% testing sets.
5. Converts labels to one-hot encoded categorical vectors.

## ANN Model
The ANN is implemented with TensorFlow/Keras using:
- Input Layer: 784 neurons
- Hidden Layer 1: 128 neurons with ReLU activation
- Hidden Layer 2: 64 neurons with ReLU activation
- Output Layer: 10 neurons with Softmax activation

Compilation settings:
- Optimizer: Adam
- Loss: Categorical Crossentropy
- Metric: Accuracy

## Training and Evaluation
The model trains for 10 epochs and then predicts the handwritten digits on the test set. Evaluation includes:
- Test accuracy
- Confusion matrix
- Classification report
- Accuracy vs Epoch graph
- Loss vs Epoch graph

## How to Run
1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Download the MNIST CSV file from Kaggle.
3. Place the CSV file in the same folder as `Assignment-8.py`.
4. Run the script:

```bash
python Assignment-8.py
```

If the file name differs, pass a custom path:

```bash
python Assignment-8.py --data-path path/to/your/mnist_train.csv
```

## Results
When trained on the MNIST CSV dataset, the model typically achieves strong accuracy because the dataset is clean, balanced, and standardized. The confusion matrix highlights which digits are harder to separate, especially visually similar classes.

## Observations
- The model learns quickly because MNIST digits are well structured and normalized.
- Hidden layers improve performance by learning nonlinear relationships between pixels.
- Misclassifications usually occur between similar-looking digits such as 3 and 5 or 4 and 9.
- Accuracy improves and loss decreases steadily across epochs when the model converges well.

## Conclusion
The ANN classifies handwritten digits effectively by learning useful patterns from normalized pixel data. Hidden layers are important because they help the model capture nonlinear relationships that a single linear layer cannot model. A major advantage of deep learning over traditional machine learning is its ability to learn representations automatically from raw data. One limitation of ANN is that it can require more computation and may overfit if not trained carefully.

## Notes
- Do not upload the dataset to GitHub unless the dataset license explicitly allows redistribution.
- Keep the repository limited to source code and documentation.
- The script now accepts a dataset path argument, making the project easier to run in different environments.
