# Assignment 8: Handwritten Digit Recognition using ANN

## Objective
Build an Artificial Neural Network to classify handwritten digits (0-9) using the MNIST CSV dataset.

## Dataset Link
Kaggle MNIST in CSV: https://www.kaggle.com/datasets/oddrationale/mnist-in-csv

## Libraries Used
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow / Keras

## Methodology
1. Loaded the MNIST CSV dataset using Pandas.
2. Inspected the data using `head()`, `shape`, `info()`, and `describe()`.
3. Displayed a sample handwritten digit with Matplotlib.
4. Checked for missing values.
5. Separated features and target labels.
6. Normalized pixel values to the range 0-1.
7. Split the dataset into 80% training and 20% testing data.
8. Converted target labels into one-hot encoded categorical format.
9. Built and trained an ANN with two hidden layers.
10. Evaluated the model using accuracy, confusion matrix, classification report, and training plots.

## Model Architecture
- Input Layer: 784 neurons
- Hidden Layer 1: 128 neurons, ReLU activation
- Hidden Layer 2: 64 neurons, ReLU activation
- Output Layer: 10 neurons, Softmax activation

## Results
- Test Accuracy: generated after running the script/notebook on the MNIST CSV file.
- Confusion Matrix: produced during evaluation.
- Classification Report: produced during evaluation.
- Accuracy vs Epoch plot: produced during training.
- Loss vs Epoch plot: produced during training.

## Conclusion
The ANN learns to classify handwritten digits effectively by using hidden layers to model nonlinear pixel relationships. Deep learning reduces the need for manual feature engineering and can improve performance on complex pattern-recognition tasks. A limitation of ANN is that it can be computationally expensive and may overfit if not trained carefully.

## Notes
- Do not upload the dataset to GitHub unless the dataset license explicitly allows redistribution.
- Place the Kaggle CSV file in the same folder as the script, or update `DATA_PATH` inside `Assignment-8.py`.
# Assignment-8
