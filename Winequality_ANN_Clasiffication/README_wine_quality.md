# Red Wine Quality Classification using Artificial Neural Network (ANN)

## Project Overview
This project builds an Artificial Neural Network (ANN) to predict the quality category of red wine from its physicochemical measurements.

The target is the `quality` column. The notebook treats wine quality as a **multi-class classification** problem and uses a neural network with a Softmax output layer.

## Dataset
The notebook loads the UCI Red Wine Quality dataset from `winequality-red.csv`.

- Original dataset size: 1,599 rows and 12 columns
- Input features: 11 physicochemical measurements
- Target: `quality`
- Quality values present: 3, 4, 5, 6, 7, and 8
- Duplicate rows found: 240
- Rows remaining after duplicate removal: 1,359
- Missing values found: 0

The 11 input features are:
- fixed acidity
- volatile acidity
- citric acid
- residual sugar
- chlorides
- free sulfur dioxide
- total sulfur dioxide
- density
- pH
- sulphates
- alcohol

**Dataset file required:** `winequality-red.csv`. Place it in the project folder and update the notebook's `pd.read_csv()` path if necessary.

## Project Workflow
1. Import NumPy, Pandas, Matplotlib and Seaborn.
2. Load and inspect the red wine quality dataset.
3. Check duplicate records and missing values.
4. Remove duplicate rows.
5. Explore the distribution of wine quality ratings.
6. Visualize feature correlations and quality-class counts.
7. Encode the quality labels using `LabelEncoder`.
8. Separate the input features and target variable.
9. Split the data into training and testing sets (70:30).
10. Scale features using `MinMaxScaler`.
11. Apply SMOTE to the training data to balance the classes.
12. Build and train an ANN classifier.
13. Evaluate the model on the test set.
14. Predict the quality class for a sample wine.

## ANN Architecture
The notebook defines a Sequential neural network with these Dense layers:

| Layer | Units | Activation |
|---|---:|---|
| Hidden layer 1 | 11 | ReLU |
| Hidden layer 2 | 32 | ReLU |
| Hidden layer 3 | 32 | ReLU |
| Output layer | 6 | Softmax |

Training configuration:
- Optimizer: Adam
- Loss: Sparse categorical cross-entropy
- Metric: Accuracy
- Epochs: 200
- Batch size: 32

## Model Evaluation
The saved notebook output reports:

| Metric | Result |
|---|---:|
| Test loss | 1.7633 |
| Test accuracy | 50.49% |

These values are from the recorded notebook run and may vary when the model is retrained.

## Example Prediction
The notebook tests a wine sample with the following feature values:

`[7.4, 0.700, 0.00, 1.9, 0.076, 11.0, 34.0, 0.99780, 3.51, 0.56, 9.4]`

The predicted original wine quality value in the saved run is **5**.

## Project Structure
```text
wine-quality-ann/
├── Wine_quality_ANN.ipynb
├── winequality-red.csv
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation and Usage

### 1. Clone the repository
```bash
git clone <your-repository-url>
cd <your-repository-folder>
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add the dataset
Place `winequality-red.csv` in the project folder. The notebook currently uses a Google Colab path:
```python
df = pd.read_csv("/content/winequality-red.csv")
```
For local execution, change it to:
```python
df = pd.read_csv("winequality-red.csv")
```

### 4. Run the notebook
Open `Wine_quality_ANN.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab and run the cells.

## Technologies and Libraries
- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn (SMOTE)
- TensorFlow / Keras

## Learning Outcomes
- Exploratory data analysis and correlation visualization
- Duplicate and missing-value checks
- Label encoding for multi-class targets
- Feature scaling with MinMaxScaler
- Handling class imbalance with SMOTE
- Building and evaluating an ANN classifier

---
Created as a machine learning learning project.
