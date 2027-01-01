# Iris Flower Classification using Artificial Neural Network (ANN)

## Project Overview
This project uses an Artificial Neural Network (ANN) to classify Iris flowers into one of three species:

- Setosa
- Versicolor
- Virginica

The model is built with TensorFlow/Keras and trained using the four numerical measurements in the Iris dataset.

## Dataset
The notebook works with an Iris CSV file containing these columns:

| Column | Description |
|---|---|
| `sepal_length` | Sepal length |
| `sepal_width` | Sepal width |
| `petal_length` | Petal length |
| `petal_width` | Petal width |
| `species` | Target flower species |

The notebook loads the file using `pd.read_csv("/content/iris (1).csv")`. For GitHub or local execution, place the CSV in the project folder and update the read path accordingly.

The notebook initially contains 150 records. It removes one duplicate row, leaving 149 records for modelling.

## Workflow
1. Import the required Python libraries.
2. Load and inspect the dataset.
3. Check missing values, data types, and duplicate records.
4. Remove duplicate rows.
5. Visualize the distribution of the target classes.
6. Encode the species labels into numeric classes.
7. Separate the input features (`X`) and target (`y`).
8. Split the data into training and testing sets (80:20).
9. Scale the input features using `MinMaxScaler`.
10. Build and train a Sequential ANN model.
11. Evaluate the model on the test set.
12. Predict the species for a sample flower and convert the predicted class back to its species name.

## ANN Architecture
The notebook defines a feed-forward neural network with the following Dense layers:

- 4 neurons — ReLU
- 10 neurons — ReLU
- 6 neurons — ReLU
- 3 neurons — Softmax output

Training configuration:
- Optimizer: Adam
- Loss: Sparse categorical cross-entropy
- Metric: Accuracy
- Epochs: 100
- Batch size: 20

## Result
The saved notebook output reports:

- **Test accuracy:** 90%
- **Test loss:** approximately 0.2752

These are the results recorded in this notebook run. Results may vary if the model is retrained with a different environment or random state.

## Example Prediction
The notebook tests the measurements:

`[6.7, 3.0, 5.2, 2.3]`

The predicted species in the saved run is **Virginica**.

## Project Files
```text
iris-ann-classification/
├── iris_ANN.ipynb
├── iris (1).csv
├── README.md
└── requirements.txt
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
Place the Iris CSV file in the project folder. Update the `pd.read_csv()` path in the notebook to match the file name and location.

### 4. Run the notebook
Open `iris_ANN.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab and run the cells.

## Technologies Used
- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow / Keras

## Learning Outcomes
- Basic data inspection and preprocessing
- Duplicate handling and label encoding
- Train-test splitting and feature scaling
- Building a multi-class ANN classifier
- Model evaluation and prediction with Keras

---
Created as a machine learning practice project.
