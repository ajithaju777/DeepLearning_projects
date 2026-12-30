# Diabetes Prediction using TensorFlow & Keras

An Artificial Neural Network (ANN) built with TensorFlow and Keras to predict whether a patient has diabetes (`Outcome`) based on diagnostic measurements from the Pima Indians Diabetes dataset.

## 📌 Project Overview

This repository implements a binary classification deep learning pipeline to classify patients as diabetic (`Outcome = 1`) or non-diabetic (`Outcome = 0`). The dataset contains **768 records** with **8 medical predictor variables**:

* **Pregnancies**: Number of times pregnant.
* **Glucose**: Plasma glucose concentration (2 hours in an oral glucose tolerance test).
* **BloodPressure**: Diastolic blood pressure (mm Hg).
* **SkinThickness**: Triceps skin fold thickness (mm).
* **Insulin**: 2-Hour serum insulin (mu U/ml).
* **BMI**: Body mass index ($\text{weight in kg}/(\text{height in m})^2$).
* **DiabetesPedigreeFunction**: Diabetes pedigree function (genetic likelihood score).
* **Age**: Age of the patient (years).

### Class Distribution
* **Non-Diabetic (`0`)**: 500 samples
* **Diabetic (`1`)**: 268 samples

## 📂 Repository Structure

```text
├── diabetes.csv               # Dataset containing 768 patient records
├── diabetes_ann.ipynb         # Original Google Colab notebook
└── README.md                  # Project documentation
```

## 🧠 Model Architecture

The model is a fully connected Deep Neural Network (MLP/ANN) built using the Keras `Sequential` API:

| Layer | Type | Units | Activation |
| :--- | :--- | :--- | :--- |
| **Input / Layer 1** | Dense | 8 | ReLU |
| **Hidden 1** | Dense | 5 | ReLU |
| **Hidden 2** | Dense | 7 | ReLU |
| **Hidden 3** | Dense | 10 | ReLU |
| **Output** | Dense | 1 | Sigmoid |

* **Optimizer**: Adam
* **Loss Function**: Binary Crossentropy
* **Metric**: Accuracy
* **Feature Scaling**: `MinMaxScaler` (fitted on training data)
* **Train/Test Split**: 70% training / 30% testing (`random_state=42`)

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/diabetes-prediction-ann.git
cd diabetes-prediction-ann
```

### 2. Install Dependencies
```bash
pip install tensorflow numpy pandas matplotlib scikit-learn
```

### 3. Run the Notebook
Open `diabetes_ann.ipynb` in Jupyter Notebook, VS Code, or Google Colab. Make sure the path to `diabetes.csv` matches your local or Colab directory:
```python
df = pd.read_csv("diabetes.csv")
```

## 🔮 Making Predictions

After training the model, you can run inference on a new patient's data using the fitted `scaler`:

```python
# Feature order: [Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age]
sample = [[1, 93, 70, 31, 0, 30.4, 0.315, 23]]
y_pred = model.predict(scaler.transform(sample))

if y_pred >= 0.50:
    print("positive")
else:
    print("negative")
```

## 📊 Evaluation & Results

The model was trained for **100 epochs** with a **batch size of 50**:

* **Training Accuracy**: 79.33% (Final Loss: 0.4247)
* **Test Accuracy**: **75.76%** (Test Loss: 0.5139)

## 📜 License

This project is open-source and available under the MIT License.