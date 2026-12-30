# Health Risk Classification using TensorFlow & Keras

An Artificial Neural Network (ANN) built with TensorFlow/Keras to predict health outcomes (`Result`) based on demographic and lifestyle factors: **Age**, **Smoking Habits**, **Area Quality (Environment)**, and **Alcohol Consumption**.

---

## 📌 Project Overview

This repository implements a binary classification deep learning pipeline to assess whether individuals are at risk (`Result = 1`) or healthy/unaffected (`Result = 0`). The classification is based on four key features:
- **Age**: Age of the individual (years).
- **Smokes**: Cigarettes smoked per day/week.
- **AreaQ**: Environmental area quality index (1 to 10 scale).
- **Alkhol**: Alcohol consumption index (0 to 8 scale).

The model achieves **~91.7% test accuracy** using a multi-layer feedforward Artificial Neural Network (ANN).

---

## 📂 Repository Structure

```text
├── dataset/
│   └── survey_data.csv        # Dataset containing survey records (Age, Smokes, AreaQ, Alkhol, Result)
├── ANN_lung.ipynb             # Original Google Colab notebook
├── train.py                   # Model training, scaling, evaluation & saving script
├── predict.py                 # Command-line prediction script for inference
├── requirements.txt           # Python dependency requirements
├── .gitignore                 # Files to ignore in version control
├── LICENSE                    # MIT License
└── README.md                  # Project documentation
```

---

## 🧠 Model Architecture

The model is a fully connected Deep Neural Network (MLP/ANN) built using Keras `Sequential`:

| Layer | Type | Output Shape | Activation | Details |
| :--- | :--- | :--- | :--- | :--- |
| **Input** | Dense | (None, 4) | ReLU | 4 Input Features |
| **Hidden 1** | Dense | (None, 10) | ReLU | 10 Neurons |
| **Hidden 2** | Dense | (None, 6) | ReLU | 6 Neurons |
| **Output** | Dense | (None, 1) | Sigmoid | Probability [0, 1] |

- **Loss Function**: Binary Crossentropy
- **Optimizer**: Adam
- **Metric**: Accuracy

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/health-risk-classification.git
cd health-risk-classification
```

### 2. Set Up a Virtual Environment & Install Dependencies
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## 🏋️ Training the Model

To train the model on your dataset, run:
```bash
python train.py
```
This script will:
1. Load and preprocess the data (`dataset/survey_data.csv`).
2. Drop personal identifiers (`Name`, `Surname`).
3. Scale features using `MinMaxScaler`.
4. Train the neural network for 100 epochs.
5. Save the trained model as `health_risk_model.keras` and scaler as `scaler.pkl`.

---

## 🔮 Running Predictions

Once trained, use `predict.py` to test individual cases directly from the terminal:

```bash
python predict.py --age 34 --smokes 20 --areaq 5 --alkhol 4
```

### Example Output:
```text
[+] Model loaded successfully.
[+] Features: Age=34, Smokes=20, AreaQ=5, Alkhol=4
[+] Prediction Probability: 86.42%
[+] Result: POSITIVE (High Risk)
```

---

## 📊 Evaluation & Results

- **Training Performance**: Reached 100% training accuracy within 100 epochs on the 47 training samples.
- **Test Performance**: **91.67%** validation accuracy with a loss of **0.1442** on the held-out test split (12 samples).

---

## 📜 License
Distributed under the MIT License. See `LICENSE` for more information.