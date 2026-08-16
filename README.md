<div align="center">

# 🧠 Anxiety Classification

### Logistic Regression From Scratch · Scikit-learn · Gaussian Naive Bayes

<br>

<a href="https://github.com/YasamanDadfar/anxiety-classification-from-scratch/actions/workflows/tests.yml">
  <img src="https://github.com/YasamanDadfar/anxiety-classification-from-scratch/actions/workflows/tests.yml/badge.svg" alt="Tests">
</a>

<br><br>

<img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
<img src="https://img.shields.io/badge/NumPy-Scientific_Computing-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy">
<img src="https://img.shields.io/badge/Pandas-Data_Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas">
<img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-learn">
<img src="https://img.shields.io/badge/Pytest-Tested-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white" alt="Pytest">

<br><br>

**A modular machine-learning project for binary anxiety classification, featuring a NumPy implementation of Logistic Regression from scratch and a systematic comparison with Scikit-learn and Gaussian Naive Bayes.**

<br>

`Machine Learning` · `Binary Classification` · `Gradient Descent` · `Model Evaluation` · `From Scratch`

</div>

---

## ✨ Project Overview

This project explores the classification of individuals into **low-anxiety** and **high-anxiety** groups using demographic, lifestyle, physiological, and mental-health-related features.

The original anxiety score ranges from **1 to 10** and is converted into a binary classification target:

<table>
<tr>
<td align="center"><b>Class</b></td>
<td align="center"><b>Condition</b></td>
<td align="center"><b>Meaning</b></td>
</tr>

<tr>
<td align="center"><code>0</code></td>
<td align="center">Anxiety Level ≤ 5</td>
<td align="center">Low Anxiety</td>
</tr>

<tr>
<td align="center"><code>1</code></td>
<td align="center">Anxiety Level > 5</td>
<td align="center">High Anxiety</td>
</tr>
</table>

The project compares three classifiers:

<table>
<tr>
<td width="33%" align="center">

### 🛠️ Logistic Regression

**From Scratch**

Implemented using NumPy and Gradient Descent.

</td>

<td width="33%" align="center">

### ⚙️ Logistic Regression

**Scikit-learn**

Used as the reference implementation.

</td>

<td width="33%" align="center">

### 📊 Gaussian

**Naive Bayes**

Used as a probabilistic baseline.

</td>
</tr>
</table>

---

## 🎯 Project Goals

The main objectives of this project are to:

* understand the internal mechanics of **Logistic Regression**;
* implement **Sigmoid**, **Binary Cross-Entropy**, gradients, and **Gradient Descent** manually;
* prevent **data leakage** through a proper preprocessing workflow;
* handle an **imbalanced binary target** using appropriate evaluation metrics;
* tune the Gradient Descent **learning rate using validation data**;
* compare a custom implementation against a production ML library;
* compare **discriminative** and **generative** classifiers;
* visualize and interpret model **decision boundaries**;
* structure the original coursework as a reusable and tested ML project.

---

## 🧩 ML Workflow

<div align="center">

```text
Raw Dataset
     │
     ▼
Exploratory Data Analysis
     │
     ▼
Binary Target Creation
     │
     ▼
Train / Validation / Test Split
     │
     ▼
Preprocessing
     │
     ├── Numerical Features → StandardScaler
     │
     └── Categorical Features → OneHotEncoder
     │
     ▼
Model Training
     │
     ├── Logistic Regression — From Scratch
     ├── Logistic Regression — Scikit-learn
     └── Gaussian Naive Bayes
     │
     ▼
Hyperparameter Analysis
     │
     ▼
Final Evaluation
     │
     ▼
Decision Boundary Analysis
```

</div>

---

## 📁 Repository Structure

```text
anxiety-classification/
│
├── data/
│   ├── enhanced_anxiety_dataset.csv
│   └── README.md
│
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb
│   └── 02_modeling.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── preprocessing.py
│   ├── logistic_regression.py
│   ├── evaluation.py
│   └── visualization.py
│
├── tests/
│   └── test_logistic_regression.py
│
├── assets/
│   ├── learning_rate_convergence.png
│   └── decision_boundary_comparison.png
│
├── docs/
│   └── original_report.pdf
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

# 🔎 Exploratory Data Analysis

Exploratory analysis is performed in:

```text
notebooks/01_exploratory_analysis.ipynb
```

The notebook investigates:

* basic descriptive statistics;
* anxiety level distribution;
* occupation distribution;
* mean anxiety level by occupation;
* correlations between numerical features;
* missing values;
* duplicated observations.

### Correlation Analysis

A correlation matrix is used to investigate relationships between numerical variables and anxiety level.

The EDA stage remains separate from modeling so the raw dataset is preserved for interpretation.

---

# 🧹 Data Preprocessing

One of the main improvements made to the original coursework version was eliminating **preprocessing data leakage**.

Instead of fitting preprocessing transformations on the complete dataset, the workflow now follows:

```text
Split Data
   │
   ▼
Fit Preprocessor on Training Data
   │
   ├── transform Training Data
   ├── transform Validation Data
   └── transform Test Data
```

### Numerical Features

Numerical variables are standardized using:

```python
StandardScaler()
```

### Categorical Features

Categorical variables are converted using:

```python
OneHotEncoder(
    handle_unknown="ignore",
    drop="first",
)
```

This allows the model to correctly handle categorical variables without imposing artificial ordinal relationships.

---

## 🧪 Dataset Splitting Strategy

The dataset is separated into three subsets:

<div align="center">

| Dataset       | Approx. Share | Purpose                   |
| :------------ | :-----------: | :------------------------ |
| 🟦 Training   |      64%      | Parameter learning        |
| 🟨 Validation |      16%      | Hyperparameter selection  |
| 🟥 Test       |      20%      | Final unbiased evaluation |

</div>

Splits are performed using:

```python
stratify=y
```

to preserve the class distribution across subsets.

The final test set remains untouched during learning-rate selection.

---

# 🛠️ Logistic Regression From Scratch

The core of this project is a complete implementation of **binary Logistic Regression using NumPy**.

The custom estimator is located in:

```text
src/logistic_regression.py
```

It includes:

<table>
<tr>
<td>✓ Sigmoid activation</td>
<td>✓ Binary Cross-Entropy</td>
</tr>
<tr>
<td>✓ Analytical gradients</td>
<td>✓ Gradient Descent</td>
</tr>
<tr>
<td>✓ Probability prediction</td>
<td>✓ Binary classification</td>
</tr>
<tr>
<td>✓ Training-loss history</td>
<td>✓ Numerical stability</td>
</tr>
<tr>
<td>✓ Input validation</td>
<td>✓ Fitted-state checks</td>
</tr>
</table>

### Example

```python
from src.logistic_regression import LogisticRegressionScratch

model = LogisticRegressionScratch(
    learning_rate=0.05,
    n_iterations=2000,
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)
```

The interface intentionally resembles Scikit-learn's estimator API.

---

# 📉 Learning Rate Analysis

Gradient Descent was evaluated using several learning rates:

```text
0.001
0.01
0.05
0.1
0.5
```

<div align="center">

<img src="assets/learning_rate_convergence.png" width="850" alt="Learning Rate Convergence">

</div>

### Validation Results

<div align="center">

| Learning Rate |   Accuracy |     Recall |   F1 Score |    ROC-AUC |
| ------------: | ---------: | ---------: | ---------: | ---------: |
|         0.001 |     0.9233 |     0.5429 |     0.6925 |     0.9157 |
|         0.010 |     0.9290 |     0.6393 |     0.7412 |     0.9360 |
|     **0.050** | **0.9301** | **0.6750** | **0.7545** |     0.9456 |
|         0.100 |     0.9290 |     0.6714 |     0.7505 |     0.9472 |
|         0.500 |     0.9273 |     0.6643 |     0.7440 | **0.9481** |

</div>

### Selected Learning Rate

<div align="center">

### `learning_rate = 0.05`

</div>

Because the binary target is imbalanced, **validation F1-score** was selected as the primary tuning metric rather than accuracy alone.

The experiment also demonstrates that very small learning rates converge significantly more slowly within a fixed number of iterations.

---

# 📊 Final Model Evaluation

All final models are evaluated on the **same untouched test set**.

The following metrics are used:

`Accuracy` · `Precision` · `Recall` · `Specificity` · `F1` · `ROC-AUC` · `Log Loss`

<div align="center">

| Model                                  |   Accuracy |  Precision |     Recall | Specificity |         F1 |    ROC-AUC |   Log Loss |
| :------------------------------------- | ---------: | ---------: | ---------: | ----------: | ---------: | ---------: | ---------: |
| **Logistic Regression — Scratch**      | **0.9282** | **0.8509** |     0.6667 |  **0.9778** |     0.7476 |     0.9461 |     0.1879 |
| **Logistic Regression — Scikit-learn** | **0.9282** |     0.8484 |     0.6695 |      0.9773 | **0.7484** | **0.9507** | **0.1803** |
| Gaussian Naive Bayes                   |     0.9118 |     0.7430 | **0.6838** |      0.9551 |     0.7122 |     0.9406 |     0.2670 |

</div>

---

## 🏆 Key Results

<table>
<tr>
<td width="25%" align="center">

### 92.82%

**Best Accuracy**

Logistic Regression

</td>

<td width="25%" align="center">

### 0.7484

**Best F1**

Scikit-learn LR

</td>

<td width="25%" align="center">

### 0.9507

**Best ROC-AUC**

Scikit-learn LR

</td>

<td width="25%" align="center">

### 0.6838

**Best Recall**

Gaussian NB

</td>
</tr>
</table>

### Interpretation

The two Logistic Regression implementations produce **nearly identical classification performance**, supporting the correctness of the custom NumPy implementation.

Scikit-learn Logistic Regression achieves the strongest overall balance, with the highest:

* F1-score;
* ROC-AUC;
* probability calibration performance according to Log Loss.

Gaussian Naive Bayes achieves slightly higher recall, meaning it identifies more high-anxiety observations.

However, this improvement comes with:

* more false positives;
* lower precision;
* lower specificity;
* lower F1-score;
* lower overall accuracy.

Therefore, **Logistic Regression provides the most balanced performance for this dataset**.

---

# 🧭 Decision Boundary Analysis

Two continuous features are selected for two-dimensional visualization:

```text
Stress Level (1-10)
Therapy Sessions (per month)
```

Separate two-feature models are trained specifically for visualization.

<div align="center">

<img src="assets/decision_boundary_comparison.png" width="1000" alt="Decision Boundary Comparison">

</div>

### Logistic Regression

Produces an approximately **linear decision boundary**, which is consistent with its linear decision function.

### Gaussian Naive Bayes

Produces a more **curved / nonlinear decision region** due to its class-conditional Gaussian modeling assumptions.

> The 2D models are used exclusively for visualization.
> Final evaluation results are obtained using the complete feature set.

---

# 📐 Evaluation Pipeline

Reusable metric calculation is implemented inside:

```text
src/evaluation.py
```

The shared evaluation pipeline calculates:

```text
Accuracy
Precision
Recall
Specificity
F1 Score
ROC-AUC
Log Loss
Confusion Matrix
```

Using the same evaluation logic for every classifier ensures a consistent and fair comparison.

---

# ✅ Testing

The custom Logistic Regression implementation includes automated unit tests using **Pytest**.

Tests cover:

* Sigmoid output bounds;
* Sigmoid value at zero;
* Binary Cross-Entropy behavior;
* learning on a simple separable dataset;
* decreasing loss during training;
* probability output dimensions;
* prediction before fitting.

Run the complete test suite with:

```bash
python -m pytest
```

Expected result:

```text
tests/test_logistic_regression.py ......   [100%]
```

---

# 🚀 Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd anxiety-classification
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

<details>
<summary><b>Windows</b></summary>

```bash
.venv\Scripts\activate
```

</details>

<details>
<summary><b>macOS / Linux</b></summary>

```bash
source .venv/bin/activate
```

</details>

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Jupyter

```bash
jupyter notebook
```

---

# 📓 Notebooks

### `01_exploratory_analysis.ipynb`

Focused on:

* dataset inspection;
* descriptive statistics;
* distributions;
* correlation analysis;
* missing values;
* duplicate detection.

### `02_modeling.ipynb`

Focused on:

* binary target construction;
* train / validation / test splitting;
* preprocessing;
* Logistic Regression from scratch;
* Gradient Descent analysis;
* learning-rate tuning;
* Scikit-learn comparison;
* Gaussian Naive Bayes;
* final evaluation;
* decision-boundary visualization.

---

# 🧰 Tech Stack

<div align="center">

| Tool            | Purpose                               |
| :-------------- | :------------------------------------ |
| 🐍 Python       | Core programming language             |
| 🔢 NumPy        | From-scratch numerical implementation |
| 🐼 Pandas       | Data manipulation                     |
| 🤖 Scikit-learn | Preprocessing and reference models    |
| 📈 Matplotlib   | Visualization                         |
| 🎨 Seaborn      | Exploratory visualization             |
| 📓 Jupyter      | Experimentation and analysis          |
| 🧪 Pytest       | Automated testing                     |

</div>

---

# 🔬 Technical Improvements Over the Coursework Version

The original academic submission was later refactored and extended with:

* ✅ modular source files;
* ✅ reusable model classes;
* ✅ explicit Train / Validation / Test separation;
* ✅ prevention of preprocessing data leakage;
* ✅ stratified dataset splitting;
* ✅ validation-based hyperparameter tuning;
* ✅ numerical stability improvements;
* ✅ expanded evaluation metrics;
* ✅ reusable evaluation utilities;
* ✅ modular visualization utilities;
* ✅ unit tests;
* ✅ cleaner variable naming;
* ✅ reproducible project structure;
* ✅ GitHub-oriented documentation.

---

# 📚 Dataset

The dataset contains demographic, behavioral, physiological, lifestyle, and mental-health-related variables associated with anxiety.

> **Important:** The original dataset source and redistribution license should be verified before committing the CSV file to a public repository.

If redistribution is not permitted, the CSV file should be excluded from GitHub and acquisition instructions should instead be documented in:

```text
data/README.md
```

---

# 🎓 Project Background

This project originated as coursework for a **Machine Learning** course.

The original assignment focused on understanding:

* supervised learning;
* parametric models;
* Logistic Regression;
* Gaussian Naive Bayes;
* generative vs. discriminative models;
* classification metrics;
* Gradient Descent;
* decision boundaries.

The repository version was subsequently **refactored, modularized, tested, and extended** as a portfolio-quality implementation.

---

<details>

<summary><b>📌 Reproducibility Notes</b></summary>

<br>

For reproducible experimentation:

* use the provided `requirements.txt`;
* preserve `random_state=42` during splitting;
* execute notebooks from a fresh kernel;
* avoid fitting preprocessing transformers on validation or test data;
* run the test suite before committing changes.

</details>

---

<div align="center">

## ⭐ If you found this project useful

Feel free to explore the implementation, experiment with different classifiers, or extend the project with additional techniques such as:

`ROC Curves` · `Threshold Optimization` · `Cross-Validation` · `Class Weighting` · `Feature Selection`

<br>

**Built as a hands-on exploration of machine-learning fundamentals.**

</div>
