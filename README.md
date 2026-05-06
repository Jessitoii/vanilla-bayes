# vanilla-bayes

> From-scratch probabilistic classifiers benchmarked on the Wine Quality dataset — no ML libraries, just NumPy and math.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.24+-013243?style=flat-square&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-reference_only-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Kaggle](https://img.shields.io/badge/Dataset-Kaggle-20BEFF?style=flat-square&logo=kaggle&logoColor=white)

Built as a Pattern Recognition course project at **Bursa Uludağ University**, this repo implements three Bayesian classifiers from first principles to empirically validate the impact of feature independence assumptions and distribution modeling on classification performance.

---

## Models

| Model | Distribution | Key Assumption |
|---|---|---|
| **Histogram Naive Bayes** | PMF (discrete) | Independence + 20-bin discretization |
| **Gaussian Naive Bayes** | PDF (continuous) | Independence + normality per feature |
| **Multivariate Bayes** | Multivariate Gaussian | Covariance-aware, no independence |
| **Random Forest** *(sklearn reference)* | Ensemble | 200 trees, bagging |
| **Gaussian Mixture Model** | GMM Classifier | Mixture of Gaussians |
| **KDE Naive Bayes** | KDE-based PDF | Non-parametric density estimation |

All three custom models are implemented using only **NumPy** — no scikit-learn, no shortcuts.

---

## Results

Evaluated with **Macro F1** to handle severe class imbalance (classes 5 & 6 dominate ~82% of the 1,143-sample dataset).

| Model | Macro F1 |
|---|---|
| Gaussian Naive Bayes | 0.2700 |
| Histogram Naive Bayes | 0.2855 |
| **Multivariate Bayes** | **0.3566** ← best custom |
| **KDE Naive Bayes** | **0.3036** ← second best |
| **Gaussian Mixture Model** | **0.3807** ← third best |
| Random Forest (sklearn) | 0.3957 |


**Key finding:** The jump from Gaussian NB (0.2700) to Multivariate Bayes (0.3566) — a **+32% improvement** — confirms that the independence assumption is invalid for this dataset. Feature correlations are real and modeling them matters.

---

## Project Structure

```
vanilla-bayes/
├── data/
│   └── WineQT.csv
├── src/
│   ├── utils.py              # Data loading, train/test split, F1 metrics
│   ├── histogram_nb.py       # PMF-based Naive Bayes
│   ├── gaussian_nb.py        # Gaussian PDF Naive Bayes
│   ├── multivariate_nb.py    # Multivariate Normal Bayes
│   └── random_forest.py      # sklearn reference model
|   └── gmm_nb.py             # Gaussian Mixture Model
|   └── kde_nb.py             # KDE-based Naive Bayes
├── docs/
│   └── Bayesian_Classification_Report_EN.pdf
|   └── Bayesian_Classification_Report_TR.pdf
└── README.md
```

---

## Setup

**Requirements:** Python 3.10+

```bash
pip install numpy pandas scikit-learn
```

---

## Usage

Run each model independently to see per-class precision, recall, and F1:

```bash
python src/histogram_nb.py
python src/gaussian_nb.py
python src/multivariate_nb.py
python src/gmm_nb.py
python src/kde_nb.py

# sklearn reference baseline
python src/random_forest.py
```

---

## Dataset

[Wine Quality Dataset](https://www.kaggle.com/datasets/yasserh/wine-quality-dataset) — 1,143 samples of Vinho Verde wines with 11 physicochemical features (acidity, pH, alcohol, sulfates, etc.) and an expert quality score from 3 to 8.

Top predictive features identified via Random Forest importance scores:

| Feature | Importance |
|---|---|
| Alcohol Content | 0.1459 |
| Sulphates | 0.1190 |
| Volatile Acidity | 0.1050 |

---

## Why Not Just Use sklearn?

Because understanding *why* a model works requires building it. The from-scratch implementations expose every design decision — bin boundaries, Laplace smoothing, covariance regularization, log-space computation for numerical stability — that sklearn abstracts away. The sklearn Random Forest is included purely as a performance ceiling reference.

---

## Course Context

**Pattern Recognition** — Bursa Uludağ University, Computer Engineering  
Advisor: Prof. Dr. Ahmet Emir Dirik