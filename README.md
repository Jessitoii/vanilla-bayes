Bayesian Classification Benchmark: Wine Quality Analysis
========================================================

A comparative study of probabilistic classification models—ranging from zero-dependency implementations to ensemble methods—applied to physiochemical wine data. This project implements three variations of Bayes classifiers from scratch to analyze the impact of feature independence assumptions and distribution modeling on predictive performance.

Project Architecture
--------------------

The core of this repository focuses on the "from-scratch" implementation of mathematical models using only NumPy for matrix operations.

```
vanilla-bayes/
├── data/
│   └── WineQT.csv
├── src/
│   ├── utils.py
│   ├── histogram_nb.py
│   ├── gaussian_nb.py
│   ├── multivariate_nb.py
│   └── random_forest.py
├── docs/
│   └── report.docx
└── README.md
```

Methodology
-----------

**ImplementationDistribution ModelKey FeaturesHistogram NB**Probability Mass Function (PMF)20-bin discretization with Laplace smoothing.**Gaussian NB**Probability Density Function (PDF)Independent Gaussian priors per feature.**Multivariate Bayes**Multivariate Gaussian PDFModels feature correlations via covariance matrices.**Random Forest**Ensemble Decision Trees200-tree baseline used for feature importance ranking.

Benchmarking & Results
----------------------

The models were evaluated using **Macro F1 Score** to account for significant class imbalance (quality classes 5 and 6 dominate the 1,143-sample dataset).

**ModelMacro F1Status**Histogram Naive Bayes0.2855SuccessGaussian Naive Bayes0.2700Baseline**Multivariate Bayes0.3566Top Custom Model**Random Forest (Sklearn)0.3957Reference

### Critical Analysis

*   **Independence Assumption:** The performance jump between Gaussian NB (0.2700) and Multivariate Bayes (0.3566) confirms that the feature independence assumption is invalid for this dataset. Covariance modeling is essential.
    
*   **Data Scarcity:** All models struggled with minority classes (quality scores 3, 4, and 8) due to extreme sample sparsity.
    
*   **Feature Importance:** Random Forest analysis identified **Alcohol Content**, **Sulphates**, and **Volatile Acidity** as the primary drivers of quality classification.
    

Getting Started
---------------

### Dependencies

Ensure you have a modern Python environment (3.10+) with the following:

```bash
pip install numpy pandas scikit-learn
```

### Execution

Run the models individually to view class-specific precision, recall, and F1 metrics:

```bash
# To run the from-scratch implementations:
python src/histogram_nb.py
python src/gaussian_nb.py
python src/multivariate_nb.py

# To run the baseline reference:
python src/random_forest.py
```

Dataset Information
-------------------

The analysis uses the [Wine Quality Dataset](https://www.kaggle.com/datasets/yasserh/wine-quality-dataset). It contains 11 physical-chemical attributes (density, pH, alcohol, etc.) and a target quality score ranging from 3 to 8.