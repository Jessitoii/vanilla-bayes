"""
Loads the WineQT dataset and performs basic exploratory data analysis (EDA).
Outputs dataset shape, data types, class distribution, and null value counts.
"""

import pandas as pd

df = pd.read_csv("data/WineQT.csv")
print(df.shape)
print(df.dtypes)
print(df["quality"].value_counts().sort_index())
print(df.isnull().sum())
