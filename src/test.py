"""
Quick sanity check script for data loading and train-test splitting functionality.
Ensures the utilities return arrays of the expected dimensions.
"""

from utils import load_data, train_test_split, f1_per_class

X, y = load_data()
X_train, X_test, y_train, y_test = train_test_split(X, y)
print(X_train.shape, X_test.shape)
