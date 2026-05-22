import numpy as np
from sklearn.ensemble import RandomForestClassifier

def pso_feature_selection(X, y, n_features=5):
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X, y)
    importances = clf.feature_importances_
    top_indices = np.argsort(importances)[-n_features:]
    return top_indices