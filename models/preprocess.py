import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler

def preprocess_data(df, n_components=10):
    pca = PCA(n_components=min(n_components, df.shape[1]))
    pca_features = pca.fit_transform(df)
    scaler = MinMaxScaler()
    normalized = scaler.fit_transform(pca_features)
    return normalized, pca, scaler