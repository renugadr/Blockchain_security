# train_model.py
import pandas as pd
import numpy as np
import joblib
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# -------------------------------
# 1. Load your financial fraud dataset (convert Excel to CSV first)
# -------------------------------
df = pd.read_excel(r"C:\Users\UNITED\Documents\security\Dataset\Financial Dataset (Synthetic)\dataset_fraude_muestra_gratuita.xlsx")

# Separate features and target
X = df.drop(columns=['transaccion_id', 'es_fraude'])  # drop ID and target
y = df['es_fraude']

# Convert categorical columns (ubicacion, tipo_dispositivo) to numeric using one-hot encoding
X = pd.get_dummies(X, columns=['ubicacion', 'tipo_dispositivo'], drop_first=True)

# -------------------------------
# 2. Preprocessing (same as in demo)
# -------------------------------
# PCA to reduce to 10 components (or less if fewer features)
n_components = min(10, X.shape[1])
pca = PCA(n_components=n_components)
X_pca = pca.fit_transform(X)

# Min-Max scaling
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X_pca)

# -------------------------------
# 3. Feature selection (using RandomForest importance as proxy for PSO)
# -------------------------------
# Train a temporary RandomForest to get feature importances
temp_rf = RandomForestClassifier(n_estimators=50, random_state=42)
temp_rf.fit(X_scaled, y)
importances = temp_rf.feature_importances_
# Select top 5 features
n_selected = 5
selected_indices = np.argsort(importances)[-n_selected:]
X_selected = X_scaled[:, selected_indices]

# -------------------------------
# 4. Train final classifier on the selected features
# -------------------------------
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_selected, y)

# -------------------------------
# 5. Save all necessary objects
# -------------------------------
joblib.dump(pca, 'models/pca.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(selected_indices, 'models/selected_indices.pkl')
joblib.dump(clf, 'models/threat_classifier.pkl')

print("✅ Model training complete. All objects saved in 'models/' folder.")