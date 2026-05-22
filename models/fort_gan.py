import numpy as np

class FORTGANDemo:
    def __init__(self):
        self.is_trained = False

    def predict(self, X):
        # Dummy fallback: mean + noise
        probs = X.mean(axis=1) + np.random.normal(0, 0.05, size=len(X))
        probs = np.clip(probs, 0, 1)
        labels = ['Threat' if p > 0.5 else 'Normal' for p in probs]
        return probs, labels