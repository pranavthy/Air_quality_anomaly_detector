from sklearn.neighbors import KNeighborsClassifier
import numpy as np

class KNNManual:
    def __init__(self, n_neighbors=5, weights='uniform'):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.model = KNeighborsClassifier(n_neighbors=self.n_neighbors, weights=self.weights)

    def fit(self, X, y):
        """Train the KNN model."""
        self.model.fit(X, y)

    def predict(self, X):
        """Predict labels for new data."""
        return self.model.predict(X)

    def predict_proba(self, X):
        """Predict probabilities (if available)."""
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)[:, 1]
        else:
            return np.zeros(X.shape[0])
