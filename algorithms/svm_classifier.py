from sklearn.svm import SVC
import numpy as np

class SVMManual:
    def __init__(self, kernel="rbf", C=1.0):
        self.kernel = kernel
        self.C = C
        self.model = SVC(kernel=self.kernel, C=self.C, probability=True, random_state=42)

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)[:, 1]
        else:
            # For kernels that do not support probability=True
            return np.zeros(X.shape[0])
