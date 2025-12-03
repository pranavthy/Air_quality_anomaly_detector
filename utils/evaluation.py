from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

def accuracy(y_true, y_pred):
    return accuracy_score(y_true, y_pred)

def metrics(y_true, y_pred, probs=None):
    res = {}
    res['accuracy'] = accuracy_score(y_true, y_pred)
    res['precision'] = precision_score(y_true, y_pred, zero_division=0)
    res['recall'] = recall_score(y_true, y_pred, zero_division=0)
    res['f1'] = f1_score(y_true, y_pred, zero_division=0)
    
    if probs is not None:
        try:
            res['auc'] = roc_auc_score(y_true, probs)
        except Exception:
            res['auc'] = None
    else:
        res['auc'] = None
    
    res['confusion_matrix'] = confusion_matrix(y_true, y_pred)
    return res