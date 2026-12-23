import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

def adjusted_classes(pred_prob, threshold):
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must lie between 0 and 1")
    return (np.asarray(pred_prob) >= threshold).astype(int).tolist()

def conf_matrix(ytest, lr_pred_prb, threshold=0.5):
    pred = adjusted_classes(lr_pred_prb, threshold)
    tn, fp, fn, tp = confusion_matrix(ytest, pred, labels=[0, 1]).ravel()
    print(pd.DataFrame([[tp, fn], [fp, tn]], index=['Survived','Not Survived'], columns=['pred_Survived','pred_Not Survived']))
    print('Accuracy:', accuracy_score(ytest, pred) * 100)
    print('Precision:', precision_score(ytest, pred, zero_division=0) * 100)
    print('Recall:', recall_score(ytest, pred, zero_division=0) * 100)
    print('F1:', f1_score(ytest, pred, zero_division=0) * 100)
    print('TPR:', tp / (tp + fn) if tp + fn else 0.0,
          'FPR:', fp / (fp + tn) if fp + tn else 0.0)
