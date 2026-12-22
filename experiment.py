"""Refuse to decide below a confidence level and measure what is left."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

SEED = 199


def selective(prob, y, classes, level):
    conf = prob.max(1)
    keep = conf >= level
    acc = np.mean(classes[prob[keep].argmax(1)] == y[keep]) if keep.any() else np.nan
    return float(keep.mean()), float(acc)


def run():
    X, y = load_digits(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, random_state=SEED, stratify=y)
    m = RandomForestClassifier(200, random_state=SEED).fit(Xtr, ytr)
    prob = m.predict_proba(Xte)
    rows = []
    for level in (0.0, 0.3, 0.5, 0.7):
        share, acc = selective(prob, yte, m.classes_, level)
        rows.append({"min_confidence": level, "decided_by_model": share, "accuracy_on_those": acc})
    table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(table.decided_by_model, table.accuracy_on_those, "o-")
    ax.set_xlabel("share of cases the model decides")
    ax.set_ylabel("accuracy on those")
    return table, fig


if __name__ == "__main__":
    from report import save

    save(*run())
