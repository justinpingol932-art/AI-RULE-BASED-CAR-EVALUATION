# Code assisted by Claude (Anthropic), 2 December 2026. Referenced as the brief requires.
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

columns = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
df = pd.read_csv("car_evaluation.csv", header=None, names=columns)

# Points per attribute value. Higher is better. Doors is ignored (no clear link to the class).
# A very large negative score acts as a knockout for the two cases the data showed to be always 'unacc'.
POINTS = {
    "buying":   {"vhigh": 0, "high": 1, "med": 2, "low": 3},
    "maint":    {"vhigh": 0, "high": 1, "med": 2, "low": 3},
    "safety":   {"low": -20, "med": 2, "high": 4},
    "persons":  {"2": -20, "4": 1, "more": 2},
    "lug_boot": {"small": 0, "med": 1, "big": 2},
}


def score_b(row):
    """Add up the points for each attribute value."""
    return sum(POINTS[col][row[col]] for col in POINTS)


def classify_b(row):
    """Algorithm B: convert the total score into a class using fixed bands."""
    total = score_b(row)
    if total <= 6:
        return "unacc"
    if total <= 10:
        return "acc"
    if total <= 12:
        return "good"
    return "vgood"


labels = ["unacc", "acc", "good", "vgood"]
df["predicted"] = df.apply(classify_b, axis=1)

print("Baseline (always 'unacc') accuracy:", round((df["class"] == "unacc").mean(), 4))
print("Algorithm B accuracy:", round(accuracy_score(df["class"], df["predicted"]), 4))
print("Algorithm B macro F1:", round(f1_score(df["class"], df["predicted"], average="macro"), 4))
print("\nPer-class report:")
print(classification_report(df["class"], df["predicted"], labels=labels, zero_division=0))
print("Confusion matrix (rows = true, columns = predicted):", labels)
print(confusion_matrix(df["class"], df["predicted"], labels=labels))
