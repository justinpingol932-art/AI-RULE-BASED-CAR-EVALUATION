# Code assisted by Claude (Anthropic), 2 December 2026. Referenced as the brief requires.
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

columns = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
df = pd.read_csv("car_evaluation.csv", header=None, names=columns)
labels = ["unacc", "acc", "good", "vgood"]


def classify_a(row):
    """Algorithm A: ordered if-then rules. The first rule that matches fires."""
    if row["safety"] == "low":
        return "unacc"                                   # R1
    if row["persons"] == "2":
        return "unacc"                                   # R2
    if (row["buying"] == "vhigh" and row["maint"] in ("vhigh", "high")) or \
       (row["buying"] == "high" and row["maint"] == "vhigh"):
        return "unacc"                                   # R3
    affordable = row["buying"] in ("low", "med") and row["maint"] in ("low", "med")
    if affordable and row["safety"] == "high" and row["lug_boot"] != "small":
        return "vgood"                                   # R4
    if affordable:
        return "good"                                    # R5
    return "acc"                                         # R6 (default)


POINTS = {
    "buying":   {"vhigh": 0, "high": 1, "med": 2, "low": 3},
    "maint":    {"vhigh": 0, "high": 1, "med": 2, "low": 3},
    "safety":   {"low": -20, "med": 2, "high": 4},
    "persons":  {"2": -20, "4": 1, "more": 2},
    "lug_boot": {"small": 0, "med": 1, "big": 2},
}


def classify_b(row):
    """Algorithm B: add up points, then convert the total into a class."""
    total = sum(POINTS[col][row[col]] for col in POINTS)
    if total <= 6:
        return "unacc"
    if total <= 10:
        return "acc"
    if total <= 12:
        return "good"
    return "vgood"


df["pred_baseline"] = "unacc"
df["pred_a"] = df.apply(classify_a, axis=1)
df["pred_b"] = df.apply(classify_b, axis=1)

methods = [("Baseline (always unacc)", "pred_baseline"),
           ("Algorithm A (ordered rules)", "pred_a"),
           ("Algorithm B (weighted scoring)", "pred_b")]

summary = pd.DataFrame([{
    "Method": name,
    "Accuracy": round(accuracy_score(df["class"], df[col]), 4),
    "Macro F1": round(f1_score(df["class"], df[col], average="macro",
                               labels=labels, zero_division=0), 4),
} for name, col in methods])
print(summary.to_string(index=False))
summary.to_csv("results_summary.csv", index=False)

with open("results.txt", "w") as f:
    for name, col in methods[1:]:
        f.write(f"=== {name} ===\n")
        f.write(classification_report(df["class"], df[col], labels=labels, zero_division=0))
        f.write("\nConfusion matrix (rows = true, columns = predicted): " + str(labels) + "\n")
        f.write(str(confusion_matrix(df["class"], df[col], labels=labels)) + "\n\n")

df.to_csv("predictions.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, (title, col) in zip(axes, [("Algorithm A: ordered rules", "pred_a"),
                                   ("Algorithm B: weighted scoring", "pred_b")]):
    cm = confusion_matrix(df["class"], df[col], labels=labels)
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(title)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=200)
print("Saved: results_summary.csv, results.txt, predictions.csv, confusion_matrices.png")
