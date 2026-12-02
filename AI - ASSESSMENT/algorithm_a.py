# Code assisted by Claude (Anthropic), 2 December 2026. Referenced as the brief requires.
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

columns = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
df = pd.read_csv("car_evaluation.csv", header=None, names=columns)


def classify_a(row):
    """Algorithm A: ordered if-then rules. The first rule that matches fires."""
    # R1: unsafe cars are never acceptable (576 of 576 in the data)
    if row["safety"] == "low":
        return "unacc"
    # R2: two-seater cars are never acceptable (576 of 576 in the data)
    if row["persons"] == "2":
        return "unacc"
    # R3: very expensive to buy and to maintain
    if (row["buying"] == "vhigh" and row["maint"] in ("vhigh", "high")) or \
       (row["buying"] == "high" and row["maint"] == "vhigh"):
        return "unacc"
    affordable = row["buying"] in ("low", "med") and row["maint"] in ("low", "med")
    # R4: affordable, high safety and a usable boot
    if affordable and row["safety"] == "high" and row["lug_boot"] != "small":
        return "vgood"
    # R5: affordable but not top safety/space
    if affordable:
        return "good"
    # R6: default for everything else
    return "acc"


labels = ["unacc", "acc", "good", "vgood"]
df["predicted"] = df.apply(classify_a, axis=1)

print("Baseline (always 'unacc') accuracy:", round((df["class"] == "unacc").mean(), 4))
print("Algorithm A accuracy:", round(accuracy_score(df["class"], df["predicted"]), 4))
print("Algorithm A macro F1:", round(f1_score(df["class"], df["predicted"], average="macro"), 4))
print("\nPer-class report:")
print(classification_report(df["class"], df["predicted"], labels=labels, zero_division=0))
print("Confusion matrix (rows = true, columns = predicted):", labels)
print(confusion_matrix(df["class"], df["predicted"], labels=labels))
