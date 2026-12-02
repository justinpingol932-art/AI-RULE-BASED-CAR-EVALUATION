# Code assisted by Claude (Anthropic), 2 December 2026. Referenced as the brief requires.
import pandas as pd

columns = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
df = pd.read_csv("car_evaluation.csv", header=None, names=columns)

print("Shape (rows, columns):", df.shape)
print(df.head())
print("\nClass counts:")
print(df["class"].value_counts())
print("\nMissing values:")
print(df.isna().sum())
print("\nDuplicate rows:", df.duplicated().sum())
