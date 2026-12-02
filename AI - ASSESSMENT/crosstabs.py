# Code assisted by Claude (Anthropic), 2 December 2026. Referenced as the brief requires.
import pandas as pd

columns = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
df = pd.read_csv("car_evaluation.csv", header=None, names=columns)

for col in columns[:-1]:
    print(f"\n=== {col} vs class ===")
    print(pd.crosstab(df[col], df["class"]))
