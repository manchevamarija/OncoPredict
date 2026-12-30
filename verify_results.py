"""Recalculate selected published summaries from aggregate outputs."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"

def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))

def check(actual, expected):
    if actual != expected:
        raise ValueError(f"Expected {expected}, got {actual}")

def main():
    r, = [x for x in rows("STEP2A_results_A_D.csv")
          if x["mechanism"] == "MCAR" and x["pattern"] == "SG" and float(x["p"]) == 0.25]
    a, b = float(r["IBS_A"]), float(r["IBS_B"])
    check(round(100 * (a - b) / a, 2), 4.62)
    c = {x["Metric"]: float(x["CPTAC_External"]) for x in rows("2B_reference.csv")}
    check([round(c[k], 4) for k in ("M0", "M1")], [0.792, 0.7903])
    check(round(c["M1"] - c["M0"] - c["Delta"], 10), 0)
    data = rows("OncoPredict_CPTAC_imputation.csv")
    for task in ("joint", "stage", "grade"):
        group = [x for x in data if x["target"] == task]
        check(sorted(x["model"] for x in group), ["A", "B", "MLP"])
        check({int(x["n"]) for x in group}, {110})
        check(min(group, key=lambda x: float(x["logloss"]))["model"], "MLP")
        if task == "joint":
            best = max(group, key=lambda x: float(x["accuracy"]))
            check((best["model"], round(100 * float(best["accuracy"]), 1)), ("B", 38.2))
    print("PASS: IBS reduction, external C-indices, joint accuracy and log-loss rankings")

if __name__ == "__main__":
    main()
