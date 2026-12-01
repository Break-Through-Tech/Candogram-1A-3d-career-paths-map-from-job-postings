"""Export the career map data for the JavaScript website (web/).

Reads the same files as notebooks/UMAP.py (embedding_input.csv, the cached
embeddings_2d.npy coordinates and edges.csv) and writes web/data/career_map.json.
Re-run this whenever the data pipeline changes:  python scripts/export_web_data.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "web" / "data" / "career_map.json"

LEVELS = ["Student", "Entry-Level", "Experienced (non-manager)", "Manager", "Executive"]

df = pd.read_csv(DATA / "embedding_input.csv")
coords = np.load(DATA / "embeddings_2d.npy")
if len(coords) != len(df):
    raise ValueError(f"{len(coords)} UMAP points but {len(df)} rows - re-run UMAP.py first.")

df["Business Title"] = df["Business Title"].fillna("N/A").astype(str)
df["Career Level"] = df["Career Level"].fillna("Unknown").astype(str)


def text(value):
    return "" if pd.isna(value) else str(value).strip()


def num(value):
    return None if pd.isna(value) else round(float(value))




def readable(value):
    """Original posting text (proper capitalisation) with markdown asterisks and extra spaces removed."""
    return " ".join(text(value).replace("*", " ").split())

jobs = []
for i, row in df.iterrows():
    desc = readable(row.get("Job Description"))
    jobs.append({
        "x": round(float(coords[i, 0]), 4),
        "y": round(float(coords[i, 1]), 4),
        "title": row["Business Title"],
        "level": row["Career Level"],
        "agency": text(row.get("Agency")).title(),
        "category": text(row.get("Job Category")),
        "salaryFrom": num(row.get("Salary Range From")),
        "salaryTo": num(row.get("Salary Range To")),
        "salaryFreq": text(row.get("Salary Frequency")),
        "desc": desc[:400],
    })

edges = pd.read_csv(DATA / "edges.csv").sort_values("distance")
edge_list = [[int(s), int(t)] for s, t in zip(edges["source"], edges["target"])]

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({"levels": LEVELS, "jobs": jobs, "edges": edge_list}, separators=(",", ":")))
print(f"Wrote {OUT.relative_to(ROOT)}: {len(jobs)} jobs, {len(edge_list)} edges, "
      f"{OUT.stat().st_size / 1e6:.2f} MB")
