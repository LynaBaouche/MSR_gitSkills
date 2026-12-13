import sys
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from project_config import CLEAN_DB_PATH, RESULTS_DIR

RQ1_RESULTS_DIR = RESULTS_DIR / "RQ1"
RQ1_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

if not CLEAN_DB_PATH.exists():
    raise FileNotFoundError(f"Base introuvable : {CLEAN_DB_PATH}")

# Lecture de la table légère repositories (282 200 dépôts)
conn = sqlite3.connect(f"{CLEAN_DB_PATH.as_uri()}?mode=ro", uri=True)
try:
    repo_stats = pd.read_sql_query("""
        SELECT
            full_name AS repo_full_name,
            owner,
            is_fork,
            stars,
            description AS repo_description,
            nb_occurrences AS skill_count,
            nb_contenus_distincts AS unique_shas,
            agregateur,
            agregateur_50,
            agregateur_200,
            agregateur_hybride_rq1
        FROM repositories
        WHERE nb_occurrences > 0
    """, conn)
finally:
    conn.close()

total_repos = len(repo_stats)
total_occ = int(repo_stats["skill_count"].sum())

print("=== 1. DISTRIBUTION DU NOMBRE DE SKILLS PAR DÉPÔT (DATASET COMPLET) ===")
print(f"Nombre total de dépôts avec skills retenus : {total_repos:,}")
print(f"Nombre total d'occurrences retenues        : {total_occ:,}")

for label, col in [("Occurrences", "skill_count"), ("Contenus distincts", "unique_shas")]:
    print(f"\n  [{label} par dépôt]")
    for p in [50, 75, 90, 95, 99, 99.5, 99.9]:
        print(f"    P{p:<4} : {np.percentile(repo_stats[col], p):.1f}")
    print(f"    Max   : {repo_stats[col].max():,}")

print("\n=== 2. TOP 15 DES PLUS GROS DÉPÔTS ===")
print(
    repo_stats.sort_values("unique_shas", ascending=False)
    [["repo_full_name", "unique_shas", "skill_count", "is_fork", "stars"]]
    .head(15)
    .to_string(index=False)
)

# Critère hybride RQ1 (regex non capturante pour éviter les warnings pandas)
AGG_KEYWORDS = r"\b(?:skills|awesome|collection|hub|marketplace|curated|library|pack|catalog|directory)\b"
is_kw = (
    repo_stats["repo_full_name"].str.lower().str.contains(AGG_KEYWORDS, regex=True, na=False)
    | repo_stats["repo_description"].str.lower().str.contains(AGG_KEYWORDS, regex=True, na=False)
)

criteria = [
    ("Seuil large (>= 5 occurrences)", repo_stats["skill_count"] >= 5),
    ("Seuil strict (>= 10 occurrences)", repo_stats["skill_count"] >= 10),
    ("Critère hybride RQ1 (>= 10 occ. OU >= 5 + mots-clés)", (repo_stats["skill_count"] >= 10) | ((repo_stats["skill_count"] >= 5) & is_kw)),
    ("Seuil commun sensibilité (> 50 contenus distincts)", repo_stats["unique_shas"] > 50),
    ("Seuil commun principal (> 100 contenus distincts)", repo_stats["unique_shas"] > 100),
    ("Seuil commun sensibilité (> 200 contenus distincts)", repo_stats["unique_shas"] > 200),
    ("Seuil haut sensibilité (> 500 contenus distincts)", repo_stats["unique_shas"] > 500),
    ("Seuil extrême sensibilité (> 1000 contenus distincts)", repo_stats["unique_shas"] > 1000),
]

print("\n=== 3. SENSIBILITÉ DU CRITÈRE D'AGRÉGATEUR ===")
summary_rows = []
for name, mask in criteria:
    n_repos = int(mask.sum())
    pct_repos = n_repos / total_repos * 100
    n_occ = int(repo_stats.loc[mask, "skill_count"].sum())
    pct_occ = n_occ / total_occ * 100
    print(f"{name:<54} | Dépôts: {n_repos:6,d} ({pct_repos:5.2f}%) | Occurrences: {n_occ:9,d} ({pct_occ:5.2f}%)")
    summary_rows.append({
        "Critere": name,
        "Nb_depots_agregateur": n_repos,
        "Pct_depots": round(pct_repos, 2),
        "Nb_skills_agregateur": n_occ,
        "Pct_skills": round(pct_occ, 2),
    })

out_csv = RQ1_RESULTS_DIR / "rq1_aggregators_summary.csv"
pd.DataFrame(summary_rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
print(f"\nTableau sauvegardé dans : {out_csv}")