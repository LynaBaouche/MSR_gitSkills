import sys
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path

# Import de project_config.py depuis le dossier parent (scripts/)
sys.path.append(str(Path(__file__).resolve().parent.parent))
from project_config import RAW_DB_URI, RESULTS_DIR

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

conn = sqlite3.connect(RAW_DB_URI, uri=True)
df = pd.read_sql_query("""
    SELECT a.repo_full_name, a.path, a.file_sha, a.content,
           a.content_fetched, a.content_sha_ok, a.dedup_primary,
           r.owner, r.is_fork, r.stars, r.description AS repo_description, r.metadata_fetched
    FROM artifacts a
    LEFT JOIN repos r ON a.repo_full_name = r.full_name
    WHERE r.metadata_fetched = 1 AND a.file_sha IS NOT NULL
""", conn)
conn.close()

# Résolution du contenu via file_sha (pour conserver les doublons non retéléchargés)
valid_contents = (
    df[(df["content_fetched"] == 1) & (df["content_sha_ok"] == 1) & (df["content"].notna())]
    .drop_duplicates("file_sha")
    .set_index("file_sha")["content"]
)
df["resolved_content"] = df["content"].fillna(df["file_sha"].map(valid_contents))
df = df[df["resolved_content"].notna() & (df["resolved_content"].str.strip() != "")].copy()

# Comptage du nombre de skills par dépôt
repo_stats = (
    df.groupby(["repo_full_name", "owner", "is_fork"], dropna=False)
    .agg(
        skill_count=("file_sha", "count"),
        unique_shas=("file_sha", "nunique"),
        stars=("stars", "first"),
        repo_description=("repo_description", "first"),
    )
    .reset_index()
)

print("=== 1. DISTRIBUTION DU NOMBRE DE SKILLS PAR DÉPÔT ===")
print(f"Nombre total de dépôts : {len(repo_stats)}")
print(f"Nombre total d'occurrences de skills : {len(df)}")
for p in [50, 75, 90, 95, 99]:
    print(f"  Percentile P{p:<2} : {np.percentile(repo_stats['skill_count'], p):.1f} skills/dépôt")
print(f"  Maximum        : {repo_stats['skill_count'].max()} skills/dépôt")

print("\n=== 2. TOP 10 DES PLUS GROS DÉPÔTS ===")
print(
    repo_stats.sort_values("skill_count", ascending=False)
    [["repo_full_name", "skill_count", "unique_shas", "is_fork", "stars"]]
    .head(10)
    .to_string(index=False)
)

# Comparaison de 3 critères d'identification d'agrégateurs
AGG_KEYWORDS = r"\b(skills|awesome|collection|hub|marketplace|curated|library|pack|catalog|directory)\b"
is_kw = (
    repo_stats["repo_full_name"].str.lower().str.contains(AGG_KEYWORDS, regex=True, na=False) |
    repo_stats["repo_description"].str.lower().str.contains(AGG_KEYWORDS, regex=True, na=False)
)

criteria = {
    "Seuil large (>= 5 skills)": repo_stats["skill_count"] >= 5,
    "Critère hybride (>= 10 skills OU >= 5 + mots-clés)": (repo_stats["skill_count"] >= 10) | ((repo_stats["skill_count"] >= 5) & is_kw),
    "Seuil strict (>= 10 skills)": repo_stats["skill_count"] >= 10,
}

print("\n=== 3. SENSIBILITÉ DU CRITÈRE D'AGRÉGATEUR ===")
summary_rows = []
for name, mask in criteria.items():
    agg_set = set(repo_stats.loc[mask, "repo_full_name"])
    n_repos = len(agg_set)
    pct_repos = n_repos / len(repo_stats) * 100
    n_skills = df["repo_full_name"].isin(agg_set).sum()
    pct_skills = n_skills / len(df) * 100
    print(f"{name:<52} | Dépôts: {n_repos:4d} ({pct_repos:5.2f}%) | Skills concentrés: {n_skills:5d} ({pct_skills:5.2f}%)")
    summary_rows.append({
        "Critere": name,
        "Nb_depots_agregateur": n_repos,
        "Pct_depots": round(pct_repos, 2),
        "Nb_skills_agregateur": n_skills,
        "Pct_skills": round(pct_skills, 2),
    })

out_csv = RESULTS_DIR / "RQ1"/"rq1_aggregators_summary.csv"
pd.DataFrame(summary_rows).to_csv(out_csv, index=False)
print(f"\nTableau sauvegardé dans : {out_csv}")