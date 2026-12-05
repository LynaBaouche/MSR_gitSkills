import sqlite3
import pandas as pd
from project_config import RAW_DB_URI

conn = sqlite3.connect(RAW_DB_URI, uri=True)

df = pd.read_sql_query("""
    SELECT file_sha,
           repo_full_name,
           body_chars,
           frontmatter_valid,
           has_scripts,
           dedup_primary,
           content_fetched,
           composition_fetched,
           composition_truncated
    FROM artifacts
""", conn)

# Calculer le nombre de dépôts distincts par skill
reutilisation = (
    df.groupby("file_sha")["repo_full_name"]
    .nunique()
    .reset_index(name="nb_repos")
)

# Conserver les occurrences représentatives
skills = df[df["dedup_primary"] == 1].copy()

# Ajouter le nombre de dépôts
skills = skills.merge(
    reutilisation,
    on="file_sha",
    how="left"
)

# Identifier les skills réutilisés
skills["reutilise"] = (skills["nb_repos"] > 1).astype(int)

# Vérifier le résultat
print("Dimensions :", skills.shape)

print("\nNombre de contenus distincts :")
print(skills["file_sha"].nunique())

print("\nValeurs manquantes :")
print(skills.isnull().sum())

print("\nRépartition des skills :")
print(skills["reutilise"].value_counts())

print("\nCollecte des fichiers associés :")
print(skills["composition_truncated"].value_counts(dropna=False))

print("\nStatistiques sur le nombre de dépôts :")
print(skills["nb_repos"].describe())

conn.close()