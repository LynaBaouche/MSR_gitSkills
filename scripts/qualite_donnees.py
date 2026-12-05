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

# Dimensions du dataset
print("Dimensions :", df.shape)

# Nombre de valeurs manquantes
print("\nValeurs manquantes :")
print(df.isnull().sum())

# Nombre de contenus distincts
print("\nNombre de skills distincts :")
print(df["file_sha"].nunique())

# Distribution des variables
colonnes = [
    "frontmatter_valid",
    "has_scripts",
    "dedup_primary",
    "content_fetched",
    "composition_fetched",
    "composition_truncated"
]

for colonne in colonnes:
    print("\nDistribution de", colonne)
    print(df[colonne].value_counts(dropna=False))

# Nombre de dépôts distincts par skill
reutilisation = df.groupby("file_sha")["repo_full_name"].nunique()

print("\nSkills présents dans un seul dépôt :")
print((reutilisation == 1).sum())

print("\nSkills présents dans plusieurs dépôts :")
print((reutilisation > 1).sum())

conn.close()