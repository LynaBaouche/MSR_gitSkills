import sqlite3
import pandas as pd
from project_config import RAW_DB_URI

conn = sqlite3.connect(RAW_DB_URI, uri=True)

df = pd.read_sql_query("""
    SELECT a.repo_full_name,
           a.file_sha,
           r.description
    FROM artifacts a
    LEFT JOIN repos r
        ON a.repo_full_name = r.full_name
""", conn)

conn.close()


# 1. Nombre de contenus distincts par dépôt

depots = df.groupby("repo_full_name").agg(
    nb_contenus=("file_sha", "nunique"),
    nb_occurrences=("file_sha", "size"),
    description=("description", "first")
).reset_index()


# 2. Distribution

print("\n=== DISTRIBUTION ===")

print(depots["nb_contenus"].describe(
    percentiles=[0.5, 0.75, 0.90, 0.95,
                 0.99, 0.995, 0.999]
))


# 3. Dépôts contenant le plus de skills

print("\n=== TOP 20 DEPOTS ===")

top20 = depots.sort_values(
    "nb_contenus", ascending=False
).head(20)

print(top20[
    ["repo_full_name", "nb_contenus", "nb_occurrences"]
].to_string(index=False))


# 4. Comparaison des seuils

print("\n=== COMPARAISON DES SEUILS ===")

resultats = []

for seuil in [5, 10, 25, 50, 100, 200]:

    agregateurs = depots[
        depots["nb_contenus"] > seuil
    ]

    occurrences_agregateurs = df[
        df["repo_full_name"].isin(
            agregateurs["repo_full_name"]
        )
    ]

    resultats.append({
        "seuil": seuil,
        "nb_depots": len(agregateurs),
        "pct_depots": round(
            len(agregateurs) / len(depots) * 100, 2
        ),
        "nb_occurrences": len(occurrences_agregateurs),
        "pct_occurrences": round(
            len(occurrences_agregateurs) / len(df) * 100, 2
        ),
        "nb_contenus_concernes":
            occurrences_agregateurs["file_sha"].nunique()
    })

print(pd.DataFrame(resultats).to_string(index=False))


# 5. Description des agrégateurs potentiels

print("\n=== DEPOTS AVEC PLUS DE 100 CONTENUS ===")

agregateurs = depots[
    depots["nb_contenus"] > 100
].sort_values("nb_contenus", ascending=False)

print(agregateurs[
    ["repo_full_name", "nb_contenus", "description"]
].to_string(index=False))