import sqlite3
import pandas as pd

from project_config import FULL_CLEAN_DB_PATH


#Connexion à la base complète en lecture seule


conn = sqlite3.connect(
    FULL_CLEAN_DB_PATH.as_uri() + "?mode=ro",
    uri=True
)

#Extraction des informations nécessaires


query = """
SELECT
    full_name,
    nb_contenus_distincts,
    nb_occurrences,
    agregateur,
    agregateur_50,
    agregateur_200
FROM repositories
"""

df = pd.read_sql_query(query, conn)

conn.close()

print("Nombre de depots :", len(df))

#Statistiques descriptives


print("\n=== DISTRIBUTION DES CONTENUS PAR DEPOT ===")

print(
    df["nb_contenus_distincts"].describe(
        percentiles=[
            0.50,
            0.75,
            0.90,
            0.95,
            0.99,
            0.995,
            0.999
        ]
    )
)

#Les 20 depots les plus concentres


print("\n=== TOP 20 DES DEPOTS ===")

top20 = df.nlargest(
    20,
    "nb_contenus_distincts"
)

print(
    top20[
        [
            "full_name",
            "nb_contenus_distincts",
            "nb_occurrences"
        ]
    ].to_string(index=False)
)

#Analyse des differents seuils


print("\n=== ANALYSE DES SEUILS ===")

total_depots = len(df)
total_occurrences = df["nb_occurrences"].sum()

resultats = []

for seuil in [50, 100, 200, 500, 1000]:

    agregateurs = df[
        df["nb_contenus_distincts"] > seuil
    ]

    nb_depots = len(agregateurs)

    nb_occurrences = agregateurs[
        "nb_occurrences"
    ].sum()

    resultats.append({
        "seuil": seuil,
        "nb_depots": nb_depots,
        "pct_depots": 100 * nb_depots / total_depots,
        "nb_occurrences": nb_occurrences,
        "pct_occurrences":
            100 * nb_occurrences / total_occurrences
    })

resultats = pd.DataFrame(resultats)

print(resultats.round(4).to_string(index=False))

#Verification des indicateurs enregistres


print("\n=== CONTROLES DE COHERENCE ===")

for seuil, colonne in [
    (50, "agregateur_50"),
    (100, "agregateur"),
    (200, "agregateur_200")
]:

    attendu = (
        df["nb_contenus_distincts"] > seuil
    ).astype(int)

    incoherences = (
        df[colonne] != attendu
    ).sum()

    print(
        f"Seuil {seuil} : "
        f"{incoherences} incoherences"
    )

print("\nAnalyse terminee.")

# ============================================================
# 7. Export des resultats
# ============================================================

from project_config import RESULTS_DIR

dossier_sortie = RESULTS_DIR / "audit_full"

dossier_sortie.mkdir(
    parents=True,
    exist_ok=True
)

# Distribution descriptive

distribution = df["nb_contenus_distincts"].describe(
    percentiles=[
        0.50,
        0.75,
        0.90,
        0.95,
        0.99,
        0.995,
        0.999
    ]
)

distribution.to_csv(
    dossier_sortie / "distribution_contenus_depots.csv",
    sep=";",
    encoding="utf-8-sig",
    header=["valeur"]
)

# Analyse des seuils

resultats.to_csv(
    dossier_sortie / "analyse_seuils_agregateurs.csv",
    sep=";",
    encoding="utf-8-sig",
    index=False
)

# Top 20 des depots

top20.to_csv(
    dossier_sortie / "top20_depots.csv",
    sep=";",
    encoding="utf-8-sig",
    index=False
)

print("\nResultats enregistres dans :", dossier_sortie)