
import sys
import sqlite3
import math
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from project_config import FULL_CLEAN_DB_PATH, RESULTS_DIR


# ============================================================
# 1. CONFIGURATION ET CONNEXION
# ============================================================

print("=== ANALYSE DESCRIPTIVE RQ2 - DATASET COMPLET ===")

RQ2_DIR = RESULTS_DIR / "RQ2"
RQ2_DIR.mkdir(parents=True, exist_ok=True)

if not FULL_CLEAN_DB_PATH.exists():
    raise FileNotFoundError("La base complete est absente.")

db_uri = FULL_CLEAN_DB_PATH.as_uri() + "?mode=ro"

conn = sqlite3.connect(db_uri, uri=True)

# Optimisation de la memoire
conn.execute("PRAGMA cache_size = -32768")
conn.execute("PRAGMA temp_store = FILE")


# ============================================================
# 2. DEFINITION DES POPULATIONS
# ============================================================

condition_contenu = """
    body_chars IS NOT NULL
    AND frontmatter_valid IS NOT NULL
    AND reutilise IS NOT NULL
"""

condition_composition = """
    composition_complete = 1
    AND has_scripts IS NOT NULL
    AND has_references IS NOT NULL
    AND sibling_count IS NOT NULL
    AND reutilise IS NOT NULL
"""

populations = {
    "Contenu": condition_contenu,
    "Composition": condition_composition
}


# ============================================================
# 3. FONCTIONS UTILITAIRES
# ============================================================

def tableau(query):
    return pd.read_sql_query(query, conn)


def verifier(condition, message):

    if not condition:
        raise ValueError(message)

    print(message, ": OK")


def nom_groupe(groupe):

    return (
        "Reutilises"
        if groupe == 1
        else "Non reutilises"
    )


def exporter(df, nom_fichier):

    chemin = RQ2_DIR / nom_fichier

    df.to_csv(
        chemin,
        index=False,
        sep=";",
        encoding="utf-8-sig"
    )

    verification = pd.read_csv(
        chemin,
        sep=";",
        encoding="utf-8-sig"
    )

    pd.testing.assert_frame_equal(
        verification,
        df,
        check_dtype=False,
        check_exact=False,
        rtol=1e-10,
        atol=1e-10
    )

    print(
        f"{nom_fichier} : "
        f"{len(df)} lignes - Export OK"
    )


# ============================================================
# 4. STATISTIQUES QUANTITATIVES PONDEREES
# ============================================================

def statistiques_quantitatives(variable, condition, groupe):

    # Extraction des valeurs distinctes et de leurs frequences

    distribution = tableau(f"""
        SELECT
            {variable} AS valeur,
            COUNT(*) AS frequence

        FROM skills

        WHERE ({condition})
          AND reutilise = {groupe}
          AND {variable} IS NOT NULL

        GROUP BY {variable}
        ORDER BY {variable}
    """)

    if distribution.empty:
        raise ValueError(
            f"Population vide : {variable}, groupe {groupe}"
        )

    valeurs = distribution["valeur"].to_numpy(
        dtype=np.float64
    )

    frequences = distribution["frequence"].to_numpy(
        dtype=np.int64
    )

    n = int(frequences.sum())

    # Moyenne ponderee

    moyenne = np.sum(
        valeurs * frequences
    ) / n

    # Ecarts a la moyenne

    ecarts = valeurs - moyenne

    # Variance et ecart-type corriges

    if n > 1:

        variance = np.sum(
            frequences * ecarts ** 2
        ) / (n - 1)

        ecart_type = math.sqrt(variance)

    else:

        ecart_type = float("nan")

    # Calcul des quantiles exacts

    cumul = np.cumsum(frequences)

    def valeur_rang(rang):

        position = np.searchsorted(
            cumul,
            rang + 1,
            side="left"
        )

        return valeurs[position]

    def quantile(q):

        position = (n - 1) * q

        bas = math.floor(position)
        haut = math.ceil(position)

        valeur_bas = valeur_rang(bas)
        valeur_haut = valeur_rang(haut)

        return (
            valeur_bas
            + (position - bas)
            * (valeur_haut - valeur_bas)
        )

    q1 = quantile(0.25)
    mediane = quantile(0.50)
    q3 = quantile(0.75)
    p95 = quantile(0.95)

    # Calcul de l'asymetrie corrigee
    # Equivalent a pandas.Series.skew()

    if n < 3:

        asymetrie = float("nan")

    elif ecart_type == 0:

        asymetrie = 0.0

    else:

        asymetrie = (
            n / ((n - 1) * (n - 2))
        ) * np.sum(
            frequences
            * (ecarts / ecart_type) ** 3
        )

    # Proportion de valeurs nulles au sens numerique : zero

    nb_zeros = frequences[valeurs == 0].sum()

    proportion_zeros = 100 * nb_zeros / n

    return {
        "variable": variable,
        "groupe": nom_groupe(groupe),
        "effectif": n,
        "moyenne": moyenne,
        "ecart_type": ecart_type,
        "minimum": valeurs.min(),
        "Q1": q1,
        "mediane": mediane,
        "Q3": q3,
        "IQR": q3 - q1,
        "P95": p95,
        "maximum": valeurs.max(),
        "asymetrie": asymetrie,
        "proportion_zeros_pct": proportion_zeros
    }


try:

    # VERIFICATION DES POPULATIONS

    print("\n=== POPULATIONS D'ANALYSE RQ2 ===")

    bilan = {}

    for nom, condition in populations.items():

        effectif, distincts, reutilises, non_reutilises = (
            conn.execute(f"""
                SELECT
                    COUNT(*),
                    COUNT(DISTINCT file_sha),
                    SUM(reutilise = 1),
                    SUM(reutilise = 0)

                FROM skills

                WHERE {condition}
            """).fetchone()
        )

        verifier(
            effectif == distincts,
            "Unicite des contenus - " + nom
        )

        verifier(
            reutilises + non_reutilises == effectif,
            "Coherence des groupes - " + nom
        )

        verifier(
            reutilises > 0 and non_reutilises > 0,
            "Presence des deux groupes - " + nom
        )

        bilan[nom] = {
            "effectif": effectif,
            0: non_reutilises,
            1: reutilises
        }

        print("\nPopulation :", nom)
        print("Nombre de skills :", effectif)
        print("Skills reutilises :", reutilises)
        print("Skills non reutilises :", non_reutilises)

        print(
            "Taux de reutilisation :",
            f"{reutilises / effectif:.2%}"
        )

    # Comparaison avec le bilan de preparation.py

    bilan_preparation = pd.read_csv(
        RQ2_DIR / "bilan_populations.csv",
        sep=";",
        encoding="utf-8-sig"
    ).set_index("population")

    for nom in populations:

        ligne = bilan_preparation.loc[
            "Population " + nom.lower()
        ]

        verifier(
            bilan[nom]["effectif"] == ligne["effectif"]
            and bilan[nom][1] == ligne["reutilises"]
            and bilan[nom][0] == ligne["non_reutilises"],
            "Concordance avec preparation.py - " + nom
        )

    # ANALYSE DES VARIABLES QUANTITATIVES


    print("\n=== ANALYSE DES VARIABLES QUANTITATIVES ===")

    variables_quantitatives = [
        ("body_chars", "Contenu"),
        ("sibling_count", "Composition")
    ]

    resultats_quantitatifs = []

    for variable, population in variables_quantitatives:

        for groupe in [0, 1]:

            print(
                "Calcul :",
                variable,
                "-",
                nom_groupe(groupe),
                flush=True
            )

            stats = statistiques_quantitatives(
                variable,
                populations[population],
                groupe
            )

            verifier(
                stats["effectif"] == bilan[population][groupe],
                "Conservation des effectifs"
            )

            resultats_quantitatifs.append(stats)

    descriptif_quantitatif = pd.DataFrame(
        resultats_quantitatifs
    )

    print(
        descriptif_quantitatif
        .round(2)
        .to_string(index=False)
    )


    #ANALYSE DES VARIABLES BINAIRES
    print("\n=== ANALYSE DES VARIABLES BINAIRES ===")

    variables_binaires = [
        ("frontmatter_valid", "Contenu"),
        ("has_scripts", "Composition"),
        ("has_references", "Composition")
    ]

    resultats_binaires = []
    resultats_taux = []

    for variable, population in variables_binaires:

        condition = populations[population]

        # Extraction du tableau de contingence

        donnees = tableau(f"""
            SELECT
                {variable} AS modalite,
                reutilise,
                COUNT(*) AS effectif

            FROM skills

            WHERE ({condition})

            GROUP BY {variable}, reutilise
        """)

        verifier(
            donnees["modalite"].isin([0, 1]).all(),
            "Validite binaire - " + variable
        )

        verifier(
            donnees["reutilise"].isin([0, 1]).all(),
            "Validite de la cible - " + variable
        )

        contingence = donnees.pivot(
            index="modalite",
            columns="reutilise",
            values="effectif"
        ).reindex(
            index=[0, 1],
            columns=[0, 1]
        ).fillna(0).astype("int64")

        verifier(
            contingence.to_numpy().sum()
            == bilan[population]["effectif"],
            "Conservation des effectifs - " + variable
        )

        # Distribution de la caracteristique
        # selon le groupe de reutilisation

        for groupe in [0, 1]:

            nb_presence = int(
                contingence.loc[1, groupe]
            )

            nb_absence = int(
                contingence.loc[0, groupe]
            )

            effectif = nb_presence + nb_absence

            verifier(
                effectif == bilan[population][groupe],
                "Conservation du groupe "
                + str(groupe)
                + " - "
                + variable
            )

            resultats_binaires.append({
                "variable": variable,
                "groupe": nom_groupe(groupe),
                "effectif": effectif,
                "nb_presence": nb_presence,
                "nb_absence": nb_absence,
                "presence_pct":
                    100 * nb_presence / effectif,
                "absence_pct":
                    100 * nb_absence / effectif
            })

        # Taux de reutilisation selon la caracteristique

        for modalite in [0, 1]:

            nb_reutilises = int(
                contingence.loc[modalite, 1]
            )

            nb_non_reutilises = int(
                contingence.loc[modalite, 0]
            )

            effectif = (
                nb_reutilises + nb_non_reutilises
            )

            resultats_taux.append({
                "variable": variable,
                "modalite": modalite,
                "effectif": effectif,
                "nb_reutilises": nb_reutilises,
                "nb_non_reutilises": nb_non_reutilises,
                "taux_reutilisation_pct":
                    100 * nb_reutilises / effectif
                    if effectif > 0
                    else float("nan")
            })

    descriptif_binaire = pd.DataFrame(
        resultats_binaires
    )

    taux_reutilisation = pd.DataFrame(
        resultats_taux
    )

    print(
        "\n--- Distribution des caracteristiques "
        "par groupe ---"
    )

    print(
        descriptif_binaire
        .round(2)
        .to_string(index=False)
    )

    print(
        "\n--- Taux de reutilisation "
        "selon les caracteristiques ---"
    )

    print(
        taux_reutilisation
        .round(2)
        .to_string(index=False)
    )



    # CONTROLES FINAUX



    print("\n=== CONTROLES FINAUX ===")

    verifier(
        len(descriptif_quantitatif) == 4,
        "Nombre de resultats quantitatifs"
    )

    verifier(
        len(descriptif_binaire) == 6,
        "Nombre de resultats binaires"
    )

    verifier(
        len(taux_reutilisation) == 6,
        "Nombre de taux de reutilisation"
    )

    verifier(
        np.allclose(
            descriptif_binaire["presence_pct"]
            + descriptif_binaire["absence_pct"],
            100
        ),
        "Coherence des pourcentages"
    )

    verifier(
        (
            descriptif_quantitatif["minimum"]
            <= descriptif_quantitatif["Q1"]
        ).all()
        and (
            descriptif_quantitatif["Q1"]
            <= descriptif_quantitatif["mediane"]
        ).all()
        and (
            descriptif_quantitatif["mediane"]
            <= descriptif_quantitatif["Q3"]
        ).all()
        and (
            descriptif_quantitatif["Q3"]
            <= descriptif_quantitatif["maximum"]
        ).all(),
        "Coherence des quantiles"
    )

    # EXPORT DES RESULTATS
    print("\n=== EXPORT DES RESULTATS DESCRIPTIFS ===")

    exports = {
        "descriptif_quantitatif.csv":
            descriptif_quantitatif,

        "descriptif_binaire.csv":
            descriptif_binaire,

        "taux_reutilisation_caracteristiques.csv":
            taux_reutilisation
    }

    for nom_fichier, df in exports.items():

        exporter(df, nom_fichier)

    print("\nRepertoire des resultats :", RQ2_DIR)

    print(
        "\nAnalyse descriptive RQ2 "
        "sur le dataset complet terminee."
    )

finally:

    conn.close()
