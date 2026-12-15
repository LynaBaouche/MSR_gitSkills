
import sqlite3
import sys
import math
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from project_config import FULL_CLEAN_DB_PATH, RESULTS_DIR



# 1. CONFIGURATION ET CONNEXION


print("=== PREPARATION DES DONNEES - RQ2 FULL ===")

if not FULL_CLEAN_DB_PATH.exists():
    raise FileNotFoundError("La base complete est absente.")

rq2_results_dir = RESULTS_DIR / "RQ2"
rq2_results_dir.mkdir(parents=True, exist_ok=True)

db_uri = FULL_CLEAN_DB_PATH.as_uri() + "?mode=ro"

conn = sqlite3.connect(db_uri, uri=True)

# Limitation de la memoire utilisee par SQLite
conn.execute("PRAGMA cache_size = -32768")
conn.execute("PRAGMA temp_store = FILE")


def verifier(condition, message):
    if not condition:
        raise ValueError(message)
    print(message, ": OK")


def scalaire(query):
    return conn.execute(query).fetchone()[0]


def tableau(query):
    return pd.read_sql_query(query, conn)


def exporter(df, nom):
    chemin = rq2_results_dir / nom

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

    verifier(
        verification.shape == df.shape
        and verification.columns.tolist() == df.columns.tolist()
        and verification.isna().sum().equals(df.isna().sum()),
        "Export " + nom
    )


try:


    # 2. DEFINITION DES POPULATIONS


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

    condition_incomplete = f"""
        NOT ({condition_composition})
    """

    populations = {
        "Population initiale": "1 = 1",
        "Population contenu": condition_contenu,
        "Population composition": condition_composition,
        "Compositions exclues": condition_incomplete
    }

    variables = [
        "file_sha",
        "depot_reference",
        "proprietaire_reference",
        "body_chars",
        "frontmatter_valid",
        "has_scripts",
        "has_references",
        "sibling_count",
        "composition_fetched",
        "composition_truncated",
        "composition_complete",
        "nb_repos",
        "nb_proprietaires",
        "reutilise",
        "contenu_repare",
        "dans_un_agregateur",
        "fork_inconnu_present",
        "reutilise_hors_agregateurs_50",
        "reutilise_hors_agregateurs_100",
        "reutilise_hors_agregateurs_200",
        "reutilise_non_forks_connus"
    ]

    nb_initial = scalaire("SELECT COUNT(*) FROM skills")

    print("\nPopulation initiale :", nb_initial)


    # 3. CONTROLES DE QUALITE

    print("\n=== CONTROLES DE QUALITE ===")

    # 3.1. Valeurs manquantes

    expressions = ", ".join(
        f"SUM({v} IS NULL) AS {v}"
        for v in variables
    )

    manquants = tableau(
        f"SELECT {expressions} FROM skills"
    ).T

    manquants.columns = ["nb_manquants"]

    print("\nValeurs manquantes :")
    print(manquants)

    # 3.2. Unicite des contenus

    nb_distincts = scalaire("""
        SELECT COUNT(DISTINCT file_sha)
        FROM skills
    """)

    verifier(
        nb_distincts == nb_initial,
        "Unicite des contenus"
    )

    # 3.3. Variables binaires

    variables_binaires = [
        "reutilise",
        "frontmatter_valid",
        "has_scripts",
        "has_references",
        "composition_fetched",
        "composition_truncated",
        "composition_complete",
        "contenu_repare",
        "dans_un_agregateur",
        "fork_inconnu_present",
        "reutilise_hors_agregateurs_50",
        "reutilise_hors_agregateurs_100",
        "reutilise_hors_agregateurs_200",
        "reutilise_non_forks_connus"
    ]

    expressions = ", ".join(
        f"SUM(CASE WHEN {v} IS NOT NULL "
        f"AND {v} NOT IN (0, 1) "
        f"THEN 1 ELSE 0 END) AS {v}"
        for v in variables_binaires
    )

    invalides = tableau(
        f"SELECT {expressions} FROM skills"
    )

    verifier(
        invalides.iloc[0].sum() == 0,
        "Validite des variables binaires"
    )

    # 3.4. Variables quantitatives

    variables_quantitatives = [
        "body_chars",
        "sibling_count",
        "nb_repos",
        "nb_proprietaires"
    ]

    expressions = ", ".join(
        f"SUM(CASE WHEN {v} IS NOT NULL "
        f"AND ({v} < 0 OR {v} != CAST({v} AS INTEGER)) "
        f"THEN 1 ELSE 0 END) AS {v}"
        for v in variables_quantitatives
    )

    invalides = tableau(
        f"SELECT {expressions} FROM skills"
    )

    verifier(
        invalides.iloc[0].sum() == 0,
        "Validite des variables quantitatives"
    )

    # 3.5. Coherence de la variable cible

    erreurs_cible = scalaire("""
        SELECT COUNT(*)
        FROM skills
        WHERE reutilise IS NULL
           OR nb_proprietaires IS NULL
           OR nb_repos IS NULL
           OR nb_proprietaires < 1
           OR nb_proprietaires > nb_repos
           OR reutilise IS NOT (nb_proprietaires >= 2)
    """)

    verifier(
        erreurs_cible == 0,
        "Coherence de la variable cible"
    )

    # 3.6. Coherence de la composition

    erreurs_composition = scalaire("""
        SELECT COUNT(*)
        FROM skills
        WHERE composition_complete IS NOT (
            CASE
                WHEN composition_fetched = 1
                 AND composition_truncated = 0
                THEN 1
                ELSE 0
            END
        )
        OR (
            composition_complete = 1
            AND (
                has_scripts IS NULL
                OR has_references IS NULL
                OR sibling_count IS NULL
            )
        )
    """)

    verifier(
        erreurs_composition == 0,
        "Coherence de la composition"
    )

    # 3.7. Indicateurs de sensibilite

    variables_sensibilite = [
        "reutilise_hors_agregateurs_50",
        "reutilise_hors_agregateurs_100",
        "reutilise_hors_agregateurs_200",
        "reutilise_non_forks_connus"
    ]

    expressions = " OR ".join(
        f"({v} IS NOT NULL AND {v} > reutilise)"
        for v in variables_sensibilite
    )

    erreurs_sensibilite = scalaire(
        f"SELECT COUNT(*) FROM skills WHERE {expressions}"
    )

    verifier(
        erreurs_sensibilite == 0,
        "Coherence des indicateurs de sensibilite"
    )

    # 4. BILAN DES POPULATIONS

    print("\n=== BILAN DES POPULATIONS ===")

    bilan = []

    for nom, condition in populations.items():

        effectif, reutilises, non_reutilises = conn.execute(
            f"""
            SELECT
                COUNT(*),
                SUM(reutilise = 1),
                SUM(reutilise = 0)
            FROM skills
            WHERE {condition}
            """
        ).fetchone()

        reutilises = reutilises or 0
        non_reutilises = non_reutilises or 0

        bilan.append({
            "population": nom,
            "effectif": effectif,
            "reutilises": reutilises,
            "non_reutilises": non_reutilises,
            "taux_reutilisation_pct":
                100 * reutilises / effectif
                if effectif else float("nan"),
            "part_population_initiale_pct":
                100 * effectif / nb_initial
        })

    bilan_df = pd.DataFrame(bilan)

    print(bilan_df.round(2).to_string(index=False))

    # Justification des exclusions

    exclusions = tableau("""
        SELECT
            SUM(composition_fetched = 0)
                AS non_collectees,

            SUM(composition_truncated = 1)
                AS tronquees,

            SUM(
                composition_complete = 1
                AND (
                    has_scripts IS NULL
                    OR has_references IS NULL
                    OR sibling_count IS NULL
                )
            ) AS completes_avec_manquants

        FROM skills
    """)

    print("\n=== JUSTIFICATION DES EXCLUSIONS ===")
    print(exclusions.to_string(index=False))

    # 5. DIAGNOSTIC DU BIAIS DE SELECTION

    print("\n=== DIAGNOSTIC DE SELECTION ===")

    # Calcul des quantiles exacts a partir des frequences.
    # Cette methode evite de charger toutes les observations.

    def quantiles(variable, condition, probabilites):

        distribution = tableau(f"""
            SELECT
                {variable} AS valeur,
                COUNT(*) AS frequence
            FROM skills
            WHERE ({condition})
              AND {variable} IS NOT NULL
            GROUP BY {variable}
            ORDER BY {variable}
        """)

        if distribution.empty:
            return [float("nan")] * len(probabilites)

        cumul = distribution["frequence"].cumsum()
        n = int(cumul.iloc[-1])

        def valeur_rang(rang):
            position = cumul.searchsorted(
                rang + 1,
                side="left"
            )
            return float(
                distribution["valeur"].iloc[position]
            )

        resultats = []

        for q in probabilites:

            position = (n - 1) * q

            bas = math.floor(position)
            haut = math.ceil(position)

            valeur_bas = valeur_rang(bas)
            valeur_haut = valeur_rang(haut)

            resultat = (
                valeur_bas
                + (position - bas)
                * (valeur_haut - valeur_bas)
            )

            resultats.append(resultat)

        return resultats

    # 5.1. Distribution quantitative

    print("\n=== DISTRIBUTION QUANTITATIVE ===")

    for variable in ["body_chars", "sibling_count"]:

        stats = tableau(f"""
            SELECT
                COUNT({variable}) AS effectif,
                AVG({variable}) AS moyenne,
                MIN({variable}) AS minimum,
                MAX({variable}) AS maximum
            FROM skills
        """)

        print("\nVariable :", variable)
        print(stats.round(2).to_string(index=False))

        probabilites = [0.25, 0.50, 0.75, 0.90, 0.95, 0.99]

        valeurs = quantiles(
            variable,
            "1 = 1",
            probabilites
        )

        for q, valeur in zip(probabilites, valeurs):
            print(f"P{int(q * 100)} :", valeur)

    # 5.2. Distribution binaire

    print("\n=== DISTRIBUTION BINAIRE ===")

    for variable in [
        "frontmatter_valid",
        "has_scripts",
        "has_references"
    ]:

        distribution = tableau(f"""
            SELECT {variable}, COUNT(*) AS effectif
            FROM skills
            GROUP BY {variable}
        """)

        print("\nVariable :", variable)
        print(distribution.to_string(index=False))

    # 5.3. Comparaison des compositions

    groupes = {
        "Composition complete": condition_composition,
        "Composition incomplete": condition_incomplete
    }

    diagnostic = []

    for nom, condition in groupes.items():

        stats = tableau(f"""
            SELECT
                COUNT(*) AS effectif,
                AVG(reutilise) * 100
                    AS taux_reutilisation_pct,
                AVG(body_chars)
                    AS taille_moyenne,
                AVG(frontmatter_valid) * 100
                    AS metadonnees_valides_pct,
                AVG(dans_un_agregateur) * 100
                    AS presence_agregateur_pct,
                AVG(nb_proprietaires)
                    AS nb_proprietaires_moyen
            FROM skills
            WHERE {condition}
        """).iloc[0].to_dict()

        q1, mediane, q3 = quantiles(
            "body_chars",
            condition,
            [0.25, 0.50, 0.75]
        )

        mediane_proprietaires = quantiles(
            "nb_proprietaires",
            condition,
            [0.50]
        )[0]

        stats["population"] = nom
        stats["taille_q1"] = q1
        stats["taille_mediane"] = mediane
        stats["taille_q3"] = q3
        stats["nb_proprietaires_median"] = (
            mediane_proprietaires
        )

        diagnostic.append(stats)

    diagnostic_df = pd.DataFrame(diagnostic)

    diagnostic_df = diagnostic_df[[
        "population",
        "effectif",
        "taux_reutilisation_pct",
        "taille_moyenne",
        "taille_mediane",
        "taille_q1",
        "taille_q3",
        "metadonnees_valides_pct",
        "presence_agregateur_pct",
        "nb_proprietaires_moyen",
        "nb_proprietaires_median"
    ]]

    print("\n=== COMPARAISON DES POPULATIONS ===")

    print(
        diagnostic_df
        .set_index("population")
        .T.round(2)
        .to_string()
    )

    # 5.4. Tableau de contingence

    contingence = tableau("""
        SELECT
            composition_complete,
            reutilise,
            COUNT(*) AS effectif
        FROM skills
        GROUP BY composition_complete, reutilise
    """)

    print("\n=== COMPLETUDE ET REUTILISATION ===")
    print(contingence.to_string(index=False))

    taux_completude = tableau("""
        SELECT
            reutilise,
            COUNT(*) AS effectif,
            SUM(composition_complete)
                AS compositions_completes,
            AVG(composition_complete) * 100
                AS taux_completude
        FROM skills
        GROUP BY reutilise
    """)

    print("\n=== TAUX DE COMPLETUDE ===")
    print(taux_completude.round(2).to_string(index=False))

    ecart = (
        diagnostic_df.iloc[0]["taux_reutilisation_pct"]
        - diagnostic_df.iloc[1]["taux_reutilisation_pct"]
    )

    print(
        "\nEcart des taux de reutilisation :",
        round(ecart, 2),
        "points de pourcentage"
    )

    # 6. DIFFERENCES MOYENNES STANDARDISEES (SMD)

    print("\n=== DIFFERENCES STANDARDISEES ===")

    def moyenne_variance(variable, condition):

        n, moyenne = conn.execute(f"""
            SELECT
                COUNT({variable}),
                AVG({variable})
            FROM skills
            WHERE {condition}
        """).fetchone()

        if n < 2:
            return moyenne, float("nan")

        somme_carres = conn.execute(f"""
            SELECT SUM(
                (CAST({variable} AS REAL) - ?)
                * (CAST({variable} AS REAL) - ?)
            )
            FROM skills
            WHERE {condition}
        """, (moyenne, moyenne)).fetchone()[0]

        variance = somme_carres / (n - 1)

        return moyenne, variance

    variables_selection = [
        "reutilise",
        "body_chars",
        "frontmatter_valid",
        "dans_un_agregateur",
        "nb_proprietaires"
    ]

    resultats_smd = []

    for variable in variables_selection:

        m1, v1 = moyenne_variance(
            variable,
            condition_composition
        )

        m2, v2 = moyenne_variance(
            variable,
            condition_incomplete
        )

        ecart_type = math.sqrt((v1 + v2) / 2)

        if ecart_type == 0:
            smd = (
                0.0 if m1 == m2
                else float("nan")
            )
        else:
            smd = (m1 - m2) / ecart_type

        smd_absolue = abs(smd)

        if math.isnan(smd):
            interpretation = "Non calculable"
        elif smd_absolue < 0.10:
            interpretation = "Faible"
        elif smd_absolue < 0.20:
            interpretation = "A examiner"
        else:
            interpretation = "Marque"

        resultats_smd.append({
            "variable": variable,
            "smd": smd,
            "smd_absolue": smd_absolue,
            "interpretation": interpretation
        })

    smd_df = pd.DataFrame(resultats_smd)

    smd_df = smd_df.sort_values(
        "smd_absolue",
        ascending=False
    )

    print(smd_df.round(4).to_string(index=False))

    # 7. CONTROLES FINAUX

    print("\n=== CONTROLES FINAUX ===")

    initial = bilan_df.iloc[0]
    contenu = bilan_df.iloc[1]
    composition = bilan_df.iloc[2]
    incomplete = bilan_df.iloc[3]

    verifier(
        contenu["effectif"] == initial["effectif"],
        "Conservation des contenus"
    )

    verifier(
        composition["effectif"]
        + incomplete["effectif"]
        == initial["effectif"],
        "Conservation des effectifs"
    )

    verifier(
        composition["reutilises"]
        + incomplete["reutilises"]
        == initial["reutilises"],
        "Conservation des contenus reutilises"
    )

    verifier(
        composition["effectif"]
        == scalaire("""
            SELECT COUNT(*)
            FROM skills
            WHERE composition_complete = 1
        """),
        "Coherence des sous-populations"
    )

    verifier(
        contenu["reutilises"] > 0
        and contenu["non_reutilises"] > 0
        and composition["reutilises"] > 0
        and composition["non_reutilises"] > 0,
        "Presence des deux groupes de reutilisation"
    )

    verifier(
        scalaire("""
            SELECT COUNT(*)
            FROM skills
            WHERE frontmatter_valid = 0
        """)
        ==
        scalaire(f"""
            SELECT COUNT(*)
            FROM skills
            WHERE frontmatter_valid = 0
              AND ({condition_contenu})
        """),
        "Conservation des metadonnees invalides"
    )

    # 8. EXPORT DES RESULTATS


    print("\n=== EXPORT DES RESULTATS ===")

    exporter(bilan_df, "bilan_populations.csv")

    exporter(
        diagnostic_df,
        "diagnostic_selection.csv"
    )

    exporter(smd_df, "diagnostic_smd.csv")

    exporter(exclusions, "bilan_exclusions.csv")

    exporter(
        manquants.reset_index().rename(
            columns={"index": "variable"}
        ),
        "valeurs_manquantes.csv"
    )

    exporter(
        contingence,
        "contingence_selection.csv"
    )

    exporter(
        taux_completude,
        "taux_completude.csv"
    )

    print("\nRepertoire :", rq2_results_dir)

    print(
        "\nPreparation RQ2 sur le dataset complet "
        "terminee avec succes."
    )

finally:
    conn.close()
