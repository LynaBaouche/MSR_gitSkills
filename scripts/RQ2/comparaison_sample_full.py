import sys
import sqlite3
import time

from pathlib import Path

import pandas as pd

sys.path.append(
    str(Path(__file__).resolve().parents[1])
)

from project_config import (
    SAMPLE_CLEAN_DB_PATH,
    FULL_CLEAN_DB_PATH,
    RESULTS_DIR
)

RQ2_DIR = RESULTS_DIR / "RQ2"

RQ2_DIR.mkdir(
    parents=True,
    exist_ok=True
)

debut = time.perf_counter()


# ============================================================
# 1. VERIFICATION DES BASES
# ============================================================

print("=== VERIFICATION DES BASES ===")

for chemin in [
    SAMPLE_CLEAN_DB_PATH,
    FULL_CLEAN_DB_PATH
]:

    assert chemin.is_file(), (
        f"Base introuvable : {chemin}"
    )

    print(chemin.name, ": OK")


# ============================================================
# 2. CONNEXION AUX DEUX BASES EN LECTURE SEULE
# ============================================================

conn = sqlite3.connect(
    SAMPLE_CLEAN_DB_PATH.as_uri() + "?mode=ro",
    uri=True
)

conn.execute(
    "ATTACH DATABASE ? AS full_db",
    (
        FULL_CLEAN_DB_PATH.as_uri() + "?mode=ro",
    )
)

conn.execute("PRAGMA query_only = ON")
conn.execute("PRAGMA cache_size = -32768")
conn.execute("PRAGMA full_db.cache_size = -32768")
conn.execute("PRAGMA temp_store = FILE")

print("\nConnexion aux deux bases : OK")


# ============================================================
# 3. FONCTIONS UTILITAIRES
# ============================================================

def afficher_requete(titre, requete):

    print("\n===", titre, "===")

    df = pd.read_sql_query(
        requete,
        conn
    )

    print(
        df.to_string(index=False)
    )

    return df


def exporter(df, nom):

    chemin = RQ2_DIR / nom

    df.to_csv(
        chemin,
        sep=";",
        encoding="utf-8-sig",
        index=False
    )

    print("Export :", nom)


# ============================================================
# 4. COMPARAISON DES POPULATIONS
# ============================================================

populations = afficher_requete(
    "COMPARAISON DES POPULATIONS",
    """
    SELECT
        'Echantillon' AS dataset,
        COUNT(*) AS nb_contenus,
        COUNT(DISTINCT file_sha) AS nb_hash_distincts,
        SUM(nb_occurrences) AS nb_occurrences,
        SUM(reutilise = 1) AS nb_reutilises,
        ROUND(
            100.0 * AVG(reutilise),
            4
        ) AS taux_reutilisation_pct,
        SUM(composition_complete = 1)
            AS nb_compositions_completes
    FROM main.skills

    UNION ALL

    SELECT
        'Dataset complet',
        COUNT(*),
        COUNT(DISTINCT file_sha),
        SUM(nb_occurrences),
        SUM(reutilise = 1),
        ROUND(
            100.0 * AVG(reutilise),
            4
        ),
        SUM(composition_complete = 1)
    FROM full_db.skills
    """
)

assert (
    populations["nb_contenus"]
    == populations["nb_hash_distincts"]
).all()


# ============================================================
# 5. VERIFICATION DES CONTENUS COMMUNS
# ============================================================

chevauchement = afficher_requete(
    "CHEVAUCHEMENT DES CONTENUS",
    """
    SELECT
        COUNT(*) AS nb_contenus_sample,

        COUNT(f.file_sha)
            AS nb_contenus_communs,

        SUM(f.file_sha IS NULL)
            AS nb_absents_du_full,

        ROUND(
            100.0 * COUNT(f.file_sha)
            / COUNT(*),
            4
        ) AS taux_recouvrement_pct

    FROM main.skills s

    LEFT JOIN full_db.skills f
        ON s.file_sha = f.file_sha
    """
)

nb_communs = int(
    chevauchement.loc[
        0,
        "nb_contenus_communs"
    ]
)

assert nb_communs > 0

assert (
    nb_communs
    + chevauchement.loc[
        0,
        "nb_absents_du_full"
    ]
    == chevauchement.loc[
        0,
        "nb_contenus_sample"
    ]
)


# ============================================================
# 6. COMPARAISON DES VARIABLES
# ============================================================

variables = [
    "nb_occurrences",
    "nb_repos",
    "nb_proprietaires",
    "reutilise_inter_repo",
    "reutilise",
    "body_chars",
    "frontmatter_valid",
    "has_scripts",
    "has_references",
    "sibling_count",
    "composition_fetched",
    "composition_truncated",
    "composition_complete",
    "contenu_repare",
    "depot_reference",
    "chemin_reference",
    "proprietaire_reference",
    "dans_un_agregateur",
    "fork_inconnu_present"
]

expressions = []

for variable in variables:

    expressions.append(
        f"""
        SUM(
            s.{variable} IS f.{variable}
        ) AS identiques_{variable}
        """
    )

    expressions.append(
        f"""
        SUM(
            s.{variable} IS NOT f.{variable}
        ) AS differents_{variable}
        """
    )

requete = f"""
    SELECT
        {", ".join(expressions)}

    FROM main.skills s

    INNER JOIN full_db.skills f
        ON s.file_sha = f.file_sha
"""

comparaison_brute = pd.read_sql_query(
    requete,
    conn
).iloc[0]

lignes = []

for variable in variables:

    identiques = int(
        comparaison_brute[
            f"identiques_{variable}"
        ]
    )

    differents = int(
        comparaison_brute[
            f"differents_{variable}"
        ]
    )

    assert (
        identiques + differents
        == nb_communs
    )

    lignes.append({
        "variable": variable,
        "nb_contenus_communs": nb_communs,
        "nb_identiques": identiques,
        "nb_differents": differents,
        "concordance_pct":
            100 * identiques / nb_communs
    })

concordance = pd.DataFrame(lignes)

print("\n=== CONCORDANCE DES VARIABLES ===")

print(
    concordance.round(4).to_string(
        index=False
    )
)


# ============================================================
# 7. CONCORDANCE DE LA VARIABLE CIBLE
# ============================================================

contingence = afficher_requete(
    "CONCORDANCE DE LA REUTILISATION",
    """
    SELECT
        s.reutilise AS reutilise_sample,
        f.reutilise AS reutilise_full,
        COUNT(*) AS effectif

    FROM main.skills s

    INNER JOIN full_db.skills f
        ON s.file_sha = f.file_sha

    GROUP BY
        s.reutilise,
        f.reutilise

    ORDER BY
        s.reutilise,
        f.reutilise
    """
)

assert (
    contingence["effectif"].sum()
    == nb_communs
)


# ============================================================
# 8. TAUX SUR LES MEMES CONTENUS
# ============================================================

taux_communs = afficher_requete(
    "REUTILISATION SUR LES CONTENUS COMMUNS",
    """
    SELECT
        COUNT(*) AS nb_contenus_communs,

        SUM(s.reutilise = 1)
            AS reutilises_sample,

        SUM(f.reutilise = 1)
            AS reutilises_full,

        ROUND(
            100.0 * AVG(s.reutilise),
            4
        ) AS taux_sample_pct,

        ROUND(
            100.0 * AVG(f.reutilise),
            4
        ) AS taux_full_pct

    FROM main.skills s

    INNER JOIN full_db.skills f
        ON s.file_sha = f.file_sha
    """
)


# ============================================================
# 9. DIRECTION DES DIFFERENCES
# ============================================================

direction = afficher_requete(
    "DIRECTION DES DIFFERENCES",
    """
    SELECT

        SUM(f.nb_occurrences > s.nb_occurrences)
            AS occurrences_full_superieures,

        SUM(f.nb_occurrences < s.nb_occurrences)
            AS occurrences_full_inferieures,

        SUM(f.nb_occurrences = s.nb_occurrences)
            AS occurrences_identiques,

        SUM(f.nb_repos > s.nb_repos)
            AS repos_full_superieurs,

        SUM(f.nb_repos < s.nb_repos)
            AS repos_full_inferieurs,

        SUM(f.nb_repos = s.nb_repos)
            AS repos_identiques,

        SUM(f.nb_proprietaires > s.nb_proprietaires)
            AS proprietaires_full_superieurs,

        SUM(f.nb_proprietaires < s.nb_proprietaires)
            AS proprietaires_full_inferieurs,

        SUM(f.nb_proprietaires = s.nb_proprietaires)
            AS proprietaires_identiques

    FROM main.skills s

    INNER JOIN full_db.skills f
        ON s.file_sha = f.file_sha
    """
)


# ============================================================
# 10. COMPARAISON DES REPRESENTANTS
# ============================================================

representants = afficher_requete(
    "CONCORDANCE DES REPRESENTANTS",
    """
    SELECT
        CASE
            WHEN
                s.depot_reference IS f.depot_reference
                AND
                s.chemin_reference IS f.chemin_reference
            THEN 'Meme representant'
            ELSE 'Representant different'
        END AS situation,

        COUNT(*) AS effectif,

        SUM(
            s.body_chars IS NOT f.body_chars
        ) AS taille_differente,

        SUM(
            s.frontmatter_valid
            IS NOT f.frontmatter_valid
        ) AS yaml_different,

        SUM(
            s.has_scripts IS NOT f.has_scripts
        ) AS scripts_differents,

        SUM(
            s.has_references IS NOT f.has_references
        ) AS references_differentes,

        SUM(
            s.sibling_count IS NOT f.sibling_count
        ) AS annexes_differentes,

        SUM(
            s.composition_complete
            IS NOT f.composition_complete
        ) AS completude_differente

    FROM main.skills s

    INNER JOIN full_db.skills f
        ON s.file_sha = f.file_sha

    GROUP BY situation
    """
)


# ============================================================
# 11. DETAILS DES CONTENUS NON CONCORDANTS
# ============================================================

differences = afficher_requete(
    "EXEMPLES DE DIFFERENCES DE REUTILISATION",
    """
    SELECT
        s.file_sha,

        s.nb_occurrences AS occurrences_sample,
        f.nb_occurrences AS occurrences_full,

        s.nb_repos AS repos_sample,
        f.nb_repos AS repos_full,

        s.nb_proprietaires AS proprietaires_sample,
        f.nb_proprietaires AS proprietaires_full,

        s.reutilise AS reutilise_sample,
        f.reutilise AS reutilise_full,

        s.depot_reference AS depot_sample,
        f.depot_reference AS depot_full

    FROM main.skills s

    INNER JOIN full_db.skills f
        ON s.file_sha = f.file_sha

    WHERE s.reutilise IS NOT f.reutilise

    ORDER BY s.file_sha

    LIMIT 20
    """
)


# ============================================================
# 12. EXPORT DES RESULTATS
# ============================================================

print("\n=== EXPORT DES RESULTATS ===")

fichiers = {
    "comparaison_populations.csv":
        populations,

    "comparaison_chevauchement.csv":
        chevauchement,

    "comparaison_concordance_variables.csv":
        concordance,

    "comparaison_contingence_reutilisation.csv":
        contingence,

    "comparaison_taux_contenus_communs.csv":
        taux_communs,

    "comparaison_direction_differences.csv":
        direction,

    "comparaison_representants.csv":
        representants,

    "comparaison_exemples_differences.csv":
        differences
}

for nom, df in fichiers.items():

    exporter(df, nom)
# ============================================================
# 13. VERIFICATIONS COMPLEMENTAIRES
# ============================================================

agregateurs = afficher_requete(
    "TRANSITION DU STATUT AGREGATEUR",
    """
    SELECT
        s.dans_un_agregateur AS agregateur_sample,
        f.dans_un_agregateur AS agregateur_full,
        COUNT(*) AS effectif

    FROM main.skills s

    INNER JOIN full_db.skills f
        ON s.file_sha = f.file_sha

    GROUP BY
        s.dans_un_agregateur,
        f.dans_un_agregateur

    ORDER BY
        s.dans_un_agregateur,
        f.dans_un_agregateur
    """
)

assert agregateurs["effectif"].sum() == nb_communs

exporter(
    agregateurs,
    "comparaison_transition_agregateurs.csv"
)


hors_sample = afficher_requete(
    "COMPARAISON SAMPLE ET HORS SAMPLE",
    """
    SELECT
        CASE
            WHEN s.file_sha IS NOT NULL
            THEN 'Dans echantillon'
            ELSE 'Hors echantillon'
        END AS population,

        COUNT(*) AS nb_contenus,

        SUM(f.reutilise = 1)
            AS nb_reutilises,

        SUM(f.reutilise = 0)
            AS nb_non_reutilises,

        ROUND(
            100.0 * AVG(f.reutilise),
            4
        ) AS taux_reutilisation_pct,

        SUM(f.dans_un_agregateur = 1)
            AS nb_dans_agregateur,

        ROUND(
            100.0 * AVG(f.dans_un_agregateur),
            4
        ) AS taux_dans_agregateur_pct

    FROM full_db.skills f

    LEFT JOIN main.skills s
        ON f.file_sha = s.file_sha

    GROUP BY population
    """
)

assert (
    hors_sample["nb_contenus"].sum()
    == populations.loc[
        populations["dataset"] == "Dataset complet",
        "nb_contenus"
    ].iloc[0]
)

exporter(
    hors_sample,
    "comparaison_sample_hors_sample.csv"
)
conn.close()

print(
    "\nTemps total :",
    round(
        (time.perf_counter() - debut) / 60,
        2
    ),
    "minutes"
)

print("\nComparaison des bases terminee.")