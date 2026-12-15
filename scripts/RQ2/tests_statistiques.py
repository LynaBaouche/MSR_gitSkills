
import sys
import sqlite3
import math
from pathlib import Path

import pandas as pd
import numpy as np

from scipy.stats import (
    norm,
    chi2_contingency,
    fisher_exact
)

from statsmodels.stats.multitest import multipletests

sys.path.append(str(Path(__file__).resolve().parents[1]))

from project_config import FULL_CLEAN_DB_PATH, RESULTS_DIR


# ============================================================
# 1. CONFIGURATION
# ============================================================

print("=== TESTS STATISTIQUES RQ2 - DATASET COMPLET ===")

RQ2_DIR = RESULTS_DIR / "RQ2"
RQ2_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05

if not FULL_CLEAN_DB_PATH.exists():
    raise FileNotFoundError("La base complete est absente.")

db_uri = FULL_CLEAN_DB_PATH.as_uri() + "?mode=ro"

conn = sqlite3.connect(db_uri, uri=True)

conn.execute("PRAGMA cache_size = -32768")
conn.execute("PRAGMA temp_store = FILE")


# ============================================================
# 2. POPULATIONS D'ANALYSE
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

variables_quantitatives = [
    ("body_chars", "Contenu"),
    ("sibling_count", "Composition")
]

variables_binaires = [
    ("frontmatter_valid", "Contenu"),
    ("has_scripts", "Composition"),
    ("has_references", "Composition")
]


# ============================================================
# 3. FONCTIONS UTILITAIRES
# ============================================================

def tableau(query):
    return pd.read_sql_query(query, conn)


def verifier(condition, message):

    if not condition:
        raise ValueError(message)

    print(message, ": OK")


def exporter(df, nom_fichier):

    chemin = RQ2_DIR / nom_fichier

    df.to_csv(
        chemin,
        sep=";",
        encoding="utf-8-sig",
        index=False
    )

    verification = pd.read_csv(
        chemin,
        sep=";",
        encoding="utf-8-sig"
    )

    verifier(
        verification.shape == df.shape
        and verification.columns.tolist()
        == df.columns.tolist(),
        "Export " + nom_fichier
    )


def interpreter_delta(delta):

    valeur = abs(delta)

    if valeur < 0.147:
        return "Negligeable"
    elif valeur < 0.33:
        return "Faible"
    elif valeur < 0.474:
        return "Moyenne"
    else:
        return "Forte"


def interpreter_cramer(v):

    if v < 0.1:
        return "Negligeable"
    elif v < 0.3:
        return "Faible"
    elif v < 0.5:
        return "Moyenne"
    else:
        return "Forte"


def quantile_pondere(valeurs, frequences, q):

    n = int(frequences.sum())

    if n == 0:
        return np.nan

    cumul = np.cumsum(frequences)

    position = (n - 1) * q

    bas = math.floor(position)
    haut = math.ceil(position)

    indice_bas = np.searchsorted(
        cumul, bas + 1, side="left"
    )

    indice_haut = np.searchsorted(
        cumul, haut + 1, side="left"
    )

    return (
        valeurs[indice_bas]
        + (position - bas)
        * (
            valeurs[indice_haut]
            - valeurs[indice_bas]
        )
    )


# ============================================================
# 4. VERIFICATION DES POPULATIONS
# ============================================================

print("\n=== VERIFICATION DES POPULATIONS ===")

bilan = {}

bilan_preparation = pd.read_csv(
    RQ2_DIR / "bilan_populations.csv",
    sep=";",
    encoding="utf-8-sig"
).set_index("population")

for nom, condition in populations.items():

    n, distincts, n0, n1 = conn.execute(f"""
        SELECT
            COUNT(*),
            COUNT(DISTINCT file_sha),
            SUM(reutilise = 0),
            SUM(reutilise = 1)

        FROM skills

        WHERE {condition}
    """).fetchone()

    verifier(
        n == distincts,
        "Unicite des contenus - " + nom
    )

    verifier(
        n0 + n1 == n and n0 > 0 and n1 > 0,
        "Coherence des groupes - " + nom
    )

    ligne = bilan_preparation.loc[
        "Population " + nom.lower()
    ]

    verifier(
        n == ligne["effectif"]
        and n0 == ligne["non_reutilises"]
        and n1 == ligne["reutilises"],
        "Concordance avec preparation.py - " + nom
    )

    bilan[nom] = {
        "effectif": n,
        0: n0,
        1: n1
    }

    print("\nPopulation :", nom)
    print("Effectif :", n)
    print("Non reutilises :", n0)
    print("Reutilises :", n1)


# ============================================================
# 5. DIAGNOSTIC DE CONCENTRATION
# ============================================================

print("\n=== DIAGNOSTIC DE L'INDEPENDANCE ===")

resultats_concentration = []

for nom, condition in populations.items():

    for variable in [
        "depot_reference",
        "proprietaire_reference"
    ]:

        nb_manquants = conn.execute(f"""
            SELECT COUNT(*)

            FROM skills

            WHERE ({condition})
              AND {variable} IS NULL
        """).fetchone()[0]

        verifier(
            nb_manquants == 0,
            "Absence de groupes manquants - " + variable
        )

        # Distribution des tailles des groupes
        distribution = tableau(f"""
            SELECT
                taille,
                COUNT(*) AS frequence

            FROM (
                SELECT COUNT(*) AS taille

                FROM skills

                WHERE {condition}

                GROUP BY {variable}
            )

            GROUP BY taille
            ORDER BY taille
        """)

        tailles = distribution["taille"].to_numpy(
            dtype=np.int64
        )

        frequences = distribution["frequence"].to_numpy(
            dtype=np.int64
        )

        nb_groupes = int(frequences.sum())

        nb_skills = int(
            np.sum(tailles * frequences)
        )

        verifier(
            nb_skills == bilan[nom]["effectif"],
            "Conservation des effectifs"
        )

        nb_groupes_uniques = int(
            frequences[tailles == 1].sum()
        )

        nb_groupes_multiples = int(
            frequences[tailles > 1].sum()
        )

        skills_groupes_multiples = int(
            np.sum(
                tailles[tailles > 1]
                * frequences[tailles > 1]
            )
        )

        # Identification des dix plus grands groupes

        top10 = tableau(f"""
            SELECT
                {variable} AS groupe,
                COUNT(*) AS taille

            FROM skills

            WHERE {condition}

            GROUP BY {variable}

            ORDER BY taille DESC, groupe

            LIMIT 10
        """)

        resultats_concentration.append({
            "population": nom,
            "unite_regroupement": variable,
            "nb_skills": nb_skills,
            "nb_groupes": nb_groupes,
            "nb_groupes_uniques": nb_groupes_uniques,
            "nb_groupes_multiples": nb_groupes_multiples,
            "taille_moyenne": nb_skills / nb_groupes,
            "taille_mediane": quantile_pondere(
                tailles, frequences, 0.50
            ),
            "P95": quantile_pondere(
                tailles, frequences, 0.95
            ),
            "P99": quantile_pondere(
                tailles, frequences, 0.99
            ),
            "taille_max": int(tailles.max()),
            "skills_groupes_multiples_pct":
                100 * skills_groupes_multiples / nb_skills,
            "part_top_10_pct":
                100 * top10["taille"].sum() / nb_skills
        })

        print("\nPopulation :", nom)
        print("Regroupement :", variable)
        print("Nombre de groupes :", nb_groupes)

        print("\nLes 10 groupes les plus importants :")
        print(top10.to_string(index=False))


diagnostic_concentration = pd.DataFrame(
    resultats_concentration
)

print("\n=== SYNTHESE DE LA CONCENTRATION ===")

print(
    diagnostic_concentration
    .round(2)
    .to_string(index=False)
)

exporter(
    diagnostic_concentration,
    "diagnostic_concentration.csv"
)


# ============================================================
# 6. MANN-WHITNEY A PARTIR DES FREQUENCES
# ============================================================

def mann_whitney_frequences(f0, f1):

    f0 = np.asarray(f0, dtype=np.float64)
    f1 = np.asarray(f1, dtype=np.float64)

    n0 = float(f0.sum())
    n1 = float(f1.sum())

    if n0 == 0 or n1 == 0:
        raise ValueError("Un groupe est vide.")

    # Nombre de valeurs du groupe 0
    # strictement inferieures a chaque valeur

    inferieurs_0 = np.cumsum(f0) - f0

    # Statistique U du groupe reutilise

    u1 = np.sum(
        f1 * (inferieurs_0 + 0.5 * f0)
    )

    u0 = n0 * n1 - u1

    # Delta de Cliff

    delta = 2 * u1 / (n0 * n1) - 1

    # Correction de la variance pour les ex aequo

    n = n0 + n1

    t = f0 + f1

    correction_ex_aequo = np.sum(
        t ** 3 - t
    )

    variance_u = (
        n0 * n1 / 12
    ) * (
        n + 1
        - correction_ex_aequo / (n * (n - 1))
    )

    # Approximation normale bilaterale
    # avec correction de continuite

    if variance_u <= 0:

        p_value = 1.0
        log10_p = 0.0

    else:

        z = (
            max(u0, u1)
            - n0 * n1 / 2
            - 0.5
        ) / np.sqrt(variance_u)

        z = max(0.0, z)

        p_value = min(
            1.0,
            2 * norm.sf(z)
        )

        # Evite de perdre l'information
        # lorsque la p-value est trop petite

        log10_p = (
            np.log(2) + norm.logsf(z)
        ) / np.log(10)

    return u1, p_value, delta, log10_p


# ============================================================
# 7. TEST DE VALIDATION SUR UN PETIT EXEMPLE
# ============================================================

from scipy.stats import mannwhitneyu

x0 = np.array([1, 1, 2, 4, 5])
x1 = np.array([2, 3, 3, 5, 6])

valeurs_test = np.union1d(x0, x1)

f0_test = np.array([
    np.sum(x0 == valeur)
    for valeur in valeurs_test
])

f1_test = np.array([
    np.sum(x1 == valeur)
    for valeur in valeurs_test
])

u_test, p_test, _, _ = mann_whitney_frequences(
    f0_test,
    f1_test
)

reference = mannwhitneyu(
    x1,
    x0,
    alternative="two-sided",
    method="asymptotic"
)

verifier(
    np.isclose(u_test, reference.statistic)
    and np.isclose(p_test, reference.pvalue),
    "Validation de Mann-Whitney avec SciPy"
)


# ============================================================
# 8. TESTS DES VARIABLES QUANTITATIVES
# ============================================================

print("\n=== TESTS DE MANN-WHITNEY U ===")

descriptif_quantitatif = pd.read_csv(
    RQ2_DIR / "descriptif_quantitatif.csv",
    sep=";",
    encoding="utf-8-sig"
)

resultats_quantitatifs = []

for variable, population in variables_quantitatives:

    condition = populations[population]

    print("\nVariable :", variable, flush=True)

    distribution = tableau(f"""
        SELECT
            {variable} AS valeur,
            SUM(reutilise = 0) AS f0,
            SUM(reutilise = 1) AS f1

        FROM skills

        WHERE ({condition})

        GROUP BY {variable}
        ORDER BY {variable}
    """)

    valeurs = distribution["valeur"].to_numpy(
        dtype=np.float64
    )

    f0 = distribution["f0"].to_numpy(
        dtype=np.int64
    )

    f1 = distribution["f1"].to_numpy(
        dtype=np.int64
    )

    n0 = int(f0.sum())
    n1 = int(f1.sum())

    verifier(
        n0 == bilan[population][0]
        and n1 == bilan[population][1],
        "Conservation des effectifs"
    )

    u, p_value, delta, log10_p = (
        mann_whitney_frequences(f0, f1)
    )

    verifier(
        0 <= u <= n0 * n1
        and -1 <= delta <= 1
        and 0 <= p_value <= 1,
        "Validite des statistiques"
    )

    mediane_0 = quantile_pondere(
        valeurs, f0, 0.50
    )

    mediane_1 = quantile_pondere(
        valeurs, f1, 0.50
    )

    for groupe, mediane in [
        ("Non reutilises", mediane_0),
        ("Reutilises", mediane_1)
    ]:

        ligne = descriptif_quantitatif.loc[
            (descriptif_quantitatif["variable"] == variable)
            & (descriptif_quantitatif["groupe"] == groupe)
        ].iloc[0]

        verifier(
            np.isclose(mediane, ligne["mediane"]),
            "Concordance de la mediane - " + groupe
        )

    resultats_quantitatifs.append({
        "variable": variable,
        "test": "Mann-Whitney U",
        "n_reutilises": n1,
        "n_non_reutilises": n0,
        "mediane_reutilises": mediane_1,
        "mediane_non_reutilises": mediane_0,
        "statistique_U": u,
        "p_value_brute": p_value,
        "log10_p_value_brute": log10_p,
        "delta_cliff": delta,
        "taille_effet": interpreter_delta(delta)
    })


tests_quantitatifs = pd.DataFrame(
    resultats_quantitatifs
)

print(
    tests_quantitatifs.to_string(
        index=False,
        formatters={
            "p_value_brute": lambda x: f"{x:.6e}",
            "delta_cliff": lambda x: f"{x:.5f}"
        }
    )
)


# ============================================================
# 9. TESTS DES VARIABLES BINAIRES
# ============================================================

print("\n=== TESTS DES VARIABLES BINAIRES ===")

resultats_binaires = []

taux_descriptifs = pd.read_csv(
    RQ2_DIR / "taux_reutilisation_caracteristiques.csv",
    sep=";",
    encoding="utf-8-sig"
)

for variable, population in variables_binaires:

    condition = populations[population]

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
        donnees["modalite"].isin([0, 1]).all()
        and donnees["reutilise"].isin([0, 1]).all(),
        "Validite des modalites - " + variable
    )

    table = donnees.pivot(
        index="modalite",
        columns="reutilise",
        values="effectif"
    ).reindex(
        index=[0, 1],
        columns=[0, 1]
    ).fillna(0).astype("int64")

    verifier(
        table[0].sum() == bilan[population][0]
        and table[1].sum() == bilan[population][1],
        "Conservation des effectifs"
    )

    print("\nVariable :", variable)
    print(table)

    verifier(
        (table.sum(axis=0) > 0).all()
        and (table.sum(axis=1) > 0).all(),
        "Validite de la table de contingence"
    )

    chi2, p_chi2, ddl, attendus = chi2_contingency(
        table,
        correction=False
    )

    if attendus.min() < 5:

        _, p_value = fisher_exact(
            table,
            alternative="two-sided"
        )

        test = "Fisher exact"

        log10_p = (
            np.log10(p_value)
            if p_value > 0
            else -np.inf
        )

    else:

        p_value = p_chi2
        test = "Khi-deux"

        # Pour une table 2x2 :
        # P(Chi2 >= x) = 2 * P(Z >= sqrt(x))

        log10_p = (
            np.log(2)
            + norm.logsf(np.sqrt(chi2))
        ) / np.log(10)

    n = int(table.to_numpy().sum())

    v_cramer = np.sqrt(chi2 / n)

    # Calcul direct de l'odds ratio

    a = int(table.loc[0, 0])
    b = int(table.loc[0, 1])
    c = int(table.loc[1, 0])
    d = int(table.loc[1, 1])

    if b * c == 0:

        odds_ratio = (
            np.inf if a * d > 0 else np.nan
        )

    else:

        odds_ratio = (a * d) / (b * c)

    taux_0 = b / (a + b)
    taux_1 = d / (c + d)

    for modalite, taux in [
        (0, taux_0),
        (1, taux_1)
    ]:

        ligne = taux_descriptifs.loc[
            (taux_descriptifs["variable"] == variable)
            & (taux_descriptifs["modalite"] == modalite)
        ].iloc[0]

        verifier(
            np.isclose(
                taux * 100,
                ligne["taux_reutilisation_pct"]
            ),
            "Concordance du taux - "
            + variable
            + " - "
            + str(modalite)
        )

    resultats_binaires.append({
        "variable": variable,
        "test": test,
        "effectif": n,
        "chi2": chi2,
        "degres_liberte": ddl,
        "effectif_theorique_min": attendus.min(),
        "p_value_brute": p_value,
        "log10_p_value_brute": log10_p,
        "v_cramer": v_cramer,
        "taille_effet": interpreter_cramer(v_cramer),
        "odds_ratio": odds_ratio,
        "taux_modalite_0_pct": taux_0 * 100,
        "taux_modalite_1_pct": taux_1 * 100,
        "difference_points": (taux_1 - taux_0) * 100
    })


tests_binaires = pd.DataFrame(
    resultats_binaires
)

print("\n=== SYNTHESE DES TESTS BINAIRES ===")

print(
    tests_binaires.to_string(
        index=False,
        formatters={
            "p_value_brute": lambda x: f"{x:.6e}",
            "v_cramer": lambda x: f"{x:.5f}",
            "odds_ratio": lambda x: f"{x:.5f}"
        }
    )
)


# ============================================================
# 10. CORRECTION DE HOLM
# ============================================================

print("\n=== CORRECTION DE HOLM ===")

colonnes = [
    "variable",
    "test",
    "p_value_brute",
    "log10_p_value_brute"
]

tests_globaux = pd.concat([
    tests_quantitatifs[colonnes],
    tests_binaires[colonnes]
], ignore_index=True)

verifier(
    len(tests_globaux) == 5
    and tests_globaux["variable"].is_unique,
    "Nombre de tests"
)

verifier(
    tests_globaux["p_value_brute"]
    .between(0, 1).all(),
    "Validite des p-values"
)

rejets, p_corrigees, _, _ = multipletests(
    tests_globaux["p_value_brute"],
    alpha=ALPHA,
    method="holm"
)

tests_globaux["p_value_holm"] = p_corrigees

# Correction de Holm sur l'echelle logarithmique
# pour les p-values extremement petites

logs = tests_globaux[
    "log10_p_value_brute"
].to_numpy()

ordre = np.argsort(logs)

m = len(logs)

logs_tries = logs[ordre]

logs_corriges_tries = np.minimum(
    0,
    np.maximum.accumulate(
        logs_tries
        + np.log10(np.arange(m, 0, -1))
    )
)

logs_corriges = np.empty(m)

logs_corriges[ordre] = logs_corriges_tries

tests_globaux["log10_p_value_holm"] = logs_corriges

tests_globaux["significatif_holm"] = rejets

tests_globaux["decision_classique"] = np.where(
    rejets,
    "Rejet de H0",
    "H0 non rejetee"
)

verifier(
    (
        tests_globaux["p_value_holm"]
        >= tests_globaux["p_value_brute"]
    ).all(),
    "Coherence de la correction de Holm"
)

verifier(
    np.array_equal(
        rejets,
        logs_corriges <= np.log10(ALPHA)
    ),
    "Concordance des decisions logarithmiques"
)

print(
    tests_globaux.to_string(
        index=False,
        formatters={
            "p_value_brute": lambda x: f"{x:.6e}",
            "p_value_holm": lambda x: f"{x:.6e}"
        }
    )
)

print(
    "\nNombre de tests significatifs apres Holm :",
    int(tests_globaux["significatif_holm"].sum()),
    "/",
    len(tests_globaux)
)


# ============================================================
# 11. EXPORT DES RESULTATS CLASSIQUES
# ============================================================

print("\n=== EXPORT DES RESULTATS CLASSIQUES ===")

colonnes_holm = [
    "variable",
    "p_value_holm",
    "log10_p_value_holm",
    "significatif_holm",
    "decision_classique"
]

tests_quantitatifs_finaux = tests_quantitatifs.merge(
    tests_globaux[colonnes_holm],
    on="variable",
    validate="one_to_one"
)

tests_binaires_finaux = tests_binaires.merge(
    tests_globaux[colonnes_holm],
    on="variable",
    validate="one_to_one"
)

verifier(
    len(tests_quantitatifs_finaux) == 2,
    "Nombre de resultats quantitatifs"
)

verifier(
    len(tests_binaires_finaux) == 3,
    "Nombre de resultats binaires"
)

exports = {
    "tests_quantitatifs.csv":
        tests_quantitatifs_finaux,

    "tests_binaires.csv":
        tests_binaires_finaux,

    "correction_holm.csv":
        tests_globaux
}

for nom_fichier, df in exports.items():

    exporter(df, nom_fichier)

conn.close()

print("\nTests statistiques classiques termines.")

print(
    "ATTENTION : le bootstrap par proprietaire "
    "reste a executer."
)

print(
    "Les anciens fichiers bootstrap de l'echantillon "
    "ne doivent pas etre utilises."
)



# ============================================================
# 12. BOOTSTRAP PAR PROPRIETAIRE
# ============================================================

import time
import gc

print("\n=== BOOTSTRAP PAR PROPRIETAIRE ===")

N_BOOTSTRAP = 5000
SEED = 42
CHUNK_SIZE = 100000

debut_total = time.perf_counter()

conn = sqlite3.connect(db_uri, uri=True)

conn.execute("PRAGMA cache_size = -32768")
conn.execute("PRAGMA temp_store = FILE")


# ============================================================
# 12.1. CHARGEMENT OPTIMISE DES DONNEES
# ============================================================

def charger_variable(variable, population):

    condition = populations[population]

    proprietaires = tableau(f"""
        SELECT DISTINCT proprietaire_reference
        FROM skills
        WHERE ({condition})
        ORDER BY proprietaire_reference
    """)

    mapping = {
        nom: indice
        for indice, nom in enumerate(
            proprietaires["proprietaire_reference"]
        )
    }

    nb_proprietaires = len(mapping)

    n = bilan[population]["effectif"]

    x = np.empty(n, dtype=np.int32)
    y = np.empty(n, dtype=np.int8)
    clusters = np.empty(n, dtype=np.int32)

    position = 0

    for bloc in pd.read_sql_query(f"""
        SELECT
            {variable} AS valeur,
            reutilise,
            proprietaire_reference

        FROM skills

        WHERE ({condition})
    """, conn, chunksize=CHUNK_SIZE):

        fin = position + len(bloc)

        verifier_bloc = (
            bloc["valeur"].notna().all()
            and bloc["reutilise"].isin([0, 1]).all()
            and bloc["proprietaire_reference"].notna().all()
        )

        if not verifier_bloc:
            raise ValueError(
                "Valeurs invalides dans " + variable
            )

        x[position:fin] = bloc["valeur"].to_numpy(
            dtype=np.int32
        )

        y[position:fin] = bloc["reutilise"].to_numpy(
            dtype=np.int8
        )

        codes_proprietaires = bloc[
            "proprietaire_reference"
        ].map(mapping)

        if codes_proprietaires.isna().any():
            raise ValueError(
                "Proprietaire non reconnu."
            )

        clusters[position:fin] = (
            codes_proprietaires.to_numpy(
                dtype=np.int32
            )
        )

        position = fin

    verifier(
        position == n,
        "Conservation des observations"
    )

    verifier(
        np.unique(clusters).size == nb_proprietaires,
        "Conservation des proprietaires"
    )

    verifier(
        np.sum(y == 0) == bilan[population][0]
        and np.sum(y == 1) == bilan[population][1],
        "Conservation des groupes"
    )

    return x, y, clusters, nb_proprietaires


# ============================================================
# 12.2. FONCTIONS COMMUNES
# ============================================================

def tirer_poids(rng, nb_proprietaires):

    tirages = rng.integers(
        0,
        nb_proprietaires,
        size=nb_proprietaires
    )

    return np.bincount(
        tirages,
        minlength=nb_proprietaires
    )


def intervalle_confiance(resultats):

    resultats = np.asarray(
        resultats,
        dtype=np.float64
    )

    valides = resultats[np.isfinite(resultats)]

    nb_valides = len(valides)

    if nb_valides < 0.99 * N_BOOTSTRAP:

        raise ValueError(
            "Nombre insuffisant de replications valides."
        )

    borne_inf, borne_sup = np.quantile(
        valides,
        [0.025, 0.975]
    )

    return borne_inf, borne_sup, nb_valides


def exclut_valeur_neutre(inf, sup, neutre):

    return bool(
        inf > neutre or sup < neutre
    )


# ============================================================
# 12.3. BOOTSTRAP DES VARIABLES QUANTITATIVES
# ============================================================

def bootstrap_quantitatif(variable, population):

    print("\nVariable quantitative :", variable)

    debut = time.perf_counter()

    x, y, clusters, nb_proprietaires = (
        charger_variable(variable, population)
    )

    valeurs_uniques, codes = np.unique(
        x,
        return_inverse=True
    )

    codes = codes.astype(np.int32)

    nb_valeurs = len(valeurs_uniques)

    codes_0 = codes[y == 0]
    codes_1 = codes[y == 1]

    clusters_0 = clusters[y == 0]
    clusters_1 = clusters[y == 1]

    del x, y, clusters, codes, valeurs_uniques

    gc.collect()

    def calcul_delta(poids):

        f0 = np.bincount(
            codes_0,
            weights=poids[clusters_0],
            minlength=nb_valeurs
        )

        f1 = np.bincount(
            codes_1,
            weights=poids[clusters_1],
            minlength=nb_valeurs
        )

        n0 = f0.sum()
        n1 = f1.sum()

        if n0 == 0 or n1 == 0:
            return np.nan

        inferieurs_0 = np.cumsum(f0) - f0

        u = np.sum(
            f1 * (inferieurs_0 + 0.5 * f0)
        )

        return 2 * u / (n0 * n1) - 1

    # Validation avec les resultats classiques

    poids_initiaux = np.ones(
        nb_proprietaires,
        dtype=np.int64
    )

    delta_observe = calcul_delta(
        poids_initiaux
    )

    delta_reference = tests_quantitatifs.loc[
        tests_quantitatifs["variable"] == variable,
        "delta_cliff"
    ].iloc[0]

    verifier(
        np.isclose(
            delta_observe,
            delta_reference,
            rtol=1e-10,
            atol=1e-12
        ),
        "Concordance du delta observe"
    )

    print("Nombre de proprietaires :", nb_proprietaires)
    print("Nombre de valeurs distinctes :", nb_valeurs)
    print("Delta observe :", delta_observe)

    rng = np.random.default_rng(SEED)

    resultats = np.empty(
        N_BOOTSTRAP,
        dtype=np.float64
    )

    for iteration in range(N_BOOTSTRAP):

        poids = tirer_poids(
            rng,
            nb_proprietaires
        )

        resultats[iteration] = calcul_delta(
            poids
        )

        if (iteration + 1) % 500 == 0:

            print(
                f"Replication {iteration + 1}"
                f"/{N_BOOTSTRAP}",
                flush=True
            )

    inf, sup, nb_valides = (
        intervalle_confiance(resultats)
    )

    verifier(
        -1 <= inf <= sup <= 1,
        "Validite de l'intervalle de confiance"
    )

    duree = time.perf_counter() - debut

    resultat = {
        "variable": variable,
        "population": population,
        "effectif": bilan[population]["effectif"],
        "nb_proprietaires": nb_proprietaires,
        "nb_bootstrap": N_BOOTSTRAP,
        "nb_valides": nb_valides,
        "seed": SEED,
        "delta_cliff": delta_observe,
        "ic95_inf": inf,
        "ic95_sup": sup,
        "ic_exclut_zero": exclut_valeur_neutre(
            inf, sup, 0
        ),
        "temps_secondes": duree
    }

    print(
        f"Delta de Cliff : {delta_observe:.6f}"
    )

    print(
        f"IC 95 % : [{inf:.6f} ; {sup:.6f}]"
    )

    print(
        "Replications valides :",
        nb_valides,
        "/",
        N_BOOTSTRAP
    )

    print(
        f"Temps total : {duree / 60:.2f} minutes"
    )

    return resultat


# ============================================================
# 12.4. BOOTSTRAP DES VARIABLES BINAIRES
# ============================================================

def bootstrap_binaire(variable, population):

    print("\nVariable binaire :", variable)

    debut = time.perf_counter()

    x, y, clusters, nb_proprietaires = (
        charger_variable(variable, population)
    )

    verifier(
        np.isin(x, [0, 1]).all(),
        "Validite de la variable binaire"
    )

    # Codage des quatre cellules :
    #
    # 0 : caracteristique absente, non reutilise
    # 1 : caracteristique absente, reutilise
    # 2 : caracteristique presente, non reutilise
    # 3 : caracteristique presente, reutilise

    cellules = 2 * x + y

    # Construction d'une table de contingence
    # pour chaque proprietaire

    indices = (
        clusters.astype(np.int64) * 4
        + cellules
    )

    tables_proprietaires = np.bincount(
        indices,
        minlength=nb_proprietaires * 4
    ).reshape(nb_proprietaires, 4)

    verifier(
        tables_proprietaires.sum()
        == bilan[population]["effectif"],
        "Conservation des effectifs des tables"
    )

    del x, y, clusters, cellules, indices

    gc.collect()

    def calcul_indicateurs(poids):

        # Somme ponderee des tables individuelles

        table = poids @ tables_proprietaires

        a, b, c, d = table.astype(np.float64)

        if a + b == 0 or c + d == 0:

            return np.nan, np.nan

        taux_0 = b / (a + b)
        taux_1 = d / (c + d)

        difference = (taux_1 - taux_0) * 100

        if b * c == 0:

            odds_ratio = np.nan

        else:

            odds_ratio = (a * d) / (b * c)

        return odds_ratio, difference

    poids_initiaux = np.ones(
        nb_proprietaires,
        dtype=np.int64
    )

    or_observe, difference_observee = (
        calcul_indicateurs(poids_initiaux)
    )

    reference = tests_binaires.loc[
        tests_binaires["variable"] == variable
    ].iloc[0]

    verifier(
        np.isclose(
            or_observe,
            reference["odds_ratio"],
            rtol=1e-10,
            atol=1e-12
        ),
        "Concordance de l'odds ratio"
    )

    verifier(
        np.isclose(
            difference_observee,
            reference["difference_points"],
            rtol=1e-10,
            atol=1e-12
        ),
        "Concordance de la difference des taux"
    )

    print("Nombre de proprietaires :", nb_proprietaires)
    print("Odds ratio observe :", or_observe)
    print("Difference observee :", difference_observee)

    rng = np.random.default_rng(SEED)

    resultats_or = np.empty(
        N_BOOTSTRAP,
        dtype=np.float64
    )

    resultats_difference = np.empty(
        N_BOOTSTRAP,
        dtype=np.float64
    )

    for iteration in range(N_BOOTSTRAP):

        poids = tirer_poids(
            rng,
            nb_proprietaires
        )

        odds_ratio, difference = (
            calcul_indicateurs(poids)
        )

        resultats_or[iteration] = odds_ratio

        resultats_difference[iteration] = (
            difference
        )

        if (iteration + 1) % 500 == 0:

            print(
                f"Replication {iteration + 1}"
                f"/{N_BOOTSTRAP}",
                flush=True
            )

    or_inf, or_sup, nb_valides_or = (
        intervalle_confiance(resultats_or)
    )

    diff_inf, diff_sup, nb_valides_diff = (
        intervalle_confiance(
            resultats_difference
        )
    )

    verifier(
        0 <= or_inf <= or_sup,
        "Validite de l'IC de l'odds ratio"
    )

    verifier(
        -100 <= diff_inf <= diff_sup <= 100,
        "Validite de l'IC de la difference"
    )

    duree = time.perf_counter() - debut

    resultat = {
        "variable": variable,
        "population": population,
        "effectif": bilan[population]["effectif"],
        "nb_proprietaires": nb_proprietaires,
        "nb_bootstrap": N_BOOTSTRAP,
        "nb_valides_or": nb_valides_or,
        "nb_valides_difference": nb_valides_diff,
        "seed": SEED,
        "odds_ratio": or_observe,
        "or_ic95_inf": or_inf,
        "or_ic95_sup": or_sup,
        "or_ic_exclut_un": exclut_valeur_neutre(
            or_inf, or_sup, 1
        ),
        "difference_points": difference_observee,
        "difference_ic95_inf": diff_inf,
        "difference_ic95_sup": diff_sup,
        "difference_ic_exclut_zero":
            exclut_valeur_neutre(
                diff_inf, diff_sup, 0
            ),
        "temps_secondes": duree
    }

    print(f"Odds ratio : {or_observe:.6f}")

    print(
        f"IC 95 % OR : "
        f"[{or_inf:.6f} ; {or_sup:.6f}]"
    )

    print(
        f"Difference des taux : "
        f"{difference_observee:.6f} points"
    )

    print(
        f"IC 95 % difference : "
        f"[{diff_inf:.6f} ; {diff_sup:.6f}]"
    )

    print(
        "Replications valides OR :",
        nb_valides_or,
        "/",
        N_BOOTSTRAP
    )

    print(
        "Replications valides difference :",
        nb_valides_diff,
        "/",
        N_BOOTSTRAP
    )

    print(
        f"Temps total : {duree / 60:.2f} minutes"
    )

    return resultat


# ============================================================
# 12.5. VALIDATION SUR UN EXEMPLE FICTIF
# ============================================================

print("\n=== VALIDATION DU BOOTSTRAP PONDERE ===")

x_test = np.array([1, 2, 2, 3, 5, 6])

y_test = np.array([0, 1, 0, 1, 0, 1])

clusters_test = np.array([0, 0, 1, 1, 2, 2])

poids_test = np.array([2, 0, 1])

# Methode classique : duplication des observations

x_repete = np.repeat(
    x_test,
    poids_test[clusters_test]
)

y_repete = np.repeat(
    y_test,
    poids_test[clusters_test]
)

n0_test = np.sum(y_repete == 0)
n1_test = np.sum(y_repete == 1)

u_reference = mannwhitneyu(
    x_repete[y_repete == 1],
    x_repete[y_repete == 0],
    alternative="two-sided",
    method="asymptotic"
).statistic

delta_reference = (
    2 * u_reference / (n0_test * n1_test) - 1
)

# Methode optimisee : frequences ponderees

valeurs_test, codes_test = np.unique(
    x_test,
    return_inverse=True
)

f0_test = np.bincount(
    codes_test[y_test == 0],
    weights=poids_test[
        clusters_test[y_test == 0]
    ],
    minlength=len(valeurs_test)
)

f1_test = np.bincount(
    codes_test[y_test == 1],
    weights=poids_test[
        clusters_test[y_test == 1]
    ],
    minlength=len(valeurs_test)
)

_, _, delta_optimise, _ = (
    mann_whitney_frequences(
        f0_test,
        f1_test
    )
)

verifier(
    np.isclose(
        delta_reference,
        delta_optimise
    ),
    "Equivalence duplication et ponderation"
)

# Validation des tables binaires par proprietaire

binaire_test = np.array([0, 1, 1, 0, 1, 0])

cellules_test = 2 * binaire_test + y_test

tables_test = np.bincount(
    clusters_test * 4 + cellules_test,
    minlength=12
).reshape(3, 4)

table_ponderee = poids_test @ tables_test

table_dupliquee = np.bincount(
    np.repeat(
        cellules_test,
        poids_test[clusters_test]
    ),
    minlength=4
)

verifier(
    np.array_equal(
        table_ponderee,
        table_dupliquee
    ),
    "Equivalence des tables binaires ponderees"
)


# ============================================================
# 12.6. EXECUTION DES CINQ BOOTSTRAPS
# ============================================================

resultats_bootstrap_quantitatifs = []

for variable, population in variables_quantitatives:

    resultat = bootstrap_quantitatif(
        variable,
        population
    )

    resultats_bootstrap_quantitatifs.append(
        resultat
    )

    gc.collect()


resultats_bootstrap_binaires = []

for variable, population in variables_binaires:

    resultat = bootstrap_binaire(
        variable,
        population
    )

    resultats_bootstrap_binaires.append(
        resultat
    )

    gc.collect()


bootstrap_quantitatifs = pd.DataFrame(
    resultats_bootstrap_quantitatifs
)

bootstrap_binaires = pd.DataFrame(
    resultats_bootstrap_binaires
)


# ============================================================
# 12.7. SYNTHESE DES RESULTATS
# ============================================================

print("\n=== SYNTHESE BOOTSTRAP QUANTITATIF ===")

print(
    bootstrap_quantitatifs
    .round(6)
    .to_string(index=False)
)

print("\n=== SYNTHESE BOOTSTRAP BINAIRE ===")

print(
    bootstrap_binaires
    .round(6)
    .to_string(index=False)
)


# ============================================================
# 12.8. CONTROLES FINAUX
# ============================================================

print("\n=== CONTROLES FINAUX DU BOOTSTRAP ===")

verifier(
    len(bootstrap_quantitatifs) == 2,
    "Nombre de variables quantitatives"
)

verifier(
    len(bootstrap_binaires) == 3,
    "Nombre de variables binaires"
)

verifier(
    bootstrap_quantitatifs["variable"].is_unique
    and bootstrap_binaires["variable"].is_unique,
    "Unicite des resultats"
)

verifier(
    (
        bootstrap_quantitatifs["nb_valides"]
        >= 0.99 * N_BOOTSTRAP
    ).all(),
    "Validite des replications quantitatives"
)

verifier(
    (
        bootstrap_binaires["nb_valides_or"]
        >= 0.99 * N_BOOTSTRAP
    ).all()
    and (
        bootstrap_binaires["nb_valides_difference"]
        >= 0.99 * N_BOOTSTRAP
    ).all(),
    "Validite des replications binaires"
)


# ============================================================
# 12.9. EXPORT DES RESULTATS
# ============================================================

print("\n=== EXPORT DES RESULTATS BOOTSTRAP ===")

exporter(
    bootstrap_quantitatifs,
    "bootstrap_quantitatifs.csv"
)

exporter(
    bootstrap_binaires,
    "bootstrap_binaires.csv"
)

conn.close()

duree_totale = time.perf_counter() - debut_total

print(
    "\nTemps total du bootstrap :",
    round(duree_totale / 60, 2),
    "minutes"
)

print(
    "\nLes intervalles de confiance sont individuels "
    "et non corriges pour les comparaisons multiples."
)

print(
    "\nTests statistiques RQ2 sur le dataset complet "
    "termines avec succes."
)
