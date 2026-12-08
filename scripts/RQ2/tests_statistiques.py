import sys
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from project_config import RESULTS_DIR

RQ2_DIR = RESULTS_DIR / "RQ2"

# Chargement des populations d'analyse
df_contenu = pd.read_csv(
    RQ2_DIR / "population_contenu.csv",
    sep=";",
    encoding="utf-8-sig"
)

df_composition = pd.read_csv(
    RQ2_DIR / "population_composition.csv",
    sep=";",
    encoding="utf-8-sig"
)

# Diagnostic de la concentration des observations

print("\n=== DIAGNOSTIC DE L'INDEPENDANCE ===")

resultats_concentration = []

for nom, population in [
    ("Contenu", df_contenu),
    ("Composition", df_composition)
]:

    assert population["file_sha"].is_unique

    for variable in [
        "depot_reference",
        "proprietaire_reference"
    ]:

        assert population[variable].notna().all()

        tailles = population.groupby(variable).size()

        groupes_multiples = tailles[tailles > 1]

        resultats_concentration.append({
            "population": nom,
            "unite_regroupement": variable,
            "nb_skills": len(population),
            "nb_groupes": len(tailles),
            "nb_groupes_uniques": (tailles == 1).sum(),
            "nb_groupes_multiples": len(groupes_multiples),
            "taille_moyenne": tailles.mean(),
            "taille_mediane": tailles.median(),
            "P95": tailles.quantile(0.95),
            "P99": tailles.quantile(0.99),
            "taille_max": tailles.max(),
            "skills_groupes_multiples_pct": (
                groupes_multiples.sum() / len(population) * 100
            ),
            "part_top_10_pct": (
                tailles.nlargest(10).sum()
                / len(population) * 100
            )
        })

        print(f"\nPopulation : {nom}")
        print(f"Regroupement : {variable}")
        print("\nDistribution des tailles des groupes :")

        print(tailles.describe(
            percentiles=[0.50, 0.90, 0.95, 0.99]
        ).round(2))

        print("\nLes 10 groupes les plus importants :")
        print(tailles.nlargest(10))

diagnostic_concentration = pd.DataFrame(
    resultats_concentration
)

print("\n=== SYNTHESE DE LA CONCENTRATION ===")

print(
    diagnostic_concentration.round(2).to_string(index=False)
)

diagnostic_concentration.to_csv(
    RQ2_DIR / "diagnostic_concentration.csv",
    sep=";",
    encoding="utf-8-sig",
    index=False
)
from scipy.stats import mannwhitneyu


# Interpretation de la taille de l'effet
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


# Tests statistiques des variables quantitatives
print("\n=== TESTS DE MANN-WHITNEY U ===")

variables_quantitatives = [
    ("body_chars", df_contenu),
    ("sibling_count", df_composition)
]

resultats_quantitatifs = []

for variable, population in variables_quantitatives:

    # Groupe des skills reutilises
    groupe_1 = population.loc[
        population["reutilise"] == 1, variable
    ].dropna()

    # Groupe des skills non reutilises
    groupe_0 = population.loc[
        population["reutilise"] == 0, variable
    ].dropna()

    n1 = len(groupe_1)
    n0 = len(groupe_0)

    assert n1 > 0 and n0 > 0

    # Test bilateral de Mann-Whitney
    statistique_u, p_value = mannwhitneyu(
        groupe_1,
        groupe_0,
        alternative="two-sided",
        method="asymptotic"
    )

    # Calcul du delta de Cliff
    delta = (2 * statistique_u / (n1 * n0)) - 1

    assert -1 <= delta <= 1

    resultats_quantitatifs.append({
        "variable": variable,
        "test": "Mann-Whitney U",
        "n_reutilises": n1,
        "n_non_reutilises": n0,
        "mediane_reutilises": groupe_1.median(),
        "mediane_non_reutilises": groupe_0.median(),
        "statistique_U": statistique_u,
        "p_value_brute": p_value,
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
            "delta_cliff": lambda x: f"{x:.4f}"
        }
    )
)

from scipy.stats import chi2_contingency, fisher_exact


# Interpretation du V de Cramer pour une table 2x2
def interpreter_cramer(v):

    if v < 0.1:
        return "Negligeable"
    elif v < 0.3:
        return "Faible"
    elif v < 0.5:
        return "Moyenne"
    else:
        return "Forte"


print("\n=== TESTS DES VARIABLES BINAIRES ===")

variables_binaires = [
    ("frontmatter_valid", df_contenu),
    ("has_scripts", df_composition),
    ("has_references", df_composition)
]

resultats_binaires = []

for variable, population in variables_binaires:

    donnees = population[
        [variable, "reutilise"]
    ].dropna()

    # Construction de la table de contingence
    table = pd.crosstab(
        donnees[variable],
        donnees["reutilise"]
    ).reindex(
        index=[0, 1],
        columns=[0, 1],
        fill_value=0
    )

    print(f"\nVariable : {variable}")
    print(table)

    assert (table.sum(axis=0) > 0).all()
    assert (table.sum(axis=1) > 0).all()

    # Test du Khi-deux sans correction de Yates
    chi2, p_chi2, ddl, attendus = chi2_contingency(
        table,
        correction=False
    )

    # Choix du test selon les effectifs theoriques
    if attendus.min() < 5:

        _, p_value = fisher_exact(
            table,
            alternative="two-sided"
        )

        test = "Fisher exact"

    else:

        p_value = p_chi2
        test = "Khi-deux"

    # Calcul du V de Cramer
    n = table.to_numpy().sum()

    v_cramer = np.sqrt(
        chi2 / (
            n * min(
                table.shape[0] - 1,
                table.shape[1] - 1
            )
        )
    )

    # Calcul de l'odds ratio
    odds_ratio, _ = fisher_exact(table)

    # Taux de reutilisation par modalite
    taux_0 = table.loc[0, 1] / table.loc[0].sum()
    taux_1 = table.loc[1, 1] / table.loc[1].sum()

    resultats_binaires.append({
        "variable": variable,
        "test": test,
        "effectif": n,
        "chi2": chi2,
        "degres_liberte": ddl,
        "effectif_theorique_min": attendus.min(),
        "p_value_brute": p_value,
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
            "v_cramer": lambda x: f"{x:.4f}",
            "odds_ratio": lambda x: f"{x:.4f}"
        }
    )
)

from statsmodels.stats.multitest import multipletests

# Correction des cinq tests multiples

print("\n=== CORRECTION DE HOLM ===")

ALPHA = 0.05

# Regroupement des cinq tests
tests_globaux = pd.concat([
    tests_quantitatifs[
        ["variable", "test", "p_value_brute"]
    ],
    tests_binaires[
        ["variable", "test", "p_value_brute"]
    ]
], ignore_index=True)

# Verification du nombre de tests
assert len(tests_globaux) == 5
assert tests_globaux["variable"].is_unique

assert tests_globaux["p_value_brute"].between(
    0, 1
).all()

# Correction de Holm
rejets, p_corrigees, _, _ = multipletests(
    tests_globaux["p_value_brute"],
    alpha=ALPHA,
    method="holm"
)

tests_globaux["p_value_holm"] = p_corrigees

tests_globaux["significatif_holm"] = rejets

tests_globaux["decision_classique"] = np.where(
    rejets,
    "Rejet de H0",
    "H0 non rejetee"
)

# Verification des p-values corrigees
assert (
    tests_globaux["p_value_holm"]
    >= tests_globaux["p_value_brute"]
).all()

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
    tests_globaux["significatif_holm"].sum(),
    "/",
    len(tests_globaux)
)

# Bootstrap par proprietaire de reference

N_BOOTSTRAP = 5000
SEED = 42

rng = np.random.default_rng(SEED)


def bootstrap_cluster(population, variable, statistique):

    donnees = population[
        [
            variable,
            "reutilise",
            "proprietaire_reference"
        ]
    ].dropna().reset_index(drop=True)

    # Indices des observations par proprietaire
    groupes = list(
        donnees.groupby(
            "proprietaire_reference",
            sort=True
        ).indices.values()
    )

    nb_groupes = len(groupes)

    x = donnees[variable].to_numpy()
    y = donnees["reutilise"].to_numpy()

    resultats = []

    for iteration in range(N_BOOTSTRAP):

        # Tirage des proprietaires avec remise
        groupes_tires = rng.integers(
            0,
            nb_groupes,
            size=nb_groupes
        )

        # Recuperation de tous leurs skills
        indices = np.concatenate([
            groupes[i] for i in groupes_tires
        ])

        # Calcul de la statistique
        valeur = statistique(
            x[indices],
            y[indices]
        )

        resultats.append(valeur)

    return np.asarray(resultats)

# Calcul du delta de Cliff

def calcul_delta(x, y):

    groupe_1 = x[y == 1]
    groupe_0 = x[y == 0]

    n1 = len(groupe_1)
    n0 = len(groupe_0)

    if n1 == 0 or n0 == 0:
        return np.nan

    u = mannwhitneyu(
        groupe_1,
        groupe_0,
        alternative="two-sided",
        method="asymptotic"
    ).statistic

    return (2 * u / (n1 * n0)) - 1


print("\n=== BOOTSTRAP DES VARIABLES QUANTITATIVES ===")

resultats_bootstrap_quantitatifs = []

for variable, population in variables_quantitatives:

    print(f"\nBootstrap en cours : {variable}", flush=True)

    valeurs = bootstrap_cluster(
        population,
        variable,
        calcul_delta
    )

    valeurs_valides = valeurs[np.isfinite(valeurs)]

    assert len(valeurs_valides) > 0

    borne_inf, borne_sup = np.percentile(
        valeurs_valides,
        [2.5, 97.5]
    )

    delta_observe = tests_quantitatifs.loc[
        tests_quantitatifs["variable"] == variable,
        "delta_cliff"
    ].iloc[0]

    resultats_bootstrap_quantitatifs.append({
        "variable": variable,
        "delta_observe": delta_observe,
        "ic95_inf": borne_inf,
        "ic95_sup": borne_sup,
        "nb_replicats_valides": len(valeurs_valides),
        "nb_replicats_invalides": (
            N_BOOTSTRAP - len(valeurs_valides)
        ),
        "ic_exclut_zero": (
            borne_inf > 0 or borne_sup < 0
        )
    })

bootstrap_quantitatifs = pd.DataFrame(
    resultats_bootstrap_quantitatifs
)

print("\n=== RESULTATS DU BOOTSTRAP QUANTITATIF ===")

print(
    bootstrap_quantitatifs.round(5).to_string(index=False)
)

# Calcul de l'odds ratio et de la difference des taux

def calcul_effets_binaires(x, y):

    a = np.sum((x == 0) & (y == 0))
    b = np.sum((x == 0) & (y == 1))
    c = np.sum((x == 1) & (y == 0))
    d = np.sum((x == 1) & (y == 1))

    # Odds ratio
    if min(a, b, c, d) == 0:
        odds_ratio = np.nan
    else:
        odds_ratio = (a * d) / (b * c)

    # Difference des taux en points de pourcentage
    if (a + b) == 0 or (c + d) == 0:
        difference = np.nan
    else:
        taux_0 = b / (a + b)
        taux_1 = d / (c + d)

        difference = (taux_1 - taux_0) * 100

    return np.array([odds_ratio, difference])

print("\n=== BOOTSTRAP DES VARIABLES BINAIRES ===")

resultats_bootstrap_binaires = []

for variable, population in variables_binaires:

    print(
        f"\nBootstrap en cours : {variable}",
        flush=True
    )

    valeurs = bootstrap_cluster(
        population,
        variable,
        calcul_effets_binaires
    )

    # Separation des deux mesures d'effet
    valeurs_or = valeurs[:, 0]
    valeurs_diff = valeurs[:, 1]

    # Conservation des replicats valides
    or_valides = valeurs_or[
        np.isfinite(valeurs_or)
    ]

    diff_valides = valeurs_diff[
        np.isfinite(valeurs_diff)
    ]

    assert len(or_valides) > 0
    assert len(diff_valides) > 0

    # Intervalles de confiance
    or_inf, or_sup = np.percentile(
        or_valides,
        [2.5, 97.5]
    )

    diff_inf, diff_sup = np.percentile(
        diff_valides,
        [2.5, 97.5]
    )

    # Recuperation des valeurs observees
    observe = tests_binaires.loc[
        tests_binaires["variable"] == variable
    ].iloc[0]

    resultats_bootstrap_binaires.append({
        "variable": variable,

        "odds_ratio_observe": observe["odds_ratio"],
        "or_ic95_inf": or_inf,
        "or_ic95_sup": or_sup,

        "difference_observee": observe[
            "difference_points"
        ],

        "diff_ic95_inf": diff_inf,
        "diff_ic95_sup": diff_sup,

        "nb_replicats_or_valides": len(or_valides),

        "nb_replicats_diff_valides": len(diff_valides),

        "or_ic_exclut_un": (
            or_inf > 1 or or_sup < 1
        ),

        "diff_ic_exclut_zero": (
            diff_inf > 0 or diff_sup < 0
        )
    })

bootstrap_binaires = pd.DataFrame(
    resultats_bootstrap_binaires
)

print("\n=== RESULTATS DU BOOTSTRAP BINAIRE ===")

print(
    bootstrap_binaires.round(5).to_string(index=False)
)

# Export des resultats statistiques

print("\n=== EXPORT DES RESULTATS STATISTIQUES ===")

# Ajout des p-values corrigees aux resultats detailles
colonnes_holm = [
    "variable",
    "p_value_holm",
    "significatif_holm",
    "decision_classique"
]

tests_quantitatifs_finaux = tests_quantitatifs.merge(
    tests_globaux[colonnes_holm],
    on="variable",
    validate="one_to_one"
).merge(
    bootstrap_quantitatifs,
    on="variable",
    validate="one_to_one"
)

tests_binaires_finaux = tests_binaires.merge(
    tests_globaux[colonnes_holm],
    on="variable",
    validate="one_to_one"
).merge(
    bootstrap_binaires,
    on="variable",
    validate="one_to_one"
)

# Verification des effectifs
assert len(tests_quantitatifs_finaux) == 2
assert len(tests_binaires_finaux) == 3

# Export des tableaux
exports = {
    "tests_quantitatifs.csv": tests_quantitatifs_finaux,
    "tests_binaires.csv": tests_binaires_finaux,
    "correction_holm.csv": tests_globaux,
    "bootstrap_quantitatifs.csv": bootstrap_quantitatifs,
    "bootstrap_binaires.csv": bootstrap_binaires
}

for nom_fichier, tableau in exports.items():

    chemin = RQ2_DIR / nom_fichier

    tableau.to_csv(
        chemin,
        sep=";",
        encoding="utf-8-sig",
        index=False
    )

    print(f"{nom_fichier} : {len(tableau)} lignes")

print("\nAnalyse bivariee terminee.")