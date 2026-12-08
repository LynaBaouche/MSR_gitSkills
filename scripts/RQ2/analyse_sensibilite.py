import sys
from pathlib import Path

import pandas as pd
import numpy as np
import statsmodels.api as sm

from statsmodels.stats.multitest import multipletests

sys.path.append(
    str(Path(__file__).resolve().parents[1])
)

from project_config import RESULTS_DIR

RQ2_DIR = RESULTS_DIR / "RQ2"



# CHARGEMENT DES POPULATIONS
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

print("=== POPULATIONS DE REFERENCE ===")

print("Contenu :", len(df_contenu))
print("Composition complete :", len(df_composition))

# Composition collectee, complete ou tronquee

df_composition_collectee = df_contenu[
    df_contenu["composition_fetched"] == 1
].dropna(
    subset=[
        "has_scripts",
        "has_references",
        "sibling_count"
    ]
).copy()

print(
    "Composition collectee :",
    len(df_composition_collectee)
)

# VERIFICATION DES VARIABLES DE SENSIBILITE
colonnes_sensibilite = [
    "reutilise",
    "reutilise_hors_agregateurs_50",
    "reutilise_hors_agregateurs_100",
    "reutilise_hors_agregateurs_200",
    "reutilise_non_forks_connus",
    "contenu_repare"
]

print("\n=== VERIFICATION DES VARIABLES ===")

for colonne in colonnes_sensibilite:

    print(f"\n{colonne}")

    print(
        df_contenu[colonne].value_counts(
            dropna=False
        )
    )

# DEFINITION DES SCENARIOS


scenarios = [
    (
        "S0_reference",
        "reutilise",
        df_contenu,
        df_composition
    ),
    (
        "S1_hors_agregateurs_100",
        "reutilise_hors_agregateurs_100",
        df_contenu,
        df_composition
    ),
    (
        "S2_hors_agregateurs_50",
        "reutilise_hors_agregateurs_50",
        df_contenu,
        df_composition
    ),
    (
        "S3_hors_agregateurs_200",
        "reutilise_hors_agregateurs_200",
        df_contenu,
        df_composition
    ),
    (
        "S4_non_forks_connus",
        "reutilise_non_forks_connus",
        df_contenu,
        df_composition
    ),
    (
        "S5_sans_contenus_repares",
        "reutilise",
        df_contenu[
            df_contenu["contenu_repare"] == 0
        ],
        df_composition[
            df_composition["contenu_repare"] == 0
        ]
    ),
    (
        "S6_composition_collectee",
        "reutilise",
        None,
        df_composition_collectee
    )
]

#VARIABLES EXPLICATIVES


variables_m1 = [
    "log_body_chars",
    "frontmatter_valid"
]

variables_m2 = [
    "log_body_chars",
    "frontmatter_valid",
    "has_scripts",
    "has_references",
    "log_sibling_count"
]

# FONCTION COMMUNE DE REGRESSION LOGISTIQUE


def estimer_modele(
    population,
    cible,
    variables,
    scenario,
    nom_modele
):

    df = population.copy()

    # Exclusion des contenus devenus non observables
    df = df.dropna(subset=[cible]).copy()

    # Transformation logarithmique
    df["log_body_chars"] = np.log1p(
        df["body_chars"]
    )

    if "log_sibling_count" in variables:

        df["log_sibling_count"] = np.log1p(
            df["sibling_count"]
        )

    # Verification des donnees
    assert df["file_sha"].is_unique
    assert df[variables].notna().all().all()
    assert df[cible].isin([0, 1]).all()
    assert df[cible].nunique() == 2

    # Variables explicatives
    X = sm.add_constant(
        df[variables].astype(float)
    )

    # Variable dependante
    y = df[cible].astype(int)

    # Regroupement par proprietaire de reference
    groupes = df["proprietaire_reference"]

    assert groupes.notna().all()

    # Estimation du modele logistique
    resultat = sm.Logit(y, X).fit(
        disp=False,
        maxiter=200,
        cov_type="cluster",
        cov_kwds={
            "groups": groupes,
            "use_correction": True
        }
    )

    # Verification de la convergence
    assert resultat.mle_retvals["converged"]

    # Intervalles de confiance individuels a 95 %
    ic = resultat.conf_int(alpha=0.05)

    lignes = []

    for variable in variables:

        lignes.append({
            "scenario": scenario,
            "modele": nom_modele,
            "variable": variable,
            "effectif": len(df),
            "nb_non_observables": len(population) - len(df),
            "nb_reutilises": int(y.sum()),
            "taux_reutilisation_pct": y.mean() * 100,
            "nb_proprietaires": groupes.nunique(),
            "coefficient": resultat.params[variable],
            "odds_ratio": np.exp(
                resultat.params[variable]
            ),
            "ic95_inf": np.exp(
                ic.loc[variable, 0]
            ),
            "ic95_sup": np.exp(
                ic.loc[variable, 1]
            ),
            "p_value": resultat.pvalues[variable]
        })

    return lignes

#EXECUTION DES SCENARIOS


print("\n=== ANALYSE DE SENSIBILITE ===")

resultats_sensibilite = []

for scenario, cible, pop_m1, pop_m2 in scenarios:

    print(f"\nScenario : {scenario}")

    # Estimation du modele M1
    if pop_m1 is not None:

        resultats_sensibilite.extend(
            estimer_modele(
                pop_m1,
                cible,
                variables_m1,
                scenario,
                "M1"
            )
        )

        print("M1 : convergence OK")

    # Estimation du modele M2
    if pop_m2 is not None:

        resultats_sensibilite.extend(
            estimer_modele(
                pop_m2,
                cible,
                variables_m2,
                scenario,
                "M2"
            )
        )

        print("M2 : convergence OK")


sensibilite = pd.DataFrame(
    resultats_sensibilite
)

#VERIFICATION DES RESULTATS


assert len(sensibilite) == 47

assert sensibilite.groupby(
    ["scenario", "modele"]
).ngroups == 13

assert not sensibilite.duplicated(
    subset=[
        "scenario",
        "modele",
        "variable"
    ]
).any()

print("\nVerification : 13 modeles et 47 estimations.")



# CORRECTION DE HOLM


# Correction par scenario et par modele

sensibilite["p_value_holm"] = (
    sensibilite.groupby(
        ["scenario", "modele"]
    )["p_value"].transform(
        lambda p: multipletests(
            p,
            method="holm"
        )[1]
    )
)

sensibilite["significatif_holm"] = (
    sensibilite["p_value_holm"] < 0.05
)

#AFFICHAGE DES RESULTATS


print("\n=== RESULTATS DE SENSIBILITE ===")

colonnes_affichage = [
    "scenario",
    "modele",
    "variable",
    "effectif",
    "nb_reutilises",
    "odds_ratio",
    "ic95_inf",
    "ic95_sup",
    "p_value_holm",
    "significatif_holm"
]

print(
    sensibilite[colonnes_affichage]
    .round(4)
    .to_string(index=False)
)

#  EXPORT DES RESULTATS


sensibilite.to_csv(
    RQ2_DIR / "analyse_sensibilite.csv",
    sep=";",
    encoding="utf-8-sig",
    index=False
)

print("\nFichier genere : analyse_sensibilite.csv")
print("Nombre de lignes :", len(sensibilite))

print("\nAnalyse de sensibilite terminee.")