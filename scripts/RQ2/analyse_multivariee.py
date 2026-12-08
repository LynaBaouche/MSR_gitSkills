import sys
from pathlib import Path

import pandas as pd
import numpy as np
import statsmodels.api as sm

sys.path.append(
    str(Path(__file__).resolve().parents[1])
)

from project_config import RESULTS_DIR

RQ2_DIR = RESULTS_DIR / "RQ2"

# Chargement des populations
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

# Verification des populations
for nom, df in [
    ("Contenu", df_contenu),
    ("Composition", df_composition)
]:

    assert df["file_sha"].is_unique
    assert df["reutilise"].isin([0, 1]).all()
    assert df["proprietaire_reference"].notna().all()

    print(f"\nPopulation : {nom}")
    print(f"Effectif : {len(df)}")
    print(df["reutilise"].value_counts())

# Transformation logarithmique
df_contenu["log_body_chars"] = np.log1p(
    df_contenu["body_chars"]
)

df_composition["log_body_chars"] = np.log1p(
    df_composition["body_chars"]
)

df_composition["log_sibling_count"] = np.log1p(
    df_composition["sibling_count"]
)

# Variables explicatives
variables_modele_1 = [
    "log_body_chars",
    "frontmatter_valid"
]

variables_modele_2 = [
    "log_body_chars",
    "frontmatter_valid",
    "has_scripts",
    "has_references",
    "log_sibling_count"
]

print("\n=== VERIFICATION DES VARIABLES ===")

print(
    df_contenu[variables_modele_1]
    .isna().sum()
)

print(
    df_composition[variables_modele_2]
    .isna().sum()
)

# Diagnostic de correlation

print("\n=== MATRICE DE CORRELATION DE SPEARMAN ===")

correlation = df_composition[
    variables_modele_2
].corr(method="spearman")

print(correlation.round(4).to_string())

# Export de la matrice
correlation.to_csv(
    RQ2_DIR / "correlation_spearman.csv",
    sep=";",
    encoding="utf-8-sig"
)

from statsmodels.stats.outliers_influence import (
    variance_inflation_factor
)

print("\n=== DIAGNOSTIC DE MULTICOLINEARITE : VIF ===")

configurations = [
    (
        "M1_contenu",
        df_contenu,
        variables_modele_1
    ),
    (
        "M1_composition_complete",
        df_composition,
        variables_modele_1
    ),
    (
        "M2_complet",
        df_composition,
        variables_modele_2
    )
]

resultats_vif = []

for nom, population, variables in configurations:

    X = population[variables].astype(float)

    # Ajout de la constante
    X = sm.add_constant(X)

    for i, variable in enumerate(X.columns):

        if variable == "const":
            continue

        vif = variance_inflation_factor(
            X.to_numpy(),
            i
        )

        resultats_vif.append({
            "modele": nom,
            "variable": variable,
            "VIF": vif
        })

diagnostic_vif = pd.DataFrame(resultats_vif)

print(
    diagnostic_vif.round(4).to_string(index=False)
)

diagnostic_vif.to_csv(
    RQ2_DIR / "diagnostic_vif.csv",
    sep=";",
    encoding="utf-8-sig",
    index=False
)
print("\n=== REGRESSION LOGISTIQUE MULTIVARIEE ===")

modeles = {}
resultats_regression = []

for nom, population, variables in configurations:

    print(f"\n=== MODELE : {nom} ===")

    # Variables explicatives
    X = population[variables].astype(float)
    X = sm.add_constant(X)

    # Variable dependante
    y = population["reutilise"].astype(int)

    # Groupes pour les erreurs standards robustes
    groupes = population["proprietaire_reference"]

    assert X.notna().all().all()
    assert y.isin([0, 1]).all()
    assert groupes.notna().all()

    # Estimation du modele logistique
    modele = sm.Logit(y, X)

    resultat = modele.fit(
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

    modeles[nom] = resultat

    print(resultat.summary())

    # Intervalles de confiance robustes
    ic = resultat.conf_int(alpha=0.05)

    for variable in variables:

        coefficient = resultat.params[variable]

        resultats_regression.append({
            "modele": nom,
            "variable": variable,
            "effectif": int(resultat.nobs),
            "nb_proprietaires": groupes.nunique(),
            "coefficient": coefficient,
            "erreur_standard_robuste": (
                resultat.bse[variable]
            ),
            "odds_ratio_ajuste": np.exp(coefficient),
            "ic95_inf": np.exp(ic.loc[variable, 0]),
            "ic95_sup": np.exp(ic.loc[variable, 1]),
            "p_value": resultat.pvalues[variable]
        })

regression_logistique = pd.DataFrame(
    resultats_regression
)

print("\n=== SYNTHESE DES ODDS RATIOS AJUSTES ===")

print(
    regression_logistique.to_string(
        index=False,
        formatters={
            "coefficient": lambda x: f"{x:.4f}",
            "erreur_standard_robuste": lambda x: f"{x:.4f}",
            "odds_ratio_ajuste": lambda x: f"{x:.4f}",
            "ic95_inf": lambda x: f"{x:.4f}",
            "ic95_sup": lambda x: f"{x:.4f}",
            "p_value": lambda x: f"{x:.6e}"
        }
    )
)

regression_logistique.to_csv(
    RQ2_DIR / "regression_logistique.csv",
    sep=";",
    encoding="utf-8-sig",
    index=False
)
print("\n=== INDICATEURS D'AJUSTEMENT ===")

resultats_ajustement = []

for nom, resultat in modeles.items():

    resultats_ajustement.append({
        "modele": nom,
        "effectif": int(resultat.nobs),
        "log_likelihood": resultat.llf,
        "log_likelihood_null": resultat.llnull,
        "pseudo_r2_mcfadden": resultat.prsquared,
        "AIC": resultat.aic,
        "BIC": resultat.bic,
        "convergence": resultat.mle_retvals["converged"]
    })

ajustement_modeles = pd.DataFrame(
    resultats_ajustement
)

print(
    ajustement_modeles.round(4).to_string(index=False)
)

ajustement_modeles.to_csv(
    RQ2_DIR / "ajustement_modeles.csv",
    sep=";",
    encoding="utf-8-sig",
    index=False
)

from statsmodels.stats.multitest import multipletests

print("\n=== CORRECTION DE HOLM : MODELE M2 ===")

resultats_m2 = regression_logistique[
    regression_logistique["modele"] == "M2_complet"
].copy()

rejets, p_corrigees, _, _ = multipletests(
    resultats_m2["p_value"],
    alpha=0.05,
    method="holm"
)

resultats_m2["p_value_holm"] = p_corrigees
resultats_m2["significatif_holm"] = rejets

print(
    resultats_m2[[
        "variable",
        "odds_ratio_ajuste",
        "p_value",
        "p_value_holm",
        "significatif_holm"
    ]].to_string(index=False)
)

resultats_m2.to_csv(
    RQ2_DIR / "regression_m2_holm.csv",
    sep=";",
    encoding="utf-8-sig",
    index=False
)

print("\n=== DIAGNOSTIC DE LINEARITE DU LOGIT ===")

resultats_linearite = []

for nom, population, variables in configurations:

    X = population[variables].astype(float).copy()

    variables_quantitatives = [
        variable for variable in variables
        if variable in [
            "log_body_chars",
            "log_sibling_count"
        ]
    ]

    termes_quadratiques = []

    for variable in variables_quantitatives:

        # Centrage pour limiter la colinearite
        X[variable] = (
            X[variable] - X[variable].mean()
        )

        terme = f"{variable}_carre"

        X[terme] = X[variable] ** 2

        termes_quadratiques.append(terme)

    X = sm.add_constant(X)

    y = population["reutilise"].astype(int)

    groupes = population["proprietaire_reference"]

    resultat = sm.Logit(y, X).fit(
        disp=False,
        maxiter=200,
        cov_type="cluster",
        cov_kwds={
            "groups": groupes,
            "use_correction": True
        }
    )

    assert resultat.mle_retvals["converged"]

    for terme in termes_quadratiques:

        resultats_linearite.append({
            "modele": nom,
            "terme_quadratique": terme,
            "coefficient": resultat.params[terme],
            "p_value": resultat.pvalues[terme],
            "non_linearite_detectee": (
                resultat.pvalues[terme] < 0.05
            )
        })

diagnostic_linearite = pd.DataFrame(
    resultats_linearite
)

print(
    diagnostic_linearite.to_string(index=False)
)

diagnostic_linearite.to_csv(
    RQ2_DIR / "diagnostic_linearite.csv",
    sep=";",
    encoding="utf-8-sig",
    index=False
)