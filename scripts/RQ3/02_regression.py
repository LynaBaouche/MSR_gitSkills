"""
RQ3 — Étape 2 : régressions logistiques emboîtées.

Analyse de l'association entre la réutilisation, la licence,
la popularité, l'ancienneté et le statut d'agrégateur.

Les erreurs standard sont groupées par dépôt de référence.

Modèles :
    M1 : licence seule
    M2 : ajout de la popularité
    M3 : ajout de l'ancienneté
    M4 : ajout du statut d'agrégateur

Les analyses portent sur le dataset complet.
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from sklearn.metrics import roc_auc_score
from statsmodels.stats.outliers_influence import variance_inflation_factor

from rq3_commun import construire_table, RQ3_DIR, ORDRE_LICENCES


# 1. Chargement des données

print("Chargement du dataset complet...", flush=True)

t = construire_table()

colonnes = [
    "reutilise",
    "licence_cat",
    "log_etoiles",
    "anciennete_ans",
    "agregateur",
    "repo_full_name"
]

d = t[colonnes].dropna().copy()

del t

d["licence_cat"] = pd.Categorical(
    d["licence_cat"],
    categories=ORDRE_LICENCES
)

print(
    f"Cas complets : {len(d):,} contenus, "
    f"{d['repo_full_name'].nunique():,} dépôts de référence",
    flush=True
)


# 2. Définition des modèles

LIC = "C(licence_cat, Treatment(reference='Aucune'))"

MODELES = {
    "M1_licence":
        f"reutilise ~ {LIC}",

    "M2_popularite":
        f"reutilise ~ {LIC} + log_etoiles",

    "M3_anciennete":
        f"reutilise ~ {LIC} + log_etoiles + anciennete_ans",

    "M4_principal":
        f"reutilise ~ {LIC} + log_etoiles + anciennete_ans + agregateur"
}

groupes = pd.factorize(d["repo_full_name"])[0]


# 3. Ajustement des modèles

def ajuster(formule, donnees):

    modele = smf.logit(
        formule,
        data=donnees
    ).fit(
        disp=0,
        maxiter=200,
        cov_type="cluster",
        cov_kwds={"groups": groupes}
    )

    if not modele.mle_retvals.get("converged", False):
        raise RuntimeError(
            f"Le modèle n'a pas convergé : {formule}"
        )

    return modele


def nettoyer(nom):

    return (
        nom.replace(
            "C(licence_cat, Treatment(reference='Aucune'))[T.",
            "Licence: "
        )
        .replace("]", "")
    )


lignes_or = []
lignes_fit = []

for nom, formule in MODELES.items():

    print(f"\nAjustement de {nom}...", flush=True)

    m = ajuster(formule, d)

    ic = m.conf_int()

    predictions = m.predict()

    auc = roc_auc_score(
        d["reutilise"],
        predictions
    )

    print(
        f"\n=== {nom} === "
        f"pseudo-R2 McFadden={m.prsquared:.3f} "
        f"AIC={m.aic:.0f} "
        f"AUC={auc:.3f}"
    )

    for var in m.params.index:

        if var == "Intercept":
            continue

        orr = np.exp(m.params[var])
        lo = np.exp(ic.loc[var, 0])
        hi = np.exp(ic.loc[var, 1])
        p = m.pvalues[var]

        print(
            f"  {nettoyer(var):<38} "
            f"OR={orr:6.3f} "
            f"IC95=[{lo:6.3f}; {hi:6.3f}] "
            f"p={p:.2e}"
        )

        lignes_or.append({
            "Modele": nom,
            "Variable": nettoyer(var),
            "OR": orr,
            "IC95_bas": lo,
            "IC95_haut": hi,
            "p_value": p
        })

    lignes_fit.append({
        "Modele": nom,
        "n": int(m.nobs),
        "pseudo_R2_McFadden": m.prsquared,
        "AIC": m.aic,
        "BIC": m.bic,
        "AUC": auc
    })

    del m, predictions, ic


# 4. Export des résultats

pd.DataFrame(lignes_or).to_csv(
    RQ3_DIR / "rq3_regression_odds_ratios.csv",
    index=False
)

pd.DataFrame(lignes_fit).to_csv(
    RQ3_DIR / "rq3_regression_ajustement.csv",
    index=False
)


# 5. Contrôle de la multicolinéarité

print("\nCalcul des VIF...", flush=True)

X = pd.get_dummies(
    d[["licence_cat"]],
    drop_first=True,
    dtype=float
)

X = X.join(
    d[["log_etoiles", "anciennete_ans", "agregateur"]]
)

X["const"] = 1.0

matrice = X.to_numpy(dtype=float)

vif = pd.DataFrame({
    "Variable": X.columns[:-1],
    "VIF": [
        variance_inflation_factor(matrice, i)
        for i in range(X.shape[1] - 1)
    ]
})

print("\n=== VIF (modèle principal) ===")
print(vif.round(2).to_string(index=False))

vif.round(3).to_csv(
    RQ3_DIR / "rq3_vif.csv",
    index=False
)


# 6. Interprétation

print(
    "\nLecture : OR > 1 indique une association "
    "avec des chances de réutilisation plus élevées."
)

print(
    "Pour log_etoiles, l'OR correspond à une multiplication "
    "du nombre d'étoiles (+1) par e (~2,7)."
)

print(
    "Pour l'ancienneté, l'OR correspond à une année supplémentaire."
)

print(f"\nRésultats sauvegardés dans : {RQ3_DIR}")