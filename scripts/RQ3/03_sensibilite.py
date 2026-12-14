"""
RQ3 — Étape 3 : analyses de sensibilité du modèle principal.

S0  : Modèle principal, seuil agrégateur > 100
S1  : Seuil agrégateur > 50
S2  : Seuil agrégateur > 200
S3  : Exclusion des agrégateurs et recalcul de la diffusion
S4  : Réutilisation entre au moins deux dépôts
S5  : Dépôt de référence le plus ancien
S6  : Non-forks connus
S7  : Popularité mesurée par les forks
S8  : Erreurs standard non groupées
S9  : Seuil agrégateur > 500
S10 : Seuil agrégateur > 1000

Les analyses portent sur le dataset complet.
"""

import gc
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from rq3_commun import (
    construire_table,
    table_hors_agregateurs,
    table_non_forks_connus,
    RQ3_DIR,
    SEUIL_AGREGATEUR,
    ORDRE_LICENCES
)


LIC = "C(licence_cat, Treatment(reference='Aucune'))"


# 1. Fonction d'ajustement des modèles

def modele(
        t,
        y="reutilise",
        pop="log_etoiles",
        agreg=True,
        cluster=True
):

    colonne_pop = "forks" if pop == "log_forks" else pop

    colonnes = [
        y,
        "licence_cat",
        colonne_pop,
        "anciennete_ans",
        "repo_full_name"
    ]

    if agreg:
        colonnes.append("agregateur")

    d = t[colonnes].dropna().copy()

    if pop == "log_forks":
        d["log_forks"] = np.log1p(d["forks"])
        d = d.dropna(subset=["log_forks"])

    d["licence_cat"] = pd.Categorical(
        d["licence_cat"],
        categories=ORDRE_LICENCES
    )

    formule = (
        f"{y} ~ {LIC} + {pop} + anciennete_ans"
    )

    if agreg:
        formule += " + agregateur"

    options = {}

    if cluster:
        options = {
            "cov_type": "cluster",
            "cov_kwds": {
                "groups": pd.factorize(
                    d["repo_full_name"]
                )[0]
            }
        }

    m = smf.logit(
        formule,
        data=d
    ).fit(
        disp=0,
        maxiter=200,
        **options
    )

    if not m.mle_retvals.get("converged", False):
        raise RuntimeError(
            f"Le modèle n'a pas convergé : {formule}"
        )

    return m, d


# 2. Définition des scénarios

scenarios = {

    "S0 Principal (seuil 100)":
        lambda: modele(
            construire_table(seuil=SEUIL_AGREGATEUR)
        ),

    "S1 Seuil agrégateur 50":
        lambda: modele(
            construire_table(seuil=50)
        ),

    "S2 Seuil agrégateur 200":
        lambda: modele(
            construire_table(seuil=200)
        ),

    "S3 Hors agrégateurs (recalculé)":
        lambda: modele(
            table_hors_agregateurs(),
            agreg=False
        ),

    "S4 Réutilisation >= 2 dépôts":
        lambda: modele(
            construire_table(),
            y="reutilise_depots"
        ),

    "S5 Référence = dépôt le plus ancien":
        lambda: modele(
            construire_table(reference="plus_ancien")
        ),

    "S6 Non-forks connus":
        lambda: modele(
            table_non_forks_connus()
        ),

    "S7 Popularité = forks":
        lambda: modele(
            construire_table(),
            pop="log_forks"
        ),

    "S8 Erreurs non groupées":
        lambda: modele(
            construire_table(),
            cluster=False
        ),

    "S9 Seuil agrégateur 500":
        lambda: modele(
            construire_table(seuil=500)
        ),

    "S10 Seuil agrégateur 1000":
        lambda: modele(
            construire_table(seuil=1000)
        )
}


# 3. Exécution des analyses

lignes = []

for nom, fonction in scenarios.items():

    print(
        f"\nCalcul de {nom}...",
        flush=True
    )

    m, d = fonction()

    ic = m.conf_int()

    print(
        f"\n=== {nom} === "
        f"n={int(m.nobs)} "
        f"réutilisés={d[m.model.endog_names].mean():.1%} "
        f"pseudo-R2={m.prsquared:.3f}"
    )

    for var in m.params.index:

        if var == "Intercept":
            continue

        v = var.replace(
            f"{LIC}[T.",
            "Licence: "
        ).replace("]", "")

        orr = np.exp(m.params[var])
        lo = np.exp(ic.loc[var, 0])
        hi = np.exp(ic.loc[var, 1])
        p = m.pvalues[var]

        print(
            f"  {v:<26} "
            f"OR={orr:6.3f} "
            f"IC95=[{lo:6.3f}; {hi:6.3f}] "
            f"p={p:.3g}"
        )

        lignes.append({
            "Scenario": nom,
            "n": int(m.nobs),
            "Variable": v,
            "OR": orr,
            "IC95_bas": lo,
            "IC95_haut": hi,
            "p_value": p
        })

    # Libération de la mémoire avant le scénario suivant

    del m, d, ic

    gc.collect()


# 4. Sauvegarde des résultats

out_path = RQ3_DIR / "rq3_sensibilite.csv"

pd.DataFrame(lignes).to_csv(
    out_path,
    index=False
)

print(
    f"\nRésultats sauvegardés dans : {out_path}"
)