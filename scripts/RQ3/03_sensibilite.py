"""
RQ3 — Étape 3 : analyses de sensibilité du modèle principal (M4).

  S0  Modèle principal (seuil agrégateur > 100, erreurs groupées par dépôt)
  S1  Seuil agrégateur > 50
  S2  Seuil agrégateur > 200
  S3  Hors agrégateurs : occurrences des agrégateurs retirées, diffusion recalculée
  S4  Définition alternative : réutilisé = présent dans >= 2 dépôts (au lieu de 2 propriétaires)
  S5  Dépôt de référence = dépôt le plus ancien parmi les copies (au lieu du représentant)
  S6  Sans les dépôts au statut de fork inconnu
  S7  Popularité mesurée par les forks au lieu des étoiles
  S8  Modèle principal avec erreurs standard classiques (non groupées)

Sortie : rq3_sensibilite.csv (OR et IC95 de chaque variable dans chaque scénario)
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from rq3_commun import (
    charger_occurrences,
    construire_table,
    table_hors_agregateurs,
    table_non_forks_connus,
    RQ3_DIR,
    SEUIL_AGREGATEUR
)

LIC = "C(licence_cat, Treatment(reference='Aucune'))"
occ = charger_occurrences()


def modele(t, y="reutilise", pop="log_etoiles", agreg=True, cluster=True):
    t = t.copy()
    t["log_forks"] = np.log1p(t["forks"])
    d = t.dropna(subset=["licence_cat", pop, "anciennete_ans"])
    f = f"{y} ~ {LIC} + {pop} + anciennete_ans" + (" + agregateur" if agreg else "")
    kw = dict(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["repo_full_name"])[0]}) if cluster else {}
    return smf.logit(f, data=d).fit(disp=0, maxiter=200, **kw), d


principal = construire_table(occ)
scenarios = {
    "S0 Principal (seuil 100)": lambda: modele(principal),
    "S1 Seuil agrégateur 50": lambda: modele(construire_table(occ, seuil=50)),
    "S2 Seuil agrégateur 200": lambda: modele(construire_table(occ, seuil=200)),
    "S3 Hors agrégateurs (recalculé)": lambda: modele(table_hors_agregateurs(occ), agreg=False),
    "S4 Réutilisation >= 2 dépôts": lambda: modele(principal, y="reutilise_depots"),
    "S5 Référence = dépôt le plus ancien": lambda: modele(construire_table(occ, reference="plus_ancien")),
    "S6 Non-forks connus": lambda: modele(table_non_forks_connus(occ)),
    "S7 Popularité = forks": lambda: modele(principal, pop="log_forks"),
    "S8 Erreurs non groupées": lambda: modele(principal, cluster=False),
}

lignes = []
for nom, fn in scenarios.items():
    m, d = fn()
    ic = m.conf_int()
    print(f"\n=== {nom} === n={int(m.nobs)}  réutilisés={d[m.model.endog_names].mean():.1%}  "
          f"pseudo-R2={m.prsquared:.3f}")
    for var in m.params.index:
        if var == "Intercept":
            continue
        v = var.replace(f"{LIC}[T.", "Licence: ").replace("]", "")
        orr, lo, hi, p = np.exp(m.params[var]), np.exp(ic.loc[var, 0]), np.exp(ic.loc[var, 1]), m.pvalues[var]
        print(f"  {v:<26} OR={orr:6.3f}  IC95=[{lo:6.3f}; {hi:6.3f}]  p={p:.3g}")
        lignes.append({"Scenario": nom, "n": int(m.nobs), "Variable": v, "OR": orr,
                       "IC95_bas": lo, "IC95_haut": hi, "p_value": p})

pd.DataFrame(lignes).round(4).to_csv(RQ3_DIR / "rq3_sensibilite.csv", index=False)
print(f"\nRésultats sauvegardés dans : {RQ3_DIR / 'rq3_sensibilite.csv'}")
