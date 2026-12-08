"""
RQ3 — Étape 2 : régressions logistiques emboîtées.

reutilise ~ licence + log(étoiles+1) + ancienneté + agrégateur

Les contenus d'un même dépôt de référence ne sont pas indépendants : erreurs standard
robustes groupées (cluster) par dépôt de référence.

Modèles :
  M1 licence seule
  M2 + popularité
  M3 + ancienneté (contrôle)
  M4 + agrégateur (modèle principal)

Remarque : les 11 agrégateurs sont très hétérogènes (taux de réutilisation de 0 % à 99 %)
et regroupent environ 2 000 contenus. Avec des erreurs groupées, ils pèsent comme 11
observations : l'effet "agrégateur" est donc estimé avec une grande incertitude. Le modèle
sur le sous-échantillon hors agrégateurs est dans 03_sensibilite.py.

Sorties : rq3_regression_odds_ratios.csv, rq3_regression_ajustement.csv
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score

from rq3_commun import construire_table, RQ3_DIR

t = construire_table()
d = t.dropna(subset=["licence_cat", "log_etoiles", "anciennete_ans"]).copy()
print(f"Cas complets : {len(d)} contenus, {d['repo_full_name'].nunique()} dépôts de référence")

LIC = "C(licence_cat, Treatment(reference='Aucune'))"
MODELES = {
    "M1_licence": f"reutilise ~ {LIC}",
    "M2_popularite": f"reutilise ~ {LIC} + log_etoiles",
    "M3_anciennete": f"reutilise ~ {LIC} + log_etoiles + anciennete_ans",
    "M4_principal": f"reutilise ~ {LIC} + log_etoiles + anciennete_ans + agregateur",
}


def ajuster(formule, donnees):
    m = smf.logit(formule, data=donnees).fit(
        disp=0, maxiter=200, cov_type="cluster",
        cov_kwds={"groups": pd.factorize(donnees["repo_full_name"])[0]})
    return m


def nettoyer(nom):
    return (nom.replace("C(licence_cat, Treatment(reference='Aucune'))[T.", "Licence: ")
               .replace("]", ""))


lignes_or, lignes_fit = [], []
for nom, f in MODELES.items():
    m = ajuster(f, d)
    ic = m.conf_int()
    print(f"\n=== {nom} ===  pseudo-R2 McFadden={m.prsquared:.3f}  AIC={m.aic:.0f}  "
          f"AUC={roc_auc_score(d['reutilise'], m.predict(d)):.3f}")
    for var in m.params.index:
        if var == "Intercept":
            continue
        orr, lo, hi, p = np.exp(m.params[var]), np.exp(ic.loc[var, 0]), np.exp(ic.loc[var, 1]), m.pvalues[var]
        print(f"  {nettoyer(var):<38} OR={orr:6.3f}  IC95=[{lo:6.3f}; {hi:6.3f}]  p={p:.2e}")
        lignes_or.append({"Modele": nom, "Variable": nettoyer(var), "OR": orr, "IC95_bas": lo,
                          "IC95_haut": hi, "p_value": p})
    lignes_fit.append({"Modele": nom, "n": int(m.nobs), "pseudo_R2_McFadden": m.prsquared,
                       "AIC": m.aic, "BIC": m.bic,
                       "AUC": roc_auc_score(d["reutilise"], m.predict(d))})

pd.DataFrame(lignes_or).round(4).to_csv(RQ3_DIR / "rq3_regression_odds_ratios.csv", index=False)
pd.DataFrame(lignes_fit).round(4).to_csv(RQ3_DIR / "rq3_regression_ajustement.csv", index=False)

# Multicolinéarité du modèle principal (VIF)
from statsmodels.stats.outliers_influence import variance_inflation_factor  # noqa: E402
X = pd.get_dummies(d[["licence_cat"]], drop_first=True, dtype=float)
X = X.join(d[["log_etoiles", "anciennete_ans", "agregateur"]]).assign(const=1.0)
vif = pd.DataFrame({"Variable": X.columns,
                    "VIF": [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]})
vif = vif[vif["Variable"] != "const"]
print("\n=== VIF (modèle principal) ===")
print(vif.round(2).to_string(index=False))
vif.round(3).to_csv(RQ3_DIR / "rq3_vif.csv", index=False)

print("\nLecture : OR > 1 = chances de réutilisation plus élevées ; pour log_etoiles, l'OR "
      "correspond à une multiplication des étoiles (+1) par e (~2,7) ; pour l'ancienneté, à +1 an.")
print(f"Résultats sauvegardés dans : {RQ3_DIR}")
