"""
RQ3 — Étape 1 : description des données et tests bivariés.

Sorties (scripts/resultats/RQ3/) :
  - rq3_table_analyse.csv           table d'analyse (1 ligne par contenu distinct)
  - rq3_donnees_manquantes.csv      effectifs exclus par variable
  - rq3_taux_par_licence.csv        taux de réutilisation par catégorie de licence
  - rq3_taux_par_etoiles.csv        taux de réutilisation par tranche d'étoiles
  - rq3_taux_par_agregateur.csv     taux selon que le dépôt de référence est un agrégateur
  - rq3_tests_bivaries.csv          Chi-2 / V de Cramér, Mann-Whitney / delta de Cliff
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu
from statsmodels.stats.proportion import proportion_confint

from rq3_commun import construire_table, RQ3_DIR, ORDRE_LICENCES, LABELS_ETOILES

print("Chargement du dataset complet...", flush=True)

t = construire_table()

print(f"Chargement terminé : {len(t):,} contenus", flush=True)

colonnes_export = [
    c for c in t.columns if c != "discovered_at"
]

t.to_csv(
    RQ3_DIR / "rq3_table_analyse.csv",
    columns=colonnes_export,
    index=False,
    chunksize=50000
)

print("=== 0. TABLE D'ANALYSE ===")
print(f"Contenus distincts : {len(t)}")
print(f"Réutilisés (>= 2 propriétaires) : {t['reutilise'].sum()} ({t['reutilise'].mean():.2%})")

manq = pd.DataFrame({
    "Variable": ["licence", "etoiles", "anciennete (manquante)", "anciennete (incoherente)", "statut fork inconnu"],
    "Nb_contenus": [
        t["licence_cat"].isna().sum(),
        t["stars"].isna().sum(),
        t["created_at"].isna().sum(),
        (t["anciennete_ans"].isna() & t["created_at"].notna()).sum(),
        t["fork_inconnu"].sum(),
    ],
})
nb_complets = t[
    ["licence_cat", "log_etoiles", "anciennete_ans"]
].notna().all(axis=1).sum()
print(manq.to_string(index=False))
print(f"Cas complets pour la régression : {nb_complets}")
manq.to_csv(RQ3_DIR / "rq3_donnees_manquantes.csv", index=False)


def taux_par(groupe, ordre=None):
    g = t.groupby(groupe, observed=True)["reutilise"].agg(n="size", reutilises="sum").reset_index()
    g["taux_pct"] = g["reutilises"] / g["n"] * 100
    ic = g.apply(lambda r: proportion_confint(r["reutilises"], r["n"], method="wilson"), axis=1)
    g["ic95_bas"] = [x[0] * 100 for x in ic]
    g["ic95_haut"] = [x[1] * 100 for x in ic]
    if ordre is not None:
        g[groupe] = pd.Categorical(g[groupe], ordre, ordered=True)
        g = g.sort_values(groupe)
    return g.round(2)


print("\n=== 1. TAUX DE RÉUTILISATION PAR CATÉGORIE DE LICENCE ===")
lic = taux_par("licence_cat", ORDRE_LICENCES)
print(lic.to_string(index=False))
lic.to_csv(RQ3_DIR / "rq3_taux_par_licence.csv", index=False)

print("\n=== 2. TAUX DE RÉUTILISATION PAR TRANCHE D'ÉTOILES ===")
eto = taux_par("tranche_etoiles", LABELS_ETOILES)
print(eto.to_string(index=False))
eto.to_csv(RQ3_DIR / "rq3_taux_par_etoiles.csv", index=False)

print("\n=== 3. TAUX SELON LE STATUT D'AGRÉGATEUR DU DÉPÔT DE RÉFÉRENCE ===")
agg = taux_par("agregateur")
print(agg.to_string(index=False))
agg.to_csv(RQ3_DIR / "rq3_taux_par_agregateur.csv", index=False)

print("\n=== 4. TESTS BIVARIÉS ===")
lignes = []


def chi2_cramer(var):
    d = t[[var, "reutilise"]].dropna(subset=[var])
    ct = pd.crosstab(d[var], d["reutilise"])
    chi2, p, ddl, _ = chi2_contingency(ct)
    v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
    return chi2, ddl, p, v, len(d)


for var, nom in [("licence_cat", "Licence (4 catégories)"),
                 ("a_une_licence", "Licence présente vs absente"),
                 ("agregateur", "Dépôt de référence agrégateur")]:
    chi2, ddl, p, v, n = chi2_cramer(var)
    print(f"{nom:<32} Chi2={chi2:8.2f} ddl={ddl} p={p:.2e} V de Cramér={v:.3f} (n={n})")
    lignes.append({"Test": "Chi-2", "Variable": nom, "Statistique": round(chi2, 2), "ddl": ddl,
                   "p_value": p, "Taille_effet": round(v, 4), "Mesure_effet": "V de Cramér", "n": n})


def mann_whitney_cliff(var):
    d = t[[var, "reutilise"]].dropna(subset=[var])
    x = d.loc[d["reutilise"] == 1, var]
    y = d.loc[d["reutilise"] == 0, var]
    u, p = mannwhitneyu(x, y, alternative="two-sided")
    cliff = 2 * u / (len(x) * len(y)) - 1     # delta de Cliff à partir de U
    return u, p, cliff, x.median(), y.median(), len(d)


for var, nom in [("stars", "Étoiles"), ("anciennete_ans", "Ancienneté (années)")]:
    u, p, cliff, mx, my, n = mann_whitney_cliff(var)
    print(f"{nom:<32} U={u:.0f} p={p:.2e} delta de Cliff={cliff:+.3f} "
          f"(médiane réutilisés={mx:.2f}, non réutilisés={my:.2f}, n={n})")
    lignes.append({"Test": "Mann-Whitney", "Variable": nom, "Statistique": u, "ddl": np.nan,
                   "p_value": p, "Taille_effet": round(cliff, 4), "Mesure_effet": "Delta de Cliff",
                   "n": n, "Mediane_reutilises": mx, "Mediane_non_reutilises": my})

pd.DataFrame(lignes).to_csv(RQ3_DIR / "rq3_tests_bivaries.csv", index=False)
print("\nInterprétation des tailles d'effet : V de Cramér < 0,1 négligeable, 0,1-0,3 faible ; "
      "|delta de Cliff| < 0,147 négligeable, < 0,33 faible, < 0,474 moyen, sinon fort.")
print(f"Résultats sauvegardés dans : {RQ3_DIR}")
