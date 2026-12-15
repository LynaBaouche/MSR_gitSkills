"""
RQ3 — Étape 4 : figures (à lancer après 01, 02 et 03).

  figures/rq3_taux_licence_etoiles.(pdf|png)  taux de réutilisation (IC95 Wilson)
                                               par licence et par tranche d'étoiles
  figures/rq3_forest_sensibilite.(pdf|png)    odds ratios (IC95) des variables de la RQ3
                                               dans chaque scénario de sensibilité
"""
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

from rq3_commun import RQ3_DIR, FIG_DIR

BLEU = "#1f4e78"
GRIS = "#8c8c8c"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

# --- Figure 1 : taux de réutilisation par licence et par tranche d'étoiles ---
lic = pd.read_csv(RQ3_DIR / "rq3_taux_par_licence.csv")
eto = pd.read_csv(RQ3_DIR / "rq3_taux_par_etoiles.csv")
agg = pd.read_csv(RQ3_DIR / "rq3_taux_par_agregateur.csv")

taux_global = agg["reutilises"].sum() / agg["n"].sum() * 100

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, df, col, titre in [(axes[0], lic, "licence_cat", "Licence du dépôt de référence"),
                           (axes[1], eto, "tranche_etoiles", "Étoiles du dépôt de référence")]:
    x = range(len(df))
    err = [df["taux_pct"] - df["ic95_bas"], df["ic95_haut"] - df["taux_pct"]]
    ax.bar(x, df["taux_pct"], width=0.6, color=BLEU, yerr=err, capsize=3,
           error_kw={"elinewidth": 1, "ecolor": "#333333"})
    ax.axhline(taux_global, color=GRIS, linestyle="--", linewidth=1)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{c}\n(n={n})" for c, n in zip(df[col].astype(str), df["n"])], fontsize=8.5)
    ax.set_title(titre, fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(df["taux_pct"]):
        ax.text(i, 1, f"{v:.1f} %", ha="center", va="bottom", color="white", fontsize=8.5)
axes[0].set_ylabel("Contenus réutilisés (%)")
axes[1].text(len(eto) - 0.5, taux_global + 0.6, f"moyenne {taux_global:.1f} %",
             ha="right", color=GRIS, fontsize=8)
fig.tight_layout()
fig.savefig(FIG_DIR / "rq3_taux_licence_etoiles.pdf")
fig.savefig(FIG_DIR / "rq3_taux_licence_etoiles.png", dpi=300)

# --- Figure 2 : forest plot des OR selon les scénarios de sensibilité ---
sens = pd.read_csv(RQ3_DIR / "rq3_sensibilite.csv")
sens["Variable"] = sens["Variable"].replace({"log_forks": "log_etoiles"})
variables = [
    ("Licence: Permissive",
     "Licence permissive\n(réf. : aucune)"),

    ("Licence: Copyleft",
     "Licence copyleft\n(réf. : aucune)"),

    ("log_etoiles",
     "Popularité\nlog(étoiles+1) ou log(forks+1)"),

    ("anciennete_ans",
     "Ancienneté\n(+1 an)"),

    ("agregateur",
     "Dépôt agrégateur")
]
scen = list(dict.fromkeys(sens["Scenario"]))

fig, axes = plt.subplots(
    1, len(variables), figsize=(14, 5.4), sharey=True
)
for ax, (var, titre) in zip(axes, variables):
    d = sens[sens["Variable"] == var].set_index("Scenario").reindex(scen)
    y = list(range(len(scen)))[::-1]
    ax.axvline(1, color=GRIS, linewidth=1)
    ax.errorbar(d["OR"], y, xerr=[d["OR"] - d["IC95_bas"], d["IC95_haut"] - d["OR"]],
                fmt="o", color=BLEU, ecolor=BLEU, elinewidth=1.5, markersize=5, capsize=0)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator({
                                                "anciennete_ans": [0.9, 1, 1.1],
                                                "agregateur": [0.8, 1, 1.5, 2, 3]
                                            }.get(var, [0.25, 0.5, 1, 2, 4]
    if var.startswith("Licence")
    else [0.6, 0.8, 1, 1.2, 1.4])))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.set_title(titre, fontsize=9.5)
    ax.grid(axis="x", alpha=0.3)
    ax.set_xlabel("Odds ratio (IC 95 %)", fontsize=8.5)
axes[0].set_yticks(list(range(len(scen)))[::-1])
axes[0].set_yticklabels(scen, fontsize=8.5)
fig.tight_layout()
fig.savefig(FIG_DIR / "rq3_forest_sensibilite.pdf")
fig.savefig(FIG_DIR / "rq3_forest_sensibilite.png", dpi=300)
print(f"Figures sauvegardées dans : {FIG_DIR}")
