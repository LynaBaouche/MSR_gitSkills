import sys
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(str(Path(__file__).resolve().parents[1]))

from project_config import RESULTS_DIR, FIG_DIR

# Chemins
RQ2_DIR = RESULTS_DIR / "RQ2"
FIG_RQ2_DIR = FIG_DIR / "RQ2"

FIG_RQ2_DIR.mkdir(parents=True, exist_ok=True)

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

# Chargement des taux de reutilisation
taux_reutilisation = pd.read_csv(
    RQ2_DIR / "taux_reutilisation_caracteristiques.csv",
    sep=";",
    encoding="utf-8-sig"
)

# Configuration graphique commune
sns.set_theme(
    style="whitegrid",
    context="paper",
    font_scale=1.2
)

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False
})

# Couleurs communes aux graphiques
COULEURS = {
    "Non reutilises": "#64748B",
    "Reutilises": "#2563EB"
}

print("Population contenu :", df_contenu.shape)
print("Population composition :", df_composition.shape)
print("Tableau des taux :", taux_reutilisation.shape)
print("Dossier des figures :", FIG_RQ2_DIR)

# Figure 1 : distribution de la taille des contenus

df_taille = df_contenu.copy()

df_taille["groupe"] = df_taille["reutilise"].map({
    0: "Non reutilises",
    1: "Reutilises"
})

# Transformation logarithmique pour la visualisation
df_taille["taille_log"] = np.log10(
    1 + df_taille["body_chars"]
)

fig, ax = plt.subplots(figsize=(6, 4))

sns.boxplot(
    data=df_taille,
    x="groupe",
    y="taille_log",
    hue="groupe",
    order=["Non reutilises", "Reutilises"],
    palette=COULEURS,
    legend=False,
    width=0.5,
    showfliers=True,
    flierprops={
        "markersize": 2,
        "alpha": 0.3
    },
    ax=ax
)

ax.set_xlabel("Statut de reutilisation")
ax.set_ylabel("Taille du contenu (log10(1 + caracteres))")
ax.set_title("Distribution de la taille des skills")

ax.set_xticks(
    [0, 1],
    labels=[
        "Non reutilises\n(n = 10 609)",
        "Reutilises\n(n = 2 391)"
    ]
)

fig.tight_layout()

# Export PDF et PNG
for extension in ["pdf", "png"]:
    fig.savefig(
        FIG_RQ2_DIR / f"rq2_distribution_taille.{extension}",
        bbox_inches="tight"
    )

plt.close(fig)

print("Figure 1 generee : rq2_distribution_taille")

# Figure 2 : distribution du nombre de fichiers annexes

df_annexes = df_composition.copy()

df_annexes["groupe"] = df_annexes["reutilise"].map({
    0: "Non reutilises",
    1: "Reutilises"
})

categories = ["0", "1", "2-5", "6+"]

df_annexes["categorie_annexes"] = pd.cut(
    df_annexes["sibling_count"],
    bins=[-1, 0, 1, 5, np.inf],
    labels=categories
)

# Calcul des proportions par groupe
distribution_annexes = pd.crosstab(
    df_annexes["groupe"],
    df_annexes["categorie_annexes"],
    normalize="index"
) * 100

distribution_annexes = distribution_annexes.reindex(
    index=["Non reutilises", "Reutilises"],
    columns=categories,
    fill_value=0
)

print("\n=== DISTRIBUTION DES FICHIERS ANNEXES (%) ===")
print(distribution_annexes.round(2))

# Construction du graphique
fig, ax = plt.subplots(figsize=(7, 4))

distribution_annexes.plot(
    kind="barh",
    stacked=True,
    color=["#64748B", "#93C5FD", "#3B82F6", "#1E3A8A"],
    width=0.5,
    ax=ax
)

# Affichage des pourcentages
for conteneur in ax.containers:

    labels = [
        f"{valeur:.1f}%" if valeur >= 5 else ""
        for valeur in conteneur.datavalues
    ]

    ax.bar_label(
        conteneur,
        labels=labels,
        label_type="center",
        fontsize=9,
        color="white" if conteneur != ax.containers[1] else "black"
    )

ax.set_xlim(0, 100)
ax.set_xlabel("Proportion de skills (%)")
ax.set_ylabel("")
ax.set_title("Distribution du nombre de fichiers annexes")

ax.set_yticks(
    [0, 1],
    labels=[
        "Non reutilises\n(n = 9 060)",
        "Reutilises\n(n = 2 175)"
    ]
)

ax.invert_yaxis()

ax.legend(
    title="Nombre de fichiers annexes",
    loc="upper center",
    bbox_to_anchor=(0.5, -0.18),
    ncol=4,
    frameon=False
)

fig.tight_layout()

# Export PDF et PNG
for extension in ["pdf", "png"]:
    fig.savefig(
        FIG_RQ2_DIR / f"rq2_distribution_annexes.{extension}",
        bbox_inches="tight"
    )

plt.close(fig)

print("Figure 2 generee : rq2_distribution_annexes")

# Figure 3 : taux de reutilisation selon les caracteristiques binaires

ordre_variables = [
    "frontmatter_valid",
    "has_scripts",
    "has_references"
]

table_taux = taux_reutilisation.pivot(
    index="variable",
    columns="modalite",
    values="taux_reutilisation_pct"
).reindex(ordre_variables)

fig, ax = plt.subplots(figsize=(7, 4.5))

table_taux.plot(
    kind="bar",
    color=["#64748B", "#2563EB"],
    width=0.65,
    rot=0,
    ax=ax
)

# Affichage des taux au-dessus des barres
for conteneur in ax.containers:

    ax.bar_label(
        conteneur,
        fmt="%.2f%%",
        padding=4,
        fontsize=9
    )

ax.set_xticks(
    [0, 1, 2],
    labels=[
        "Validité YAML\n(n = 13 000)",
        "Scripts\n(n = 11 235)",
        "Références\n(n = 11 235)"
    ]
)

ax.set_xlabel("")
ax.set_ylabel("Taux de réutilisation (%)")
ax.set_title("Réutilisation selon les caractéristiques des skills")

ax.set_ylim(0, 25)

ax.legend(
    ["Non valide / Absent", "Valide / Présent"],
    loc="upper center",
    bbox_to_anchor=(0.5, -0.15),
    ncol=2,
    frameon=False
)

fig.tight_layout()

# Export PDF et PNG
for extension in ["pdf", "png"]:
    fig.savefig(
        FIG_RQ2_DIR / f"rq2_taux_reutilisation.{extension}",
        bbox_inches="tight"
    )

plt.close(fig)

print("Figure 3 generee : rq2_taux_reutilisation")