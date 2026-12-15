import sys
import sqlite3
import time

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.special import expit
from scipy.stats import norm
from matplotlib.ticker import PercentFormatter

sys.path.append(
    str(Path(__file__).resolve().parents[1])
)

from project_config import (
    FULL_CLEAN_DB_PATH,
    RESULTS_DIR,
    FIGURES_DIR
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

debut_total = time.perf_counter()

RQ2_DIR = RESULTS_DIR / "RQ2"
FIG_RQ2_DIR = FIGURES_DIR / "RQ2"

FIG_RQ2_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODELE = "M2_complet"

ALPHA = 0.05

Z_CRITIQUE = norm.ppf(
    1 - ALPHA / 2
)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300
})

print(
    "=== VISUALISATIONS MULTIVARIEES RQ2 ==="
)


def verifier(condition, message):

    if not condition:
        raise ValueError(message)

    print(message + " : OK")


def lire_csv(nom):

    chemin = RQ2_DIR / nom

    verifier(
        chemin.exists(),
        "Presence de " + nom
    )

    return pd.read_csv(
        chemin,
        sep=";",
        encoding="utf-8-sig"
    )


def exporter(df, nom):

    chemin = RQ2_DIR / nom

    df.to_csv(
        chemin,
        sep=";",
        encoding="utf-8-sig",
        index=False
    )

    verifier(
        chemin.exists()
        and chemin.stat().st_size > 0,
        "Export " + nom
    )


# ============================================================
# 2. CHARGEMENT DES RESULTATS DU MODELE
# ============================================================

coefficients = lire_csv(
    "regression_quadratique.csv"
)

centres = lire_csv(
    "centres_modeles_quadratiques.csv"
)

covariances = lire_csv(
    "covariances_modeles_quadratiques.csv"
)

coefficients = coefficients.loc[
    coefficients["modele"] == MODELE
].copy()

centres = centres.loc[
    centres["modele"] == MODELE
].copy()

covariances = covariances.loc[
    covariances["modele"] == MODELE
].copy()

termes = coefficients["terme"].tolist()

beta = coefficients[
    "coefficient"
].to_numpy(dtype=float)

verifier(
    len(beta) == 8,
    "Nombre de coefficients M2 quadratique"
)

verifier(
    len(set(termes)) == 8,
    "Unicite des coefficients"
)

verifier(
    np.isfinite(beta).all(),
    "Validite des coefficients"
)

termes_attendus = {
    "const",
    "log_body_chars",
    "frontmatter_valid",
    "has_scripts",
    "has_references",
    "log_sibling_count",
    "log_body_chars_carre",
    "log_sibling_count_carre"
}

verifier(
    set(termes) == termes_attendus,
    "Conservation des termes du modele"
)

effectif_modele = int(
    coefficients["effectif"].iloc[0]
)

print(
    "Effectif du modele :",
    effectif_modele
)


# ============================================================
# 3. RECONSTRUCTION DE LA COVARIANCE ROBUSTE
# ============================================================

covariance = covariances.pivot(
    index="terme_ligne",
    columns="terme_colonne",
    values="covariance"
)

covariance = covariance.reindex(
    index=termes,
    columns=termes
).to_numpy(dtype=float)

verifier(
    covariance.shape == (8, 8),
    "Dimensions de la covariance"
)

verifier(
    np.isfinite(covariance).all(),
    "Validite de la covariance"
)

verifier(
    np.allclose(
        covariance,
        covariance.T
    ),
    "Symetrie de la covariance"
)

verifier(
    np.allclose(
        np.sqrt(np.diag(covariance)),
        coefficients[
            "erreur_standard_robuste"
        ].to_numpy()
    ),
    "Concordance des erreurs standards"
)

verifier(
    np.linalg.eigvalsh(
        covariance
    ).min() >= -1e-10,
    "Validite numerique de la covariance"
)


# ============================================================
# 4. CENTRES ET QUANTILES
# ============================================================

centres = centres.set_index(
    "variable"
)

centre_taille = float(
    centres.loc[
        "log_body_chars",
        "centre"
    ]
)

centre_annexes = float(
    centres.loc[
        "log_sibling_count",
        "centre"
    ]
)

taille_mediane = int(
    round(
        np.expm1(
            centres.loc[
                "log_body_chars",
                "mediane"
            ]
        )
    )
)

taille_p1 = int(
    np.ceil(
        np.expm1(
            centres.loc[
                "log_body_chars",
                "P1"
            ]
        )
    )
)

taille_p99 = int(
    np.floor(
        np.expm1(
            centres.loc[
                "log_body_chars",
                "P99"
            ]
        )
    )
)

annexes_p99 = int(
    np.floor(
        np.expm1(
            centres.loc[
                "log_sibling_count",
                "P99"
            ]
        ) + 1e-8
    )
)

print("\n=== CENTRES ET PLAGES ===")

print("Centre taille :", centre_taille)
print("Centre annexes :", centre_annexes)
print("Taille mediane :", taille_mediane)
print("Taille P1 :", taille_p1)
print("Taille P99 :", taille_p99)
print("Annexes P99 :", annexes_p99)


# ============================================================
# 5. CONNEXION A LA BASE COMPLETE
# ============================================================

conn = sqlite3.connect(
    FULL_CLEAN_DB_PATH.as_uri() + "?mode=ro",
    uri=True
)

conn.execute(
    "PRAGMA cache_size = -32768"
)

conn.execute(
    "PRAGMA temp_store = FILE"
)

condition_composition = """
    composition_complete = 1
    AND has_scripts IS NOT NULL
    AND has_references IS NOT NULL
    AND sibling_count IS NOT NULL
    AND reutilise IS NOT NULL
"""

n = conn.execute(f"""
    SELECT COUNT(*)
    FROM skills
    WHERE {condition_composition}
""").fetchone()[0]

verifier(
    n == effectif_modele,
    "Concordance avec la population du modele"
)


# ============================================================
# 6. CONSTRUCTION DES PROFILS
# ============================================================

def construire_profil(
    taille,
    annexes,
    yaml=1,
    scripts=0,
    references=0
):

    taille = np.asarray(
        taille,
        dtype=float
    )

    annexes = np.asarray(
        annexes,
        dtype=float
    )

    taille, annexes = np.broadcast_arrays(
        taille,
        annexes
    )

    taille = taille.reshape(-1)
    annexes = annexes.reshape(-1)

    if np.any(taille < 0):
        raise ValueError("Taille negative.")

    if np.any(annexes < 0):
        raise ValueError("Annexes negatives.")

    z_taille = (
        np.log1p(taille)
        - centre_taille
    )

    z_annexes = (
        np.log1p(annexes)
        - centre_annexes
    )

    valeurs = {
        "const":
            np.ones(len(taille)),

        "log_body_chars":
            z_taille,

        "frontmatter_valid":
            np.full(len(taille), yaml),

        "has_scripts":
            np.full(len(taille), scripts),

        "has_references":
            np.full(len(taille), references),

        "log_sibling_count":
            z_annexes,

        "log_body_chars_carre":
            z_taille ** 2,

        "log_sibling_count_carre":
            z_annexes ** 2
    }

    Z = np.column_stack([
        valeurs[terme]
        for terme in termes
    ])

    return Z


# ============================================================
# 7. PROBABILITES ET INTERVALLES DE CONFIANCE
# ============================================================

def calculer_probabilites(Z):

    eta = Z @ beta

    variances = np.einsum(
        "ij,jk,ik->i",
        Z,
        covariance,
        Z
    )

    verifier(
        np.all(variances >= -1e-10),
        "Validite des variances predites"
    )

    erreurs = np.sqrt(
        np.maximum(variances, 0)
    )

    probabilites = expit(eta)

    ic_inf = expit(
        eta - Z_CRITIQUE * erreurs
    )

    ic_sup = expit(
        eta + Z_CRITIQUE * erreurs
    )

    verifier(
        np.all(
            (ic_inf >= 0)
            & (ic_inf <= probabilites)
            & (probabilites <= ic_sup)
            & (ic_sup <= 1)
        ),
        "Coherence des intervalles de confiance"
    )

    return probabilites, ic_inf, ic_sup


# ============================================================
# 8. SUPPORT EMPIRIQUE DE LA TAILLE
# ============================================================

print("\n=== SUPPORT EMPIRIQUE : TAILLE ===")

support_taille = pd.read_sql_query(f"""
    SELECT
        body_chars,
        COUNT(*) AS effectif,
        SUM(reutilise) AS reutilises

    FROM skills

    WHERE {condition_composition}

        AND frontmatter_valid = 1
        AND has_scripts = 0
        AND has_references = 0
        AND sibling_count = 0

        AND body_chars BETWEEN
            {taille_p1} AND {taille_p99}

    GROUP BY body_chars

    ORDER BY body_chars
""", conn)

verifier(
    len(support_taille) > 0,
    "Existence du profil de taille"
)

print(
    "Nombre de contenus du profil :",
    int(support_taille["effectif"].sum())
)

# Regroupement en 20 intervalles logarithmiques
# pour visualiser le support empirique.

bornes = np.expm1(
    np.linspace(
        np.log1p(taille_p1),
        np.log1p(taille_p99),
        21
    )
)

bornes[0] = taille_p1
bornes[-1] = taille_p99

support_taille["intervalle"] = pd.cut(
    support_taille["body_chars"],
    bins=bornes,
    include_lowest=True
)

support_taille["taille_ponderee"] = (
    support_taille["body_chars"]
    * support_taille["effectif"]
)

support_taille_groupes = (
    support_taille
    .groupby(
        "intervalle",
        observed=True
    )
    .agg(
        effectif=("effectif", "sum"),
        reutilises=("reutilises", "sum"),
        taille_ponderee=(
            "taille_ponderee",
            "sum"
        )
    )
    .reset_index()
)

support_taille_groupes["taille_moyenne"] = (
    support_taille_groupes["taille_ponderee"]
    / support_taille_groupes["effectif"]
)

support_taille_groupes["taux_observe"] = (
    support_taille_groupes["reutilises"]
    / support_taille_groupes["effectif"]
)

verifier(
    support_taille_groupes["effectif"].sum()
    == support_taille["effectif"].sum(),
    "Conservation du support de taille"
)

print(
    support_taille_groupes[[
        "intervalle",
        "effectif",
        "reutilises",
        "taux_observe"
    ]].round(4).to_string(index=False)
)


# ============================================================
# 9. COURBE DE LA TAILLE
# ============================================================

tailles = np.unique(
    np.round(
        np.expm1(
            np.linspace(
                np.log1p(taille_p1),
                np.log1p(taille_p99),
                300
            )
        )
    ).astype(int)
)

Z_taille = construire_profil(
    taille=tailles,
    annexes=0,
    yaml=1,
    scripts=0,
    references=0
)

p, inf, sup = calculer_probabilites(
    Z_taille
)

courbe_taille = pd.DataFrame({
    "body_chars": tailles,
    "probabilite": p,
    "ic95_inf": inf,
    "ic95_sup": sup
})

exporter(
    courbe_taille,
    "courbe_multivariee_taille.csv"
)

exporter(
    support_taille_groupes,
    "support_empirique_taille.csv"
)


# ============================================================
# 10. SUPPORT EMPIRIQUE DES ANNEXES
# ============================================================

print("\n=== SUPPORT EMPIRIQUE : ANNEXES ===")

# Pour les annexes, nous fixons la taille
# a sa mediane dans le modele.
#
# Pour examiner le support empirique,
# nous retenons les tailles situees a
# +/- 10 % autour de cette mediane.

taille_inf = int(
    np.floor(taille_mediane * 0.90)
)

taille_sup = int(
    np.ceil(taille_mediane * 1.10)
)

support_annexes = pd.read_sql_query(f"""
    SELECT
        sibling_count,
        COUNT(*) AS effectif,
        SUM(reutilise) AS reutilises

    FROM skills

    WHERE {condition_composition}

        AND frontmatter_valid = 1
        AND has_scripts = 0
        AND has_references = 0

        AND body_chars BETWEEN
            {taille_inf} AND {taille_sup}

        AND sibling_count BETWEEN
            0 AND {annexes_p99}

    GROUP BY sibling_count

    ORDER BY sibling_count
""", conn)

verifier(
    len(support_annexes) > 0,
    "Existence du profil des annexes"
)

support_annexes["taux_observe"] = (
    support_annexes["reutilises"]
    / support_annexes["effectif"]
)

print(
    "Intervalle de taille :",
    taille_inf,
    "-",
    taille_sup
)

print(
    support_annexes.round(4)
    .to_string(index=False)
)

conn.close()


# ============================================================
# 11. COURBE DES ANNEXES
# ============================================================

annexes = np.arange(
    0,
    annexes_p99 + 1
)

Z_annexes = construire_profil(
    taille=taille_mediane,
    annexes=annexes,
    yaml=1,
    scripts=0,
    references=0
)

p, inf, sup = calculer_probabilites(
    Z_annexes
)

courbe_annexes = pd.DataFrame({
    "sibling_count": annexes,
    "probabilite": p,
    "ic95_inf": inf,
    "ic95_sup": sup
})

courbe_annexes = courbe_annexes.merge(
    support_annexes,
    on="sibling_count",
    how="left"
)

courbe_annexes["effectif"] = (
    courbe_annexes["effectif"]
    .fillna(0)
    .astype(int)
)

# Seuil descriptif choisi pour distinguer
# les valeurs disposant de peu d'observations.
# Il ne constitue pas un test statistique.

SEUIL_SUPPORT = 30

courbe_annexes["support_suffisant"] = (
    courbe_annexes["effectif"]
    >= SEUIL_SUPPORT
)

exporter(
    courbe_annexes,
    "courbe_multivariee_annexes.csv"
)

exporter(
    support_annexes,
    "support_empirique_annexes.csv"
)


# ============================================================
# 12. POINTS DE RETOURNEMENT ESTIMES
# ============================================================

print("\n=== POINTS DE RETOURNEMENT ===")

resultats_sommets = []

for variable, centre, minimum, maximum in [
    (
        "log_body_chars",
        centre_taille,
        taille_p1,
        taille_p99
    ),
    (
        "log_sibling_count",
        centre_annexes,
        0,
        annexes_p99
    )
]:

    b1 = beta[
        termes.index(variable)
    ]

    b2 = beta[
        termes.index(
            variable + "_carre"
        )
    ]

    verifier(
        abs(b2) > 1e-12,
        "Terme quadratique non nul - "
        + variable
    )

    z_sommet = -b1 / (2 * b2)

    sommet = float(
        np.expm1(
            z_sommet + centre
        )
    )

    nature = (
        "maximum"
        if b2 < 0
        else "minimum"
    )

    dans_plage = (
        minimum <= sommet <= maximum
    )

    resultats_sommets.append({
        "variable": variable,
        "coefficient_lineaire": b1,
        "coefficient_quadratique": b2,
        "sommet_log_centre": z_sommet,
        "sommet_echelle_originale": sommet,
        "nature": nature,
        "dans_plage_affichee": dans_plage
    })

    print(
        variable,
        "-",
        nature,
        ":",
        round(sommet, 4)
    )

    print(
        "Dans la plage affichee :",
        dans_plage
    )

df_sommets = pd.DataFrame(
    resultats_sommets
)

exporter(
    df_sommets,
    "points_retournement_quadratiques.csv"
)


# ============================================================
# 13. FONCTION D'EXPORT DES FIGURES
# ============================================================

def sauvegarder_figure(fig, nom):

    for extension in ["pdf", "png"]:

        chemin = FIG_RQ2_DIR / (
            nom + "." + extension
        )

        fig.savefig(
            chemin,
            bbox_inches="tight",
            dpi=300
        )

        verifier(
            chemin.exists()
            and chemin.stat().st_size > 0,
            "Export " + chemin.name
        )

    plt.close(fig)


# ============================================================
# 14. FIGURE : TAILLE DU CONTENU
# ============================================================

fig, axes = plt.subplots(
    2,
    1,
    figsize=(8, 6),
    sharex=True,
    gridspec_kw={
        "height_ratios": [3, 1]
    }
)

ax = axes[0]

ax.plot(
    courbe_taille["body_chars"],
    courbe_taille["probabilite"],
    color="#2563EB",
    linewidth=2,
    label="Probabilite modelisee"
)

ax.fill_between(
    courbe_taille["body_chars"],
    courbe_taille["ic95_inf"],
    courbe_taille["ic95_sup"],
    color="#2563EB",
    alpha=0.20,
    label="IC ponctuel a 95 %"
)

ax.scatter(
    support_taille_groupes["taille_moyenne"],
    support_taille_groupes["taux_observe"],
    color="#475569",
    s=18,
    alpha=0.8,
    label="Taux observes par intervalle"
)

ax.set_title(
    "Taille du contenu et reutilisation"
)

ax.set_ylabel(
    "Probabilite de reutilisation"
)

ax.yaxis.set_major_formatter(
    PercentFormatter(xmax=1)
)

ax.set_ylim(bottom=0)

ax.grid(
    axis="y",
    alpha=0.2
)

ax.legend()

ax_support = axes[1]

ax_support.bar(
    support_taille_groupes["taille_moyenne"],
    support_taille_groupes["effectif"],
    width=[
        intervalle.right - intervalle.left
        for intervalle in
        support_taille_groupes["intervalle"]
    ],
    color="#94A3B8",
    alpha=0.8
)

ax_support.set_xscale("log")

ax_support.set_yscale("log")

ax_support.set_ylabel("Effectif")

ax_support.set_xlabel(
    "Nombre de caracteres (echelle logarithmique)"
)

fig.text(
    0.5,
    0.01,
    "Profil : YAML valide, sans scripts, "
    "references ni fichiers annexes.\n"
    "Modele M2 quadratique ; covariance robuste "
    "par proprietaire de reference.",
    ha="center",
    fontsize=8
)

fig.tight_layout(
    rect=[0, 0.07, 1, 1]
)

sauvegarder_figure(
    fig,
    "rq2_multivariee_taille"
)


# ============================================================
# 15. FIGURE : FICHIERS ANNEXES
# ============================================================

fig, axes = plt.subplots(
    2,
    1,
    figsize=(8, 6),
    sharex=True,
    gridspec_kw={
        "height_ratios": [3, 1]
    }
)

ax = axes[0]

ax.plot(
    courbe_annexes["sibling_count"],
    courbe_annexes["probabilite"],
    color="#2563EB",
    linewidth=2,
    linestyle="--",
    label="Probabilite modelisee"
)

ax.fill_between(
    courbe_annexes["sibling_count"],
    courbe_annexes["ic95_inf"],
    courbe_annexes["ic95_sup"],
    color="#2563EB",
    alpha=0.20,
    label="IC ponctuel a 95 %"
)

support_ok = courbe_annexes.loc[
    courbe_annexes["support_suffisant"]
]

ax.scatter(
    support_ok["sibling_count"],
    support_ok["probabilite"],
    color="#2563EB",
    s=18,
    label="Support empirique >= 30"
)

ax.scatter(
    support_ok["sibling_count"],
    support_ok["taux_observe"],
    color="#475569",
    s=18,
    marker="x",
    label="Taux observes"
)

sommet_annexes = df_sommets.loc[
    df_sommets["variable"]
    == "log_sibling_count",
    "sommet_echelle_originale"
].iloc[0]

if 0 <= sommet_annexes <= annexes_p99:

    ax.axvline(
        sommet_annexes,
        color="#64748B",
        linestyle=":",
        label=(
            "Sommet estime : "
            + str(round(sommet_annexes, 1))
        )
    )

ax.set_title(
    "Nombre de fichiers annexes et reutilisation"
)

ax.set_ylabel(
    "Probabilite de reutilisation"
)

ax.yaxis.set_major_formatter(
    PercentFormatter(xmax=1)
)

ax.set_ylim(bottom=0)

ax.grid(
    axis="y",
    alpha=0.2
)

ax.legend()

ax_support = axes[1]

ax_support.bar(
    courbe_annexes["sibling_count"],
    courbe_annexes["effectif"],
    color="#94A3B8"
)

ax_support.axhline(
    SEUIL_SUPPORT,
    color="#64748B",
    linestyle="--",
    linewidth=1
)

ax_support.set_yscale(
    "symlog",
    linthresh=1
)

ax_support.set_ylabel("Effectif")

ax_support.set_xlabel(
    "Nombre de fichiers annexes"
)

fig.text(
    0.5,
    0.01,
    f"Profil : {taille_mediane} caracteres, "
    "YAML valide, sans scripts ni references.\n"
    "Support observe : taille mediane +/- 10 %. "
    "Courbe conditionnelle, non causale.",
    ha="center",
    fontsize=8
)

fig.tight_layout(
    rect=[0, 0.07, 1, 1]
)

sauvegarder_figure(
    fig,
    "rq2_multivariee_annexes"
)


# ============================================================
# 16. CONTRASTES DE PROBABILITES MODELISEES
# ============================================================

print("\n=== PROBABILITES MODELISEES ===")

resultats_profils = []

tailles_reference = [
    (
        "Q1",
        int(round(np.expm1(
            centres.loc["log_body_chars", "Q1"]
        )))
    ),
    (
        "Mediane",
        taille_mediane
    ),
    (
        "Q3",
        int(round(np.expm1(
            centres.loc["log_body_chars", "Q3"]
        )))
    )
]

for nom, taille in tailles_reference:

    Z = construire_profil(
        taille=taille,
        annexes=0
    )

    p, inf, sup = calculer_probabilites(Z)

    resultats_profils.append({
        "caracteristique": "taille",
        "profil": nom,
        "body_chars": taille,
        "sibling_count": 0,
        "probabilite": p[0],
        "ic95_inf": inf[0],
        "ic95_sup": sup[0]
    })

for nombre in [0, 1, 5, 9, 20]:

    if nombre > annexes_p99:
        continue

    Z = construire_profil(
        taille=taille_mediane,
        annexes=nombre
    )

    p, inf, sup = calculer_probabilites(Z)

    effectif = int(
        courbe_annexes.loc[
            courbe_annexes["sibling_count"]
            == nombre,
            "effectif"
        ].iloc[0]
    )

    resultats_profils.append({
        "caracteristique": "annexes",
        "profil": str(nombre) + " annexes",
        "body_chars": taille_mediane,
        "sibling_count": nombre,
        "probabilite": p[0],
        "ic95_inf": inf[0],
        "ic95_sup": sup[0],
        "effectif_support": effectif
    })

df_profils = pd.DataFrame(
    resultats_profils
)

print(
    df_profils.round(6)
    .to_string(index=False)
)

exporter(
    df_profils,
    "probabilites_profils_multivaries.csv"
)


# ============================================================
# 17. VERIFICATION FINALE
# ============================================================

print("\n=== VERIFICATION FINALE ===")

fichiers_csv = [
    "courbe_multivariee_taille.csv",
    "support_empirique_taille.csv",
    "courbe_multivariee_annexes.csv",
    "support_empirique_annexes.csv",
    "points_retournement_quadratiques.csv",
    "probabilites_profils_multivaries.csv"
]

fichiers_figures = [
    "rq2_multivariee_taille.pdf",
    "rq2_multivariee_taille.png",
    "rq2_multivariee_annexes.pdf",
    "rq2_multivariee_annexes.png"
]

for nom in fichiers_csv:

    chemin = RQ2_DIR / nom

    verifier(
        chemin.exists()
        and chemin.stat().st_size > 0,
        nom
    )

for nom in fichiers_figures:

    chemin = FIG_RQ2_DIR / nom

    verifier(
        chemin.exists()
        and chemin.stat().st_size > 0,
        nom
    )

print(
    "Nombre de CSV :",
    len(fichiers_csv)
)

print(
    "Nombre de figures :",
    len(fichiers_figures)
)

print(
    "Temps total :",
    round(
        (time.perf_counter() - debut_total) / 60,
        2
    ),
    "minutes"
)

print(
    "\nLes intervalles de confiance sont "
    "ponctuels et non simultanes."
)

print(
    "Les probabilites sont conditionnelles "
    "aux profils fixes."
)

print(
    "Le seuil de support de 30 observations "
    "est une convention descriptive."
)

print(
    "Les points de retournement sont des "
    "estimations du modele et non des optimums "
    "causaux."
)

print(
    "\nVisualisations multivariees RQ2 terminees."
)