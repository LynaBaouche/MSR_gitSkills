
import sys
import sqlite3
import math
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(str(Path(__file__).resolve().parents[1]))

from project_config import (
    FULL_CLEAN_DB_PATH,
    RESULTS_DIR,
    FIG_DIR
)


# ============================================================
# 1. CONFIGURATION ET CONNEXION
# ============================================================

print("=== VISUALISATIONS RQ2 - DATASET COMPLET ===")

RQ2_DIR = RESULTS_DIR / "RQ2"
FIG_RQ2_DIR = FIG_DIR / "RQ2"

FIG_RQ2_DIR.mkdir(parents=True, exist_ok=True)

if not FULL_CLEAN_DB_PATH.exists():
    raise FileNotFoundError("La base complete est absente.")

db_uri = FULL_CLEAN_DB_PATH.as_uri() + "?mode=ro"

conn = sqlite3.connect(db_uri, uri=True)

conn.execute("PRAGMA cache_size = -32768")
conn.execute("PRAGMA temp_store = FILE")


# ============================================================
# 2. DEFINITION DES POPULATIONS
# ============================================================

condition_contenu = """
    body_chars IS NOT NULL
    AND frontmatter_valid IS NOT NULL
    AND reutilise IS NOT NULL
"""

condition_composition = """
    composition_complete = 1
    AND has_scripts IS NOT NULL
    AND has_references IS NOT NULL
    AND sibling_count IS NOT NULL
    AND reutilise IS NOT NULL
"""

GROUPES = {
    0: "Non reutilises",
    1: "Reutilises"
}

COULEURS = {
    "Non reutilises": "#64748B",
    "Reutilises": "#2563EB"
}


# ============================================================
# 3. CONFIGURATION GRAPHIQUE
# ============================================================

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


# ============================================================
# 4. FONCTIONS UTILITAIRES
# ============================================================

def tableau(query):
    return pd.read_sql_query(query, conn)


def verifier(condition, message):

    if not condition:
        raise ValueError(message)

    print(message, ": OK")


def format_effectif(n):

    return f"{int(n):,}".replace(",", " ")


def exporter_figure(fig, nom):

    for extension in ["pdf", "png"]:

        chemin = FIG_RQ2_DIR / f"{nom}.{extension}"

        fig.savefig(
            chemin,
            bbox_inches="tight"
        )

        verifier(
            chemin.exists()
            and chemin.stat().st_size > 0,
            f"Export {nom}.{extension}"
        )

    plt.close(fig)


def effectifs_population(condition):

    distribution = tableau(f"""
        SELECT
            reutilise,
            COUNT(*) AS effectif

        FROM skills

        WHERE {condition}

        GROUP BY reutilise
    """)

    verifier(
        set(distribution["reutilise"]) == {0, 1},
        "Presence des deux groupes"
    )

    return {
        int(ligne["reutilise"]): int(ligne["effectif"])
        for _, ligne in distribution.iterrows()
    }


try:

    # ========================================================
    # 5. VERIFICATION DES POPULATIONS
    # ========================================================

    print("\n=== VERIFICATION DES POPULATIONS ===")

    effectifs_contenu = effectifs_population(
        condition_contenu
    )

    effectifs_composition = effectifs_population(
        condition_composition
    )

    n_contenu = sum(effectifs_contenu.values())

    n_composition = sum(
        effectifs_composition.values()
    )

    print("Population contenu :", n_contenu)
    print("Population composition :", n_composition)

    print("Effectifs contenu :", effectifs_contenu)
    print("Effectifs composition :", effectifs_composition)

    # Chargement du bilan de preparation

    bilan = pd.read_csv(
        RQ2_DIR / "bilan_populations.csv",
        sep=";",
        encoding="utf-8-sig"
    ).set_index("population")

    for nom, effectifs in [
        ("Population contenu", effectifs_contenu),
        ("Population composition", effectifs_composition)
    ]:

        verifier(
            sum(effectifs.values())
            == bilan.loc[nom, "effectif"]
            and effectifs[0]
            == bilan.loc[nom, "non_reutilises"]
            and effectifs[1]
            == bilan.loc[nom, "reutilises"],
            "Concordance avec preparation.py - " + nom
        )

    # Chargement des petits tableaux descriptifs

    descriptif_quantitatif = pd.read_csv(
        RQ2_DIR / "descriptif_quantitatif.csv",
        sep=";",
        encoding="utf-8-sig"
    )

    taux_reutilisation = pd.read_csv(
        RQ2_DIR / "taux_reutilisation_caracteristiques.csv",
        sep=";",
        encoding="utf-8-sig"
    )

    print("Dossier des figures :", FIG_RQ2_DIR)


    # ========================================================
    # 6. FIGURE 1 - DISTRIBUTION DE LA TAILLE
    # ========================================================

    print("\n=== FIGURE 1 : TAILLE DES CONTENUS ===")

    statistiques_boxplot = []

    for groupe in [0, 1]:

        # Distribution exacte des tailles

        distribution = tableau(f"""
            SELECT
                body_chars AS valeur,
                COUNT(*) AS frequence

            FROM skills

            WHERE ({condition_contenu})
              AND reutilise = {groupe}

            GROUP BY body_chars
            ORDER BY body_chars
        """)

        valeurs = distribution["valeur"].to_numpy(
            dtype=np.float64
        )

        frequences = distribution["frequence"].to_numpy(
            dtype=np.int64
        )

        n = int(frequences.sum())

        verifier(
            n == effectifs_contenu[groupe],
            "Conservation des effectifs - "
            + GROUPES[groupe]
        )

        cumul = np.cumsum(frequences)

        # Transformation logarithmique

        valeurs_log = np.log10(1 + valeurs)

        # Calcul des quantiles exacts

        def quantile(q, observations):

            position = (n - 1) * q

            bas = math.floor(position)
            haut = math.ceil(position)

            indice_bas = np.searchsorted(
                cumul,
                bas + 1,
                side="left"
            )

            indice_haut = np.searchsorted(
                cumul,
                haut + 1,
                side="left"
            )

            valeur_bas = observations[indice_bas]
            valeur_haut = observations[indice_haut]

            return (
                valeur_bas
                + (position - bas)
                * (valeur_haut - valeur_bas)
            )

        # Verification avec analyse_descriptive.py

        ligne = descriptif_quantitatif.loc[
            (
                descriptif_quantitatif["variable"]
                == "body_chars"
            )
            & (
                descriptif_quantitatif["groupe"]
                == GROUPES[groupe]
            )
        ].iloc[0]

        verifier(
            n == ligne["effectif"]
            and np.isclose(
                quantile(0.25, valeurs),
                ligne["Q1"]
            )
            and np.isclose(
                quantile(0.50, valeurs),
                ligne["mediane"]
            )
            and np.isclose(
                quantile(0.75, valeurs),
                ligne["Q3"]
            ),
            "Concordance des quantiles - "
            + GROUPES[groupe]
        )

        # Quartiles sur l'echelle logarithmique

        q1 = quantile(0.25, valeurs_log)
        mediane = quantile(0.50, valeurs_log)
        q3 = quantile(0.75, valeurs_log)

        iqr = q3 - q1

        # Bornes de Tukey

        borne_inferieure = q1 - 1.5 * iqr
        borne_superieure = q3 + 1.5 * iqr

        # Valeurs observees comprises dans les bornes

        masque = (
            (valeurs_log >= borne_inferieure)
            & (valeurs_log <= borne_superieure)
        )

        valeurs_incluses = valeurs_log[masque]

        moustache_basse = valeurs_incluses.min()
        moustache_haute = valeurs_incluses.max()

        # Nombre exact de valeurs atypiques

        nb_atypiques = int(
            frequences[~masque].sum()
        )

        statistiques_boxplot.append({
            "label": (
                GROUPES[groupe]
                + "\n(n = "
                + format_effectif(n)
                + ")"
            ),
            "q1": q1,
            "med": mediane,
            "q3": q3,
            "whislo": moustache_basse,
            "whishi": moustache_haute,
            "fliers": []
        })

        print("\nGroupe :", GROUPES[groupe])
        print("Effectif :", n)
        print("Q1 log :", round(q1, 4))
        print("Mediane log :", round(mediane, 4))
        print("Q3 log :", round(q3, 4))
        print("Valeurs atypiques :", nb_atypiques)

        print(
            "Proportion atypique :",
            f"{100 * nb_atypiques / n:.2f}%"
        )

    # Construction du boxplot sans charger les observations

    fig, ax = plt.subplots(figsize=(6, 4.5))

    boxplot = ax.bxp(
        statistiques_boxplot,
        showfliers=False,
        patch_artist=True,
        widths=0.5,
        medianprops={
            "color": "white",
            "linewidth": 1.8
        }
    )

    for boite, groupe in zip(
        boxplot["boxes"],
        [0, 1]
    ):

        boite.set_facecolor(
            COULEURS[GROUPES[groupe]]
        )

        boite.set_edgecolor("#334155")

    ax.set_xlabel("Statut de réutilisation")

    ax.set_ylabel(
        "Taille du contenu (log10(1 + caractères))"
    )

    ax.set_title(
        "Distribution de la taille des skills"
    )

    fig.text(
        0.5,
        0.01,
        "Valeurs atypiques non affichées.",
        ha="center",
        fontsize=8,
        color="#475569"
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])

    exporter_figure(
        fig,
        "rq2_distribution_taille"
    )

    print("Figure 1 generee.")


    # ========================================================
    # 7. FIGURE 2 - DISTRIBUTION DES FICHIERS ANNEXES
    # ========================================================

    print("\n=== FIGURE 2 : FICHIERS ANNEXES ===")

    categories = ["0", "1", "2-5", "6+"]

    donnees_annexes = tableau(f"""
        SELECT
            reutilise,

            CASE
                WHEN sibling_count = 0 THEN '0'
                WHEN sibling_count = 1 THEN '1'
                WHEN sibling_count BETWEEN 2 AND 5
                    THEN '2-5'
                WHEN sibling_count >= 6 THEN '6+'
            END AS categorie,

            COUNT(*) AS effectif

        FROM skills

        WHERE {condition_composition}

        GROUP BY reutilise, categorie
    """)

    verifier(
        donnees_annexes["categorie"]
        .isin(categories).all(),
        "Validite des categories"
    )

    effectifs_annexes = donnees_annexes.pivot(
        index="reutilise",
        columns="categorie",
        values="effectif"
    ).reindex(
        index=[0, 1],
        columns=categories
    ).fillna(0).astype("int64")

    for groupe in [0, 1]:

        verifier(
            effectifs_annexes.loc[groupe].sum()
            == effectifs_composition[groupe],
            "Conservation des effectifs - "
            + GROUPES[groupe]
        )

    # Calcul des proportions par groupe

    distribution_annexes = (
        effectifs_annexes.div(
            effectifs_annexes.sum(axis=1),
            axis=0
        ) * 100
    )

    verifier(
        np.allclose(
            distribution_annexes.sum(axis=1),
            100
        ),
        "Somme des proportions"
    )

    # Verification des proportions de zeros

    for groupe in [0, 1]:

        ligne = descriptif_quantitatif.loc[
            (
                descriptif_quantitatif["variable"]
                == "sibling_count"
            )
            & (
                descriptif_quantitatif["groupe"]
                == GROUPES[groupe]
            )
        ].iloc[0]

        verifier(
            np.isclose(
                distribution_annexes.loc[groupe, "0"],
                ligne["proportion_zeros_pct"]
            ),
            "Concordance des proportions de zeros - "
            + GROUPES[groupe]
        )

    distribution_annexes.index = [
        GROUPES[0],
        GROUPES[1]
    ]

    print("\nEffectifs par categorie :")
    print(effectifs_annexes.to_string())

    print("\nDistribution des fichiers annexes (%) :")
    print(distribution_annexes.round(2))

    # Construction du graphique

    fig, ax = plt.subplots(figsize=(7.5, 4))

    distribution_annexes.plot(
        kind="barh",
        stacked=True,
        color=[
            "#64748B",
            "#93C5FD",
            "#3B82F6",
            "#1E3A8A"
        ],
        width=0.5,
        ax=ax
    )

    for i, conteneur in enumerate(ax.containers):

        labels = [
            f"{valeur:.1f}%"
            if valeur >= 5
            else ""
            for valeur in conteneur.datavalues
        ]

        ax.bar_label(
            conteneur,
            labels=labels,
            label_type="center",
            fontsize=9,
            color="black" if i == 1 else "white"
        )

    ax.set_xlim(0, 100)

    ax.set_xlabel("Proportion de skills (%)")
    ax.set_ylabel("")

    ax.set_title(
        "Distribution du nombre de fichiers annexes"
    )

    ax.set_yticks(
        [0, 1],
        labels=[
            GROUPES[groupe]
            + "\n(n = "
            + format_effectif(
                effectifs_composition[groupe]
            )
            + ")"
            for groupe in [0, 1]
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

    exporter_figure(
        fig,
        "rq2_distribution_annexes"
    )

    print("Figure 2 generee.")


    # ========================================================
    # 8. FIGURE 3 - TAUX DE REUTILISATION
    # ========================================================

    print("\n=== FIGURE 3 : TAUX DE REUTILISATION ===")

    ordre_variables = [
        "frontmatter_valid",
        "has_scripts",
        "has_references"
    ]

    # Verification des taux descriptifs avec SQLite

    for variable in ordre_variables:

        condition = (
            condition_contenu
            if variable == "frontmatter_valid"
            else condition_composition
        )

        verification_sql = tableau(f"""
            SELECT
                {variable} AS modalite,
                COUNT(*) AS effectif,
                SUM(reutilise) AS nb_reutilises,
                AVG(reutilise) * 100
                    AS taux_reutilisation_pct

            FROM skills

            WHERE {condition}

            GROUP BY {variable}
            ORDER BY {variable}
        """)

        verification_csv = taux_reutilisation.loc[
            taux_reutilisation["variable"] == variable
        ].sort_values("modalite")

        verifier(
            verification_sql["modalite"].tolist()
            == [0, 1]
            and verification_csv["modalite"].tolist()
            == [0, 1],
            "Presence des modalites - " + variable
        )

        verifier(
            np.array_equal(
                verification_sql["effectif"],
                verification_csv["effectif"]
            )
            and np.array_equal(
                verification_sql["nb_reutilises"],
                verification_csv["nb_reutilises"]
            )
            and np.allclose(
                verification_sql["taux_reutilisation_pct"],
                verification_csv["taux_reutilisation_pct"]
            ),
            "Concordance des taux - " + variable
        )

    table_taux = taux_reutilisation.pivot(
        index="variable",
        columns="modalite",
        values="taux_reutilisation_pct"
    ).reindex(
        index=ordre_variables,
        columns=[0, 1]
    )

    verifier(
        table_taux.notna().all().all(),
        "Disponibilite des taux"
    )

    verifier(
        (
            (table_taux >= 0)
            & (table_taux <= 100)
        ).all().all(),
        "Validite des taux"
    )

    print("\nTaux de reutilisation (%) :")
    print(table_taux.round(2))

    # Construction du graphique

    fig, ax = plt.subplots(figsize=(7.5, 4.5))

    table_taux.plot(
        kind="bar",
        color=["#64748B", "#2563EB"],
        width=0.65,
        rot=0,
        ax=ax
    )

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
            "Validité YAML\n(n = "
            + format_effectif(n_contenu)
            + ")",

            "Scripts\n(n = "
            + format_effectif(n_composition)
            + ")",

            "Références\n(n = "
            + format_effectif(n_composition)
            + ")"
        ]
    )

    ax.set_xlabel("")

    ax.set_ylabel("Taux de réutilisation (%)")

    ax.set_title(
        "Réutilisation selon les caractéristiques des skills"
    )

    # Meme echelle que le graphique de l'echantillon

    maximum = float(table_taux.to_numpy().max())

    limite = max(
        25,
        math.ceil((maximum + 3) / 5) * 5
    )

    ax.set_ylim(0, limite)

    ax.legend(
        ["Non valide / Absent", "Valide / Présent"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        frameon=False
    )

    fig.tight_layout()

    exporter_figure(
        fig,
        "rq2_taux_reutilisation"
    )

    print("Figure 3 generee.")


    # ========================================================
    # 9. CONTROLES FINAUX
    # ========================================================

    print("\n=== CONTROLES FINAUX ===")

    noms_figures = [
        "rq2_distribution_taille",
        "rq2_distribution_annexes",
        "rq2_taux_reutilisation"
    ]

    for nom in noms_figures:

        for extension in ["pdf", "png"]:

            chemin = (
                FIG_RQ2_DIR
                / f"{nom}.{extension}"
            )

            verifier(
                chemin.exists()
                and chemin.stat().st_size > 0,
                chemin.name
            )

            taille_ko = chemin.stat().st_size / 1024

            print(
                "Taille du fichier :",
                round(taille_ko, 2),
                "Ko"
            )

    print("\nNombre de figures : 3")
    print("Nombre de fichiers generes : 6")

    print("\nDossier :", FIG_RQ2_DIR)

    print(
        "\nVisualisations RQ2 sur le dataset complet "
        "terminees avec succes."
    )

finally:

    conn.close()
