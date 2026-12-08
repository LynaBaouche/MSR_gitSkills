import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from project_config import CLEAN_DB_PATH, RESULTS_DIR


# 1. Chargement des donnees

print("=== PREPARATION DES DONNEES - RQ2 ===")

if not CLEAN_DB_PATH.exists():
    raise FileNotFoundError(
        "La base commune est absente. "
        "Executer preparation_donnees.py."
    )

db_uri = f"{CLEAN_DB_PATH.as_uri()}?mode=ro"

conn = sqlite3.connect(db_uri, uri=True)

query = """
SELECT
    file_sha,
    depot_reference,
    proprietaire_reference,
    body_chars,
    frontmatter_valid,
    has_scripts,
    has_references,
    sibling_count,
    composition_fetched,
    composition_truncated,
    composition_complete,
    nb_repos,
    nb_proprietaires,
    reutilise,
    contenu_repare,
    dans_un_agregateur,
    fork_inconnu_present,
    reutilise_hors_agregateurs_50,
    reutilise_hors_agregateurs_100,
    reutilise_hors_agregateurs_200,
    reutilise_non_forks_connus
FROM skills
"""

try:
    df = pd.read_sql_query(query, conn)
finally:
    conn.close()


print("\n=== CHARGEMENT DES DONNEES ===")

print("Dimensions :", df.shape)

print("\nColonnes :")
print(df.columns.tolist())

print("\nTypes des variables :")
print(df.dtypes)

print("\nRepartition de la reutilisation :")
print(df["reutilise"].value_counts())

print("\nValeurs manquantes :")
print(df.isna().sum())

# 2. Verification de la qualite des variables

print("\n=== QUALITE DES VARIABLES - RQ2 ===")


# 2.1. Unicite de l'unite d'analyse

nb_doublons = df["file_sha"].duplicated().sum()

print("\nNombre de contenus dupliques :", nb_doublons)

assert df["file_sha"].notna().all()
assert nb_doublons == 0


# 2.2. Verification des variables binaires

variables_binaires = [
    "reutilise",
    "frontmatter_valid",
    "has_scripts",
    "has_references",
    "composition_fetched",
    "composition_truncated",
    "composition_complete",
    "contenu_repare",
    "dans_un_agregateur",
    "fork_inconnu_present",
    "reutilise_hors_agregateurs_50",
    "reutilise_hors_agregateurs_100",
    "reutilise_hors_agregateurs_200",
    "reutilise_non_forks_connus"
]

print("\nVerification des variables binaires :")

for variable in variables_binaires:

    valeurs_invalides = (
        df[variable].notna()
        & ~df[variable].isin([0, 1])
    ).sum()

    print(variable, ":", valeurs_invalides, "valeurs invalides")

    assert valeurs_invalides == 0


# 2.3. Verification des variables quantitatives

variables_quantitatives = [
    "body_chars",
    "sibling_count",
    "nb_repos",
    "nb_proprietaires"
]

print("\nVerification des variables quantitatives :")

for variable in variables_quantitatives:

    valeurs = df[variable].dropna()

    nb_negatives = (valeurs < 0).sum()

    nb_non_entieres = (valeurs % 1 != 0).sum()

    print(
        variable,
        ":",
        nb_negatives, "valeurs negatives,",
        nb_non_entieres, "valeurs non entieres"
    )

    assert nb_negatives == 0
    assert nb_non_entieres == 0


# 2.4. Coherence de la variable cible

assert df["reutilise"].notna().all()

reutilisation_attendue = (
    df["nb_proprietaires"] >= 2
).astype(int)

assert df["reutilise"].eq(reutilisation_attendue).all()

assert (df["nb_proprietaires"] >= 1).all()

assert (
    df["nb_proprietaires"] <= df["nb_repos"]
).all()

print("\nCoherence de la variable cible : OK")


# 2.5. Coherence de la composition

composition_attendue = (
    (df["composition_fetched"] == 1)
    & (df["composition_truncated"] == 0)
).astype(int)

assert df["composition_complete"].eq(
    composition_attendue
).all()

variables_composition = [
    "has_scripts",
    "has_references",
    "sibling_count"
]

compositions_completes = df[
    df["composition_complete"] == 1
]

assert compositions_completes[
    variables_composition
].notna().all().all()

print("Coherence des indicateurs de composition : OK")


# 2.6. Distribution des variables quantitatives

print("\n=== DISTRIBUTION DES VARIABLES QUANTITATIVES ===")

print(
    df[["body_chars", "sibling_count"]]
    .describe(
        percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    )
    .round(2)
)


# 2.7. Distribution des variables binaires explicatives

print("\n=== DISTRIBUTION DES VARIABLES BINAIRES ===")

for variable in [
    "frontmatter_valid",
    "has_scripts",
    "has_references"
]:

    print("\nVariable :", variable)

    print(df[variable].value_counts(dropna=False))


print("\nTous les controles de qualite RQ2 sont valides.")

# 3. Construction des populations d'analyse

print("\n=== CONSTRUCTION DES POPULATIONS D'ANALYSE ===")


# 3.1. Population pour les caracteristiques textuelles

df_contenu = df.dropna(
    subset=[
        "body_chars",
        "frontmatter_valid",
        "reutilise"
    ]
).copy()


# 3.2. Population pour les caracteristiques de composition

df_composition = df[
    df["composition_complete"] == 1
].copy()

df_composition = df_composition.dropna(
    subset=[
        "has_scripts",
        "has_references",
        "sibling_count",
        "reutilise"
    ]
)


# 3.3. Population exclue des analyses de composition

df_composition_incomplete = df[
    ~df["file_sha"].isin(df_composition["file_sha"])
].copy()


# 3.4. Bilan des populations

populations = {
    "Population initiale": df,
    "Population contenu": df_contenu,
    "Population composition": df_composition,
    "Compositions exclues": df_composition_incomplete
}

bilan_populations = []

for nom, population in populations.items():

    effectif = len(population)

    nb_reutilises = (
        population["reutilise"] == 1
    ).sum()

    nb_non_reutilises = (
        population["reutilise"] == 0
    ).sum()

    taux_reutilisation = (
        nb_reutilises / effectif * 100
        if effectif > 0 else float("nan")
    )

    bilan_populations.append({
        "population": nom,
        "effectif": effectif,
        "reutilises": nb_reutilises,
        "non_reutilises": nb_non_reutilises,
        "taux_reutilisation_pct": taux_reutilisation,
        "part_population_initiale_pct": (
            effectif / len(df) * 100
        )
    })


bilan_populations_df = pd.DataFrame(
    bilan_populations
)

print("\n=== BILAN DES POPULATIONS ===")

print(
    bilan_populations_df.round(2)
    .to_string(index=False)
)


# 3.5. Justification des exclusions

print("\n=== JUSTIFICATION DES EXCLUSIONS ===")

print(
    "Compositions non collectees :",
    (df["composition_fetched"] == 0).sum()
)

print(
    "Compositions tronquees :",
    (df["composition_truncated"] == 1).sum()
)

print(
    "Compositions completes avec valeurs manquantes :",
    (
        (df["composition_complete"] == 1)
        & df[variables_composition].isna().any(axis=1)
    ).sum()
)

print(
    "Total des contenus exclus des analyses de composition :",
    len(df_composition_incomplete)
)


# 3.6. Controles de conservation des effectifs

assert len(df_contenu) == len(df)

assert (
    len(df_composition)
    + len(df_composition_incomplete)
    == len(df)
)

assert set(df_composition["file_sha"]).isdisjoint(
    set(df_composition_incomplete["file_sha"])
)

assert df_composition[
    variables_composition
].notna().all().all()

print("\nConstruction des populations : OK")

# 4. Evaluation du biais de selection potentiel

print("\n=== EVALUATION DU BIAIS DE SELECTION ===")


# 4.1. Comparaison des populations

groupes_composition = {
    "Composition complete": df_composition,
    "Composition incomplete": df_composition_incomplete
}

comparaison_selection = []

for nom, population in groupes_composition.items():

    comparaison_selection.append({

        "population": nom,

        "effectif": len(population),

        "taux_reutilisation_pct":
            population["reutilise"].mean() * 100,

        "taille_moyenne":
            population["body_chars"].mean(),

        "taille_mediane":
            population["body_chars"].median(),

        "taille_q1":
            population["body_chars"].quantile(0.25),

        "taille_q3":
            population["body_chars"].quantile(0.75),

        "metadonnees_valides_pct":
            population["frontmatter_valid"].mean() * 100,

        "presence_agregateur_pct":
            population["dans_un_agregateur"].mean() * 100,

        "nb_proprietaires_moyen":
            population["nb_proprietaires"].mean(),

        "nb_proprietaires_median":
            population["nb_proprietaires"].median()
    })


comparaison_selection_df = pd.DataFrame(
    comparaison_selection
)

print("\n=== COMPARAISON DES POPULATIONS ===")

print(
    comparaison_selection_df
    .set_index("population")
    .T
    .round(2)
    .to_string()
)


# 4.2. Tableau de contingence

print("\n=== COMPLETUDE ET REUTILISATION ===")

table_selection = pd.crosstab(
    df["composition_complete"],
    df["reutilise"]
).reindex(
    index=[0, 1],
    columns=[0, 1],
    fill_value=0
)

table_selection.index = [
    "Composition incomplete",
    "Composition complete"
]

table_selection.columns = [
    "Non reutilise",
    "Reutilise"
]

print(table_selection)


# 4.3. Taux de completude selon la reutilisation

print("\n=== TAUX DE COMPLETUDE PAR GROUPE ===")

taux_completude = (
    df.groupby("reutilise")["composition_complete"]
    .agg(["count", "sum", "mean"])
)

taux_completude.columns = [
    "effectif",
    "compositions_completes",
    "taux_completude"
]

taux_completude["taux_completude"] *= 100

print(taux_completude.round(2))


# 4.4. Difference des taux de reutilisation

taux_complet = df_composition["reutilise"].mean()

taux_incomplet = (
    df_composition_incomplete["reutilise"].mean()
)

ecart_taux = (
    taux_complet - taux_incomplet
) * 100

print(
    "\nEcart des taux de reutilisation :",
    round(ecart_taux, 2),
    "points de pourcentage"
)

# 4.5. Quantification des differences standardisees

import numpy as np

print("\n=== DIFFERENCES MOYENNES STANDARDISEES ===")


def calcul_smd(groupe1, groupe2):

    groupe1 = groupe1.dropna()
    groupe2 = groupe2.dropna()

    moyenne1 = groupe1.mean()
    moyenne2 = groupe2.mean()

    variance1 = groupe1.var(ddof=1)
    variance2 = groupe2.var(ddof=1)

    ecart_type_combine = np.sqrt(
        (variance1 + variance2) / 2
    )

    if ecart_type_combine == 0:
        return (
            0.0 if moyenne1 == moyenne2
            else np.nan
        )

    return (
        moyenne1 - moyenne2
    ) / ecart_type_combine


variables_selection = [
    "reutilise",
    "body_chars",
    "frontmatter_valid",
    "dans_un_agregateur",
    "nb_proprietaires"
]

resultats_smd = []

for variable in variables_selection:

    smd = calcul_smd(
        df_composition[variable],
        df_composition_incomplete[variable]
    )

    smd_absolue = abs(smd)

    if pd.isna(smd):
        interpretation = "Non calculable"

    elif smd_absolue < 0.10:
        interpretation = "Faible"

    elif smd_absolue < 0.20:
        interpretation = "A examiner"

    else:
        interpretation = "Marque"

    resultats_smd.append({
        "variable": variable,
        "smd": smd,
        "smd_absolue": smd_absolue,
        "interpretation": interpretation
    })


smd_df = pd.DataFrame(resultats_smd)

smd_df = smd_df.sort_values(
    "smd_absolue",
    ascending=False
)

print(
    smd_df.round(4)
    .to_string(index=False)
)
# 5. Controles finaux des populations d'analyse

print("\n=== CONTROLES FINAUX - RQ2 ===")


# 5.1. Unicite des contenus

assert df_contenu["file_sha"].is_unique

assert df_composition["file_sha"].is_unique

assert df_composition_incomplete["file_sha"].is_unique

print("Unicite des contenus : OK")


# 5.2. Conservation des effectifs

assert len(df_contenu) == len(df)

assert (
    len(df_composition)
    + len(df_composition_incomplete)
    == len(df)
)

assert (
    df_composition["reutilise"].sum()
    + df_composition_incomplete["reutilise"].sum()
    == df["reutilise"].sum()
)

print("Conservation des effectifs : OK")


# 5.3. Verification des sous-populations

assert set(df_composition["file_sha"]).issubset(
    set(df_contenu["file_sha"])
)

assert set(df_composition_incomplete["file_sha"]).issubset(
    set(df_contenu["file_sha"])
)

assert set(df_composition["file_sha"]).isdisjoint(
    set(df_composition_incomplete["file_sha"])
)

assert (
    df_composition["composition_complete"] == 1
).all()

assert (
    df_composition_incomplete["composition_complete"] == 0
).all()

print("Coherence des sous-populations : OK")


# 5.4. Absence de valeurs manquantes
# dans les variables principales

variables_contenu = [
    "body_chars",
    "frontmatter_valid",
    "reutilise"
]

assert df_contenu[
    variables_contenu
].notna().all().all()

assert df_composition[
    variables_composition + ["reutilise"]
].notna().all().all()

print("Disponibilite des variables principales : OK")


# 5.5. Conservation des deux groupes de reutilisation

assert set(df_contenu["reutilise"].unique()) == {0, 1}

assert set(df_composition["reutilise"].unique()) == {0, 1}

print("Presence des deux groupes de reutilisation : OK")


# 5.6. Conservation des metadonnees invalides

assert (
    df_contenu["frontmatter_valid"] == 0
).sum() == (
    df["frontmatter_valid"] == 0
).sum()

print("Conservation des metadonnees invalides : OK")


# 5.7. Verification des indicateurs de sensibilite

variables_sensibilite = [
    "reutilise_hors_agregateurs_50",
    "reutilise_hors_agregateurs_100",
    "reutilise_hors_agregateurs_200",
    "reutilise_non_forks_connus"
]

for variable in variables_sensibilite:

    observables = df[variable].notna()

    assert (
        df.loc[observables, variable]
        <= df.loc[observables, "reutilise"]
    ).all()

print("Coherence des indicateurs de sensibilite : OK")


# 5.8. Dimensions finales

print("\n=== DIMENSIONS FINALES - RQ2 ===")

print("Population initiale :", df.shape)

print("Population contenu :", df_contenu.shape)

print("Population composition :", df_composition.shape)

print(
    "Population composition incomplete :",
    df_composition_incomplete.shape
)

print("\nTous les controles finaux RQ2 sont valides.")
# 6. Export des populations et des diagnostics

print("\n=== EXPORT DES RESULTATS - RQ2 ===")


# 6.1. Creation du repertoire de resultats

rq2_results_dir = RESULTS_DIR / "RQ2"

rq2_results_dir.mkdir(
    parents=True,
    exist_ok=True
)


# 6.2. Fichiers a exporter

exports = {
    "population_contenu.csv": df_contenu,

    "population_composition.csv": df_composition,

    "bilan_populations.csv": bilan_populations_df,

    "diagnostic_selection.csv": comparaison_selection_df,

    "diagnostic_smd.csv": smd_df
}


# 6.3. Export des fichiers

for nom_fichier, dataframe in exports.items():

    chemin = rq2_results_dir / nom_fichier

    dataframe.to_csv(
        chemin,
        index=False,
        encoding="utf-8-sig",
        sep=";"
    )

    print(
        nom_fichier,
        ":",
        dataframe.shape,
        "- Export OK"
    )


# 6.4. Verification des fichiers exportes

for nom_fichier, dataframe in exports.items():

    chemin = rq2_results_dir / nom_fichier

    assert chemin.exists()

    verification = pd.read_csv(
        chemin,
        sep=";",
        encoding="utf-8-sig"
    )

    assert verification.shape == dataframe.shape

    assert verification.columns.tolist() == (
        dataframe.columns.tolist()
    )

    assert verification.isna().sum().equals(
        dataframe.isna().sum()
    )


print("\nVerification des fichiers exportes : OK")

print("Repertoire des resultats :", rq2_results_dir)

print("\nPreparation specifique RQ2 terminee avec succes.")