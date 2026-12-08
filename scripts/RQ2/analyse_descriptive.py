import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from project_config import RESULTS_DIR

# Dossier des résultats de la RQ2
RQ2_DIR = RESULTS_DIR / "RQ2"

# Chargement des populations préparées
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

# Vérification des populations
print("\n=== POPULATIONS D'ANALYSE RQ2 ===")

for nom, df in [
    ("Contenu", df_contenu),
    ("Composition", df_composition)
]:
    assert df["file_sha"].is_unique
    assert df["reutilise"].isin([0, 1]).all()

    print(f"\nPopulation : {nom}")
    print(f"Nombre de skills : {len(df)}")
    print(f"Skills reutilises : {df['reutilise'].sum()}")
    print(f"Skills non reutilises : {(df['reutilise'] == 0).sum()}")
    print(f"Taux de reutilisation : {df['reutilise'].mean():.2%}")


# Analyse descriptive des variables quantitatives
print("\n=== ANALYSE DES VARIABLES QUANTITATIVES ===")

variables_quantitatives = [
    ("body_chars", df_contenu),
    ("sibling_count", df_composition)
]

resultats_quantitatifs = []

for variable, population in variables_quantitatives:

    for groupe in [0, 1]:

        valeurs = population.loc[
            population["reutilise"] == groupe, variable
        ].dropna()

        resultats_quantitatifs.append({
            "variable": variable,
            "groupe": "Reutilises" if groupe == 1 else "Non reutilises",
            "effectif": len(valeurs),
            "moyenne": valeurs.mean(),
            "ecart_type": valeurs.std(),
            "minimum": valeurs.min(),
            "Q1": valeurs.quantile(0.25),
            "mediane": valeurs.median(),
            "Q3": valeurs.quantile(0.75),
            "IQR": valeurs.quantile(0.75) - valeurs.quantile(0.25),
            "P95": valeurs.quantile(0.95),
            "maximum": valeurs.max(),
            "asymetrie": valeurs.skew(),
            "proportion_zeros_pct": (valeurs == 0).mean() * 100
        })

descriptif_quantitatif = pd.DataFrame(resultats_quantitatifs)

print(descriptif_quantitatif.round(2).to_string(index=False))

# Analyse descriptive des variables binaires

print("\n=== ANALYSE DES VARIABLES BINAIRES ===")

variables_binaires = [
    ("frontmatter_valid", df_contenu),
    ("has_scripts", df_composition),
    ("has_references", df_composition)
]

resultats_binaires = []
resultats_taux = []

for variable, population in variables_binaires:

    donnees = population[[variable, "reutilise"]].dropna()

    assert donnees[variable].isin([0, 1]).all()

    # Distribution de la caracteristique par groupe
    for groupe in [0, 1]:

        valeurs = donnees.loc[
            donnees["reutilise"] == groupe, variable
        ]

        resultats_binaires.append({
            "variable": variable,
            "groupe": "Reutilises" if groupe == 1 else "Non reutilises",
            "effectif": len(valeurs),
            "nb_presence": (valeurs == 1).sum(),
            "nb_absence": (valeurs == 0).sum(),
            "presence_pct": (valeurs == 1).mean() * 100,
            "absence_pct": (valeurs == 0).mean() * 100
        })

    # Taux de reutilisation selon la caracteristique
    for modalite in [0, 1]:

        sous_groupe = donnees[
            donnees[variable] == modalite
        ]

        resultats_taux.append({
            "variable": variable,
            "modalite": modalite,
            "effectif": len(sous_groupe),
            "nb_reutilises": sous_groupe["reutilise"].sum(),
            "nb_non_reutilises": (
                sous_groupe["reutilise"] == 0
            ).sum(),
            "taux_reutilisation_pct": (
                sous_groupe["reutilise"].mean() * 100
            )
        })

descriptif_binaire = pd.DataFrame(resultats_binaires)
taux_reutilisation = pd.DataFrame(resultats_taux)

print("\n--- Distribution des caracteristiques par groupe ---")
print(descriptif_binaire.round(2).to_string(index=False))

print("\n--- Taux de reutilisation selon les caracteristiques ---")
print(taux_reutilisation.round(2).to_string(index=False))

# Export des resultats descriptifs

print("\n=== EXPORT DES RESULTATS DESCRIPTIFS ===")

exports = {
    "descriptif_quantitatif.csv": descriptif_quantitatif,
    "descriptif_binaire.csv": descriptif_binaire,
    "taux_reutilisation_caracteristiques.csv": taux_reutilisation
}

for nom_fichier, tableau in exports.items():

    chemin = RQ2_DIR / nom_fichier

    tableau.to_csv(
        chemin,
        index=False,
        sep=";",
        encoding="utf-8-sig"
    )

    print(f"{nom_fichier} : {len(tableau)} lignes")

print("\nAnalyse descriptive terminee.")