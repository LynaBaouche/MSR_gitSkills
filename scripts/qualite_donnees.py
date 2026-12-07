import sqlite3
import pandas as pd
from project_config import RAW_DB_URI

conn = sqlite3.connect(RAW_DB_URI, uri=True)

# 1. Chargement des données

artifacts = pd.read_sql_query("""
    SELECT file_sha,
           repo_full_name,
           path,
           filename,
           location_class,
           dedup_primary,
           body_chars,
           frontmatter_valid,
           has_scripts,
           has_references,
           sibling_count,
           content_fetched,
           content_sha_ok,
           composition_fetched,
           composition_truncated
    FROM artifacts
""", conn)

repos = pd.read_sql_query("""
    SELECT full_name,
           owner,
           stars,
           license,
           created_at,
           is_fork,
           metadata_fetched
    FROM repos
""", conn)

conn.close()

representants = artifacts[
    artifacts["dedup_primary"] == 1
].copy()


# 2. Volumétrie

print("\n=== 1. VOLUMETRIE ===")

print("Nombre d'occurrences :", len(artifacts))
print("Nombre de contenus distincts :",
      artifacts["file_sha"].nunique())
print("Nombre de représentants :", len(representants))
print("Nombre de dépôts :", len(repos))
print("Nombre de propriétaires :", repos["owner"].nunique())


# 3. Unicité

print("\n=== 2. UNICITE ===")

print("Occurrences dupliquées (dépôt, chemin) :",
      artifacts.duplicated(
          subset=["repo_full_name", "path"]
      ).sum())

print("Dépôts dupliqués :",
      repos["full_name"].duplicated().sum())

nb_representants = artifacts.groupby(
    "file_sha"
)["dedup_primary"].sum()

print("Contenus sans représentant :",
      (nb_representants == 0).sum())

print("Contenus avec plusieurs représentants :",
      (nb_representants > 1).sum())


# 4. Intégrité référentielle

print("\n=== 3. INTEGRITE REFERENTIELLE ===")

jointure = artifacts.merge(
    repos,
    left_on="repo_full_name",
    right_on="full_name",
    how="left",
    indicator=True
)

print("Occurrences sans dépôt correspondant :",
      (jointure["_merge"] == "left_only").sum())

print("Occurrences sans propriétaire renseigné :",
      (
          jointure["owner"].isna()
          | jointure["owner"].fillna("").str.strip().eq("")
      ).sum())


# 5. Complétude

print("\n=== 4. COMPLETUDE ===")

def audit_manquants(df):
    return pd.DataFrame({
        "nb_manquants": df.isna().sum(),
        "pct_manquants": (
            df.isna().mean() * 100
        ).round(2)
    })

print("\nToutes les occurrences :")
print(audit_manquants(artifacts))

print("\nReprésentants uniquement :")
print(audit_manquants(representants))

print("\nDépôts :")
print(audit_manquants(repos))


# 6. Validité des variables

print("\n=== 5. VALIDITE DES VARIABLES ===")

colonnes_binaires = [
    "dedup_primary",
    "frontmatter_valid",
    "has_scripts",
    "has_references",
    "content_fetched",
    "composition_fetched",
    "composition_truncated"
]

for colonne in colonnes_binaires:
    invalides = (
        artifacts[colonne].notna()
        & ~artifacts[colonne].isin([0, 1])
    ).sum()

    print(colonne, "- valeurs hors domaine :", invalides)

print("Valeurs négatives de body_chars :",
      (representants["body_chars"] < 0).sum())

print("Valeurs négatives de sibling_count :",
      (representants["sibling_count"] < 0).sum())

print("Nombre d'étoiles négatif :",
      (repos["stars"] < 0).sum())


# 7. Intégrité des contenus

print("\n=== 6. INTEGRITE DES CONTENUS ===")

print("\nRécupération du contenu :")
print(representants["content_fetched"]
      .value_counts(dropna=False))

print("\nVérification du hash :")
print(representants["content_sha_ok"]
      .value_counts(dropna=False))

print("\nRécupération des métadonnées des dépôts :")
print(repos["metadata_fetched"]
      .value_counts(dropna=False))


# 8. Composition des skills

print("\n=== 7. COMPOSITION DES SKILLS ===")

print("\nComposition récupérée :")
print(representants["composition_fetched"]
      .value_counts(dropna=False))

print("\nComposition tronquée :")
print(representants["composition_truncated"]
      .value_counts(dropna=False))

composition_complete = (
    (representants["composition_fetched"] == 1)
    & (representants["composition_truncated"] == 0)
)

print("\nNombre de compositions complètes :",
      composition_complete.sum())

print("Nombre de compositions incomplètes :",
      (~composition_complete).sum())


# 9. Distribution des caractéristiques RQ2

print("\n=== 8. CARACTERISTIQUES DES SKILLS ===")

for colonne in [
    "frontmatter_valid",
    "has_scripts",
    "has_references"
]:
    print("\nDistribution de", colonne)
    print(representants[colonne]
          .value_counts(dropna=False))

print("\nStatistiques descriptives :")
print(representants[
    ["body_chars", "sibling_count"]
].describe())

# 10. Contrôles complémentaires

print("\n=== 9. CONTROLES COMPLEMENTAIRES ===")

colonnes = [
    "stars",
    "license",
    "created_at",
    "is_fork"
]

print("\nDépôts avec au moins une métadonnée manquante :")
print(repos[colonnes].isna().any(axis=1).sum())

print("\nDépôts avec les quatre métadonnées manquantes :")
print(repos[colonnes].isna().all(axis=1).sum())

print("\nDistribution de is_fork :")
print(repos["is_fork"].value_counts(dropna=False))

print("\nOccurrences avec statut fork inconnu :")
print(jointure["is_fork"].isna().sum())

print("\nContenus concernés par un statut fork inconnu :")
print(
    jointure.loc[
        jointure["is_fork"].isna(), "file_sha"
    ].nunique()
)

print("\nContenus présents dans au moins un fork :")
print(
    jointure.loc[
        jointure["is_fork"] == 1, "file_sha"
    ].nunique()
)

print("\nDistribution de content_sha_ok :")
print(artifacts["content_sha_ok"].value_counts(dropna=False))


# 11. Intégrité de la table artifact_siblings

print("\n=== 10. INTEGRITE DES ENTREES ANNEXES ===")

conn = sqlite3.connect(RAW_DB_URI, uri=True)

siblings = pd.read_sql_query("""
    SELECT repo_full_name,
           artifact_path,
           entry_name,
           entry_type,
           entry_size
    FROM artifact_siblings
""", conn)

conn.close()

jointure_siblings = siblings.merge(
    artifacts[["repo_full_name", "path", "dedup_primary"]],
    left_on=["repo_full_name", "artifact_path"],
    right_on=["repo_full_name", "path"],
    how="left",
    indicator=True
)

print("Nombre d'entrées annexes :", len(siblings))

print("Entrées sans occurrence correspondante :",
      (jointure_siblings["_merge"] == "left_only").sum())

print("\nReprésentativité des occurrences associées :")
print(
    jointure_siblings["dedup_primary"]
    .value_counts(dropna=False)
)

print("\nTypes d'entrées annexes :")
print(siblings["entry_type"].value_counts(dropna=False))

print("\nTailles négatives :")
print((siblings["entry_size"] < 0).sum())