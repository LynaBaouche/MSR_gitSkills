import sqlite3
import pandas as pd

from project_config import RAW_DB_URI, CLEAN_DB_PATH, RESULTS_DIR


# 1. Paramètres méthodologiques

SEUIL_AGREGATEUR = 100
SEUILS_SENSIBILITE = [50, 200]


# 2. Chargement des données sources

with sqlite3.connect(RAW_DB_URI, uri=True) as conn:

    artifacts = pd.read_sql_query("""
        SELECT repo_full_name,
               path,
               filename,
               location_class,
               file_sha,
               discovered_at,
               content,
               content_fetched,
               content_sha_ok,
               dedup_primary,
               name,
               description,
               body_chars,
               frontmatter_valid,
               composition_fetched,
               composition_truncated,
               has_scripts,
               has_references,
               sibling_count,
               sibling_bytes
        FROM artifacts
    """, conn)

    repos = pd.read_sql_query("""
        SELECT full_name,
               owner,
               stars,
               forks,
               is_fork,
               language,
               license,
               description,
               created_at,
               pushed_at,
               metadata_fetched
        FROM repos
    """, conn)

    siblings = pd.read_sql_query("""
        SELECT repo_full_name,
               artifact_path,
               entry_name,
               entry_type,
               entry_size
        FROM artifact_siblings
    """, conn)


# 3. Bilan initial

print("\n=== DONNEES SOURCES ===")

print("Dimensions artifacts :", artifacts.shape)
print("Dimensions repos :", repos.shape)
print("Dimensions siblings :", siblings.shape)

print("Nombre de contenus distincts :",
      artifacts["file_sha"].nunique())

print("Nombre de représentants :",
      (artifacts["dedup_primary"] == 1).sum())

# 4. Sélection des contenus exploitables

representants = artifacts[
    artifacts["dedup_primary"] == 1
].copy()

# Vérification de l'unicité des représentants

assert representants["file_sha"].is_unique, \
    "Plusieurs représentants pour un même contenu"

assert set(representants["file_sha"]) == set(artifacts["file_sha"]), \
    "Certains contenus ne possèdent pas de représentant"


# Sélection des représentants exploitables

representants_valides = representants[
    (representants["content_fetched"] == 1)
    & (representants["content_sha_ok"].isin([1, 2]))
    & (representants["content"].notna())
].copy()


# Conservation de toutes les occurrences associées

artifacts_valides = artifacts[
    artifacts["file_sha"].isin(
        representants_valides["file_sha"]
    )
].copy()


# Identification des contenus réparés

representants_valides["contenu_repare"] = (
    representants_valides["content_sha_ok"] == 2
).astype(int)


# Bilan de la sélection

print("\n=== SELECTION DES CONTENUS EXPLOITABLES ===")

print("Contenus distincts avant sélection :",
      len(representants))

print("Contenus vérifiés :",
      (representants_valides["content_sha_ok"] == 1).sum())

print("Contenus réparés :",
      representants_valides["contenu_repare"].sum())

print("Contenus retenus :",
      len(representants_valides))

print("Contenus exclus :",
      len(representants) - len(representants_valides))

print("Occurrences avant sélection :",
      len(artifacts))

print("Occurrences retenues :",
      len(artifacts_valides))

print("Occurrences exclues :",
      len(artifacts) - len(artifacts_valides))

# 5. Enrichissement des dépôts

assert repos["full_name"].is_unique, \
    "Identifiants de dépôts non uniques"

assert artifacts_valides["repo_full_name"].isin(
    repos["full_name"]
).all(), "Certaines occurrences n'ont pas de dépôt associé"


# Calcul du nombre de contenus et d'occurrences par dépôt

statistiques_depots = artifacts_valides.groupby(
    "repo_full_name"
).agg(
    nb_contenus_distincts=("file_sha", "nunique"),
    nb_occurrences=("file_sha", "size")
).reset_index()


# Enrichissement des métadonnées des dépôts

repositories = repos.merge(
    statistiques_depots,
    left_on="full_name",
    right_on="repo_full_name",
    how="left",
    validate="one_to_one"
).drop(columns="repo_full_name")

colonnes_effectifs = [
    "nb_contenus_distincts",
    "nb_occurrences"
]

repositories[colonnes_effectifs] = (
    repositories[colonnes_effectifs]
    .fillna(0)
    .astype(int)
)


# Identification des agrégateurs potentiels

repositories["agregateur"] = (
    repositories["nb_contenus_distincts"]
    > SEUIL_AGREGATEUR
).astype(int)


# Seuils pour les analyses de sensibilité

for seuil in SEUILS_SENSIBILITE:

    repositories[f"agregateur_{seuil}"] = (
        repositories["nb_contenus_distincts"] > seuil
    ).astype(int)


# Identification des statuts fork inconnus

repositories["fork_inconnu"] = (
    repositories["is_fork"].isna()
).astype(int)


# Bilan de l'enrichissement

print("\n=== ENRICHISSEMENT DES DEPOTS ===")

print("Nombre de dépôts :", len(repositories))

print("Nombre de propriétaires distincts :",
      repositories["owner"].nunique())

print("Nombre de forks identifiés :",
      (repositories["is_fork"] == 1).sum())

print("Nombre de statuts fork inconnus :",
      repositories["fork_inconnu"].sum())

print("Agrégateurs potentiels (seuil 100) :",
      repositories["agregateur"].sum())

print("Agrégateurs potentiels (seuil 50) :",
      repositories["agregateur_50"].sum())

print("Agrégateurs potentiels (seuil 200) :",
      repositories["agregateur_200"].sum())

print("Occurrences dans les agrégateurs potentiels :",
      repositories.loc[
          repositories["agregateur"] == 1,
          "nb_occurrences"
      ].sum())

print("Dimensions repositories :", repositories.shape)

# 6. Construction de la table occurrences

occurrences = artifacts_valides.merge(
    repositories[
        [
            "full_name",
            "owner",
            "is_fork",
            "fork_inconnu",
            "agregateur",
            "agregateur_50",
            "agregateur_200"
        ]
    ],
    left_on="repo_full_name",
    right_on="full_name",
    how="left",
    validate="many_to_one"
).drop(columns="full_name")


# Association du contenu représentatif à chaque occurrence

contenus_reference = representants_valides.set_index(
    "file_sha"
)["content"]

occurrences["content_reference"] = (
    occurrences["file_sha"].map(contenus_reference)
)


# Identification des contenus réparés

contenus_repares = representants_valides.set_index(
    "file_sha"
)["contenu_repare"]

occurrences["contenu_repare"] = (
    occurrences["file_sha"].map(contenus_repares)
)


# Contrôles de cohérence

assert len(occurrences) == len(artifacts_valides), \
    "Modification du nombre d'occurrences après jointure"

assert not occurrences.duplicated(
    subset=["repo_full_name", "path"]
).any(), "Occurrences dupliquées"

assert occurrences["owner"].notna().all(), \
    "Certaines occurrences n'ont pas de propriétaire"

assert occurrences["content_reference"].notna().all(), \
    "Certaines occurrences n'ont pas de contenu de référence"

assert occurrences["agregateur"].notna().all(), \
    "Certaines occurrences n'ont pas de statut agrégateur"


# Bilan de la construction

print("\n=== CONSTRUCTION DE LA TABLE OCCURRENCES ===")

print("Dimensions occurrences :", occurrences.shape)

print("Nombre d'occurrences :", len(occurrences))

print("Nombre de contenus distincts :",
      occurrences["file_sha"].nunique())

print("Nombre de dépôts distincts :",
      occurrences["repo_full_name"].nunique())

print("Nombre de propriétaires distincts :",
      occurrences["owner"].nunique())

print("Occurrences dans les agrégateurs potentiels :",
      occurrences["agregateur"].sum())

print("Occurrences avec statut fork inconnu :",
      occurrences["fork_inconnu"].sum())

print("Occurrences sans contenu de référence :",
      occurrences["content_reference"].isna().sum())

print("Occurrences dupliquées :",
      occurrences.duplicated(
          subset=["repo_full_name", "path"]
      ).sum())

# 7. Calcul des indicateurs de réutilisation

indicateurs = occurrences.groupby("file_sha").agg(
    nb_occurrences=("file_sha", "size"),
    nb_repos=("repo_full_name", "nunique"),
    nb_proprietaires=("owner", "nunique"),
    dans_un_agregateur=("agregateur", "max"),
    fork_inconnu_present=("fork_inconnu", "max")
).reset_index()


# Réutilisation entre dépôts distincts

indicateurs["reutilise_inter_repo"] = (
    indicateurs["nb_repos"] >= 2
).astype(int)


# Définition principale de la réutilisation

indicateurs["reutilise"] = (
    indicateurs["nb_proprietaires"] >= 2
).astype(int)


# Analyse de sensibilité aux agrégateurs

for seuil in [SEUIL_AGREGATEUR] + SEUILS_SENSIBILITE:

    colonne_agregateur = (
        "agregateur"
        if seuil == SEUIL_AGREGATEUR
        else f"agregateur_{seuil}"
    )

    hors_agregateurs = occurrences[
        occurrences[colonne_agregateur] == 0
    ]

    statistiques = hors_agregateurs.groupby(
        "file_sha"
    ).agg(
        nb_occurrences=("file_sha", "size"),
        nb_repos=("repo_full_name", "nunique"),
        nb_proprietaires=("owner", "nunique")
    ).add_suffix(
        f"_hors_agregateurs_{seuil}"
    ).reset_index()

    indicateurs = indicateurs.merge(
        statistiques,
        on="file_sha",
        how="left",
        validate="one_to_one"
    )

    colonnes = [
        f"nb_occurrences_hors_agregateurs_{seuil}",
        f"nb_repos_hors_agregateurs_{seuil}",
        f"nb_proprietaires_hors_agregateurs_{seuil}"
    ]

    indicateurs[colonnes] = (
        indicateurs[colonnes].fillna(0).astype(int)
    )

    colonne_nb = f"nb_proprietaires_hors_agregateurs_{seuil}"

    # Contenus encore observables après exclusion

    indicateurs[f"observable_hors_agregateurs_{seuil}"] = (
        indicateurs[colonne_nb] > 0
    ).astype(int)

    # Réutilisation hors agrégateurs

    colonne_reutilise = f"reutilise_hors_agregateurs_{seuil}"

    indicateurs[colonne_reutilise] = (
        indicateurs[colonne_nb] >= 2
    ).astype("Int64")

    # Un contenu absent n'est pas un contenu non réutilisé

    indicateurs.loc[
        indicateurs[colonne_nb] == 0,
        colonne_reutilise
    ] = pd.NA


# Analyse de sensibilité aux statuts fork inconnus

forks_connus = occurrences[
    occurrences["is_fork"] == 0
]

nb_proprietaires_forks_connus = (
    forks_connus.groupby("file_sha")["owner"]
    .nunique()
)

indicateurs["nb_proprietaires_non_forks_connus"] = (
    indicateurs["file_sha"]
    .map(nb_proprietaires_forks_connus)
    .fillna(0)
    .astype(int)
)

indicateurs["reutilise_non_forks_connus"] = (
    indicateurs["nb_proprietaires_non_forks_connus"] >= 2
).astype("Int64")

indicateurs.loc[
    indicateurs["nb_proprietaires_non_forks_connus"] == 0,
    "reutilise_non_forks_connus"
] = pd.NA


# Bilan des indicateurs de réutilisation

print("\n=== INDICATEURS DE REUTILISATION ===")

print("Nombre de contenus distincts :", len(indicateurs))

print("Contenus présents dans plusieurs dépôts :",
      indicateurs["reutilise_inter_repo"].sum())

print("Contenus présents chez plusieurs propriétaires :",
      indicateurs["reutilise"].sum())

print("Taux de réutilisation principal :",
      round(indicateurs["reutilise"].mean() * 100, 2), "%")

print("Contenus présents dans un agrégateur potentiel :",
      indicateurs["dans_un_agregateur"].sum())

print("Contenus concernés par un statut fork inconnu :",
      indicateurs["fork_inconnu_present"].sum())


# Bilan des analyses de sensibilité

print("\n=== SENSIBILITE AUX AGREGATEURS ===")

for seuil in [50, 100, 200]:

    variable = indicateurs[
        f"reutilise_hors_agregateurs_{seuil}"
    ]

    print("\nSeuil :", seuil)

    print("Contenus encore observables :",
          variable.notna().sum())

    print("Contenus absents après exclusion :",
          variable.isna().sum())

    print("Contenus réutilisés :", variable.sum())

    print("Contenus non réutilisés :",
          (variable == 0).sum())

    print("Taux de réutilisation :",
          round(variable.mean() * 100, 2), "%")


print("\n=== SENSIBILITE AUX STATUTS FORK INCONNUS ===")

variable = indicateurs["reutilise_non_forks_connus"]

print("Contenus encore observables :",
      variable.notna().sum())

print("Contenus absents après exclusion :",
      variable.isna().sum())

print("Contenus réutilisés :", variable.sum())

print("Taux de réutilisation :",
      round(variable.mean() * 100, 2), "%")

# 8. Construction de la table skills

skills = representants_valides[
    [
        "file_sha",
        "repo_full_name",
        "path",
        "location_class",
        "discovered_at",
        "name",
        "description",
        "content",
        "body_chars",
        "frontmatter_valid",
        "content_fetched",
        "content_sha_ok",
        "contenu_repare",
        "composition_fetched",
        "composition_truncated",
        "has_scripts",
        "has_references",
        "sibling_count",
        "sibling_bytes"
    ]
].copy()


# Identification du dépôt et du chemin de référence

skills = skills.rename(columns={
    "repo_full_name": "depot_reference",
    "path": "chemin_reference"
})


# Association des indicateurs de réutilisation

skills = skills.merge(
    indicateurs,
    on="file_sha",
    how="left",
    validate="one_to_one"
)


# Identification des compositions complètes

skills["composition_complete"] = (
    (skills["composition_fetched"] == 1)
    & (skills["composition_truncated"] == 0)
).astype(int)


# Métadonnées du dépôt de référence

metadonnees_reference = repositories[
    [
        "full_name",
        "owner",
        "stars",
        "forks",
        "is_fork",
        "fork_inconnu",
        "language",
        "license",
        "created_at",
        "pushed_at",
        "metadata_fetched",
        "agregateur",
        "agregateur_50",
        "agregateur_200"
    ]
].copy()

metadonnees_reference = metadonnees_reference.rename(
    columns={
        "full_name": "depot_reference",
        "owner": "proprietaire_reference",
        "stars": "etoiles_reference",
        "forks": "nb_forks_reference",
        "is_fork": "is_fork_reference",
        "fork_inconnu": "fork_inconnu_reference",
        "language": "langage_reference",
        "license": "licence_reference",
        "created_at": "creation_depot_reference",
        "pushed_at": "derniere_activite_reference",
        "metadata_fetched": "metadata_fetched_reference",
        "agregateur": "agregateur_reference",
        "agregateur_50": "agregateur_50_reference",
        "agregateur_200": "agregateur_200_reference"
    }
)

skills = skills.merge(
    metadonnees_reference,
    on="depot_reference",
    how="left",
    validate="many_to_one"
)


# Calcul de l'ancienneté du dépôt de référence

date_creation = pd.to_datetime(
    skills["creation_depot_reference"],
    errors="coerce",
    utc=True
)

date_decouverte = pd.to_datetime(
    skills["discovered_at"],
    errors="coerce",
    utc=True
)

skills["age_depot_jours"] = (
    date_decouverte - date_creation
).dt.total_seconds() / 86400

skills.loc[
    skills["age_depot_jours"] < 0,
    "age_depot_jours"
] = float("nan")


# Contrôles de cohérence

assert skills["file_sha"].is_unique, \
    "Contenus dupliqués dans la table skills"

assert len(skills) == len(representants_valides), \
    "Perte de contenus après jointure"

assert skills["reutilise"].notna().all(), \
    "Indicateurs de réutilisation manquants"


# Bilan de la construction

print("\n=== CONSTRUCTION DE LA TABLE SKILLS ===")

print("Dimensions skills :", skills.shape)

print("Nombre de contenus distincts :",
      skills["file_sha"].nunique())

print("Contenus réutilisés :",
      skills["reutilise"].sum())

print("Contenus non réutilisés :",
      (skills["reutilise"] == 0).sum())

print("Compositions complètes :",
      skills["composition_complete"].sum())

print("Compositions incomplètes :",
      (skills["composition_complete"] == 0).sum())

print("Représentants dans un agrégateur potentiel :",
      skills["agregateur_reference"].sum())


# Valeurs manquantes des variables principales

print("\n=== VALEURS MANQUANTES RQ2 ===")

colonnes_rq2 = [
    "body_chars",
    "frontmatter_valid",
    "has_scripts",
    "has_references",
    "sibling_count"
]

print(skills[colonnes_rq2].isna().sum())


print("\n=== VALEURS MANQUANTES RQ3 ===")

colonnes_rq3 = [
    "licence_reference",
    "etoiles_reference",
    "age_depot_jours"
]

print(skills[colonnes_rq3].isna().sum())


print("\n=== ANCIENNETE DU DEPOT DE REFERENCE ===")

print(skills["age_depot_jours"].describe())
# 9. Verification des dates

print("\n=== CONTROLE DES DATES ===")

print("Dates de création manquantes :",
      skills["creation_depot_reference"].isna().sum())

print("Dates de découverte manquantes :",
      skills["discovered_at"].isna().sum())


# Vérification des erreurs de conversion

creation_non_convertible = (
    skills["creation_depot_reference"].notna()
    & date_creation.isna()
)

decouverte_non_convertible = (
    skills["discovered_at"].notna()
    & date_decouverte.isna()
)

print("Dates de création non convertibles :",
      creation_non_convertible.sum())

print("Dates de découverte non convertibles :",
      decouverte_non_convertible.sum())


# Vérification de la cohérence chronologique

dates_incoherentes = date_decouverte < date_creation

print("Dates de découverte antérieures à la création :",
      dates_incoherentes.sum())


# Affichage des cas problématiques

problemes_dates = skills[
    skills["age_depot_jours"].isna()
]

print("\n=== EXEMPLES DE DATES PROBLEMATIQUES ===")

print(problemes_dates[
    [
        "depot_reference",
        "creation_depot_reference",
        "discovered_at",
        "age_depot_jours"
    ]
].head(15).to_string(index=False))

skills["date_creation_manquante"] = (
    skills["creation_depot_reference"].isna()
).astype(int)

skills["dates_incoherentes"] = (
    dates_incoherentes
).astype(int)

# 10. Vérification des métriques de composition

# Comptage des entrées annexes par occurrence

statistiques_annexes = siblings.groupby(
    ["repo_full_name", "artifact_path"]
).agg(
    nb_entrees_annexes=("entry_type", "size"),
    nb_fichiers_annexes=(
        "entry_type",
        lambda x: (x == "file").sum()
    ),
    nb_repertoires_annexes=(
        "entry_type",
        lambda x: (x == "dir").sum()
    )
).reset_index()


# Association aux occurrences représentatives

statistiques_annexes = statistiques_annexes.rename(
    columns={
        "repo_full_name": "depot_reference",
        "artifact_path": "chemin_reference"
    }
)

skills = skills.merge(
    statistiques_annexes,
    on=["depot_reference", "chemin_reference"],
    how="left",
    validate="one_to_one"
)


# Sélection des compositions complètes

masque_complet = skills["composition_complete"] == 1

colonnes_annexes = [
    "nb_entrees_annexes",
    "nb_fichiers_annexes",
    "nb_repertoires_annexes"
]


# Une composition complète sans entrée annexe
# correspond à un effectif nul

skills.loc[masque_complet, colonnes_annexes] = (
    skills.loc[masque_complet, colonnes_annexes]
    .fillna(0)
)


# Comparaison avec sibling_count

compositions_completes = skills[
    masque_complet
].copy()

print("\n=== VERIFICATION DES METRIQUES DE COMPOSITION ===")

print("Compositions complètes :",
      len(compositions_completes))

print("Correspondances sibling_count / entrées :",
      (
          compositions_completes["sibling_count"]
          == compositions_completes["nb_entrees_annexes"]
      ).sum())

print("Correspondances sibling_count / fichiers :",
      (
          compositions_completes["sibling_count"]
          == compositions_completes["nb_fichiers_annexes"]
      ).sum())

print("Correspondances sibling_count / répertoires :",
      (
          compositions_completes["sibling_count"]
          == compositions_completes["nb_repertoires_annexes"]
      ).sum())


# Identification des éventuels écarts

ecarts = compositions_completes[
    compositions_completes["sibling_count"]
    != compositions_completes["nb_entrees_annexes"]
]

print("Ecarts entre sibling_count et entrées :",
      len(ecarts))

print("\n=== EXEMPLES D'ECARTS ===")

print(ecarts[
    [
        "file_sha",
        "sibling_count",
        "nb_entrees_annexes",
        "nb_fichiers_annexes",
        "nb_repertoires_annexes"
    ]
].head(10).to_string(index=False))


# Statistiques descriptives

print("\n=== STATISTIQUES DES ANNEXES ===")

print(compositions_completes[
    [
        "sibling_count",
        "nb_entrees_annexes",
        "nb_fichiers_annexes",
        "nb_repertoires_annexes"
    ]
].describe())


print("\nCompositions complètes sans fichiers annexes :",
      (
          compositions_completes["nb_fichiers_annexes"] == 0
      ).sum())

print("Compositions complètes avec fichiers annexes :",
      (
          compositions_completes["nb_fichiers_annexes"] > 0
      ).sum())

# 11. Controles finaux de coherence

print("\n=== CONTROLES FINAUX ===")


# Unicite des identifiants

assert skills["file_sha"].is_unique

assert repositories["full_name"].is_unique

assert not occurrences.duplicated(
    subset=["repo_full_name", "path"]
).any()

print("Unicite des identifiants : OK")


# Conservation des effectifs

assert len(skills) == len(representants_valides)

assert len(occurrences) == len(artifacts_valides)

assert len(repositories) == len(repos)

print("Conservation des effectifs : OK")


# Integrite referentielle

assert set(occurrences["file_sha"]) == set(
    skills["file_sha"]
)

assert occurrences["repo_full_name"].isin(
    repositories["full_name"]
).all()

assert skills["depot_reference"].isin(
    repositories["full_name"]
).all()

print("Integrite referentielle : OK")


# Coherence des indicateurs de reutilisation

assert skills["nb_occurrences"].sum() == len(
    occurrences
)

assert (skills["nb_proprietaires"] >= 1).all()

assert (
    skills["nb_proprietaires"] <= skills["nb_repos"]
).all()

assert (
    skills["nb_repos"] <= skills["nb_occurrences"]
).all()

assert (
    skills["reutilise"]
    == (skills["nb_proprietaires"] >= 2).astype(int)
).all()

assert (
    skills["reutilise_inter_repo"]
    == (skills["nb_repos"] >= 2).astype(int)
).all()

print("Indicateurs de reutilisation : OK")


# Coherence des analyses de sensibilite

for seuil in [50, 100, 200]:

    nb_proprietaires = skills[
        f"nb_proprietaires_hors_agregateurs_{seuil}"
    ]

    reutilisation = skills[
        f"reutilise_hors_agregateurs_{seuil}"
    ]

    observables = nb_proprietaires > 0

    assert (
        nb_proprietaires <= skills["nb_proprietaires"]
    ).all()

    assert reutilisation[~observables].isna().all()

    assert reutilisation[observables].notna().all()

    assert (
        reutilisation[observables]
        == (nb_proprietaires[observables] >= 2)
    ).all()

    assert (
        reutilisation[observables]
        <= skills.loc[observables, "reutilise"]
    ).all()

print("Analyses de sensibilite : OK")


# Coherence des compositions completes

completes = skills[
    skills["composition_complete"] == 1
]

assert completes[
    [
        "has_scripts",
        "has_references",
        "sibling_count",
        "nb_fichiers_annexes"
    ]
].notna().all().all()

assert (
    completes["sibling_count"]
    == completes["nb_fichiers_annexes"]
).all()

assert (
    completes["nb_entrees_annexes"]
    == completes["nb_fichiers_annexes"]
    + completes["nb_repertoires_annexes"]
).all()

print("Metriques de composition : OK")


# Coherence des anciennetes

assert (
    skills["age_depot_jours"].dropna() >= 0
).all()

assert skills.loc[
    skills["dates_incoherentes"] == 1,
    "age_depot_jours"
].isna().all()

print("Coherence des anciennetes : OK")


# Bilan final

print("\n=== DIMENSIONS FINALES ===")

print("repositories :", repositories.shape)
print("occurrences :", occurrences.shape)
print("skills :", skills.shape)

print("\nTous les controles sont valides.")

# 12. Generation de la base SQLite commune

print("\n=== GENERATION DE LA BASE COMMUNE ===")

CLEAN_DB_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

# Creation d'une base temporaire

temp_db_path = CLEAN_DB_PATH.with_suffix(".tmp.db")

if temp_db_path.exists():
    temp_db_path.unlink()


with sqlite3.connect(temp_db_path) as conn:

    # Export des trois tables

    repositories.to_sql(
        "repositories",
        conn,
        if_exists="fail",
        index=False
    )

    occurrences.to_sql(
        "occurrences",
        conn,
        if_exists="fail",
        index=False
    )

    skills.to_sql(
        "skills",
        conn,
        if_exists="fail",
        index=False
    )


    # Creation des index uniques

    conn.execute("""
        CREATE UNIQUE INDEX idx_repositories_full_name
        ON repositories(full_name)
    """)

    conn.execute("""
        CREATE UNIQUE INDEX idx_occurrences_unique
        ON occurrences(repo_full_name, path)
    """)

    conn.execute("""
        CREATE UNIQUE INDEX idx_skills_file_sha
        ON skills(file_sha)
    """)


    # Index pour optimiser les requetes

    conn.execute("""
        CREATE INDEX idx_occurrences_file_sha
        ON occurrences(file_sha)
    """)

    conn.execute("""
        CREATE INDEX idx_occurrences_owner
        ON occurrences(owner)
    """)

    conn.execute("""
        CREATE INDEX idx_skills_depot_reference
        ON skills(depot_reference)
    """)

    conn.execute("""
        CREATE INDEX idx_skills_reutilise
        ON skills(reutilise)
    """)

    conn.commit()


    # Verification des effectifs apres export

    tables = {
        "repositories": len(repositories),
        "occurrences": len(occurrences),
        "skills": len(skills)
    }

    for table, effectif_attendu in tables.items():

        effectif = conn.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

        assert effectif == effectif_attendu, (
            f"Effectif incorrect pour {table}"
        )

        print(f"Table {table} : {effectif} lignes")


    # Verification des valeurs NULL apres export

    nb_absents = conn.execute("""
        SELECT COUNT(*)
        FROM skills
        WHERE reutilise_hors_agregateurs_100 IS NULL
    """).fetchone()[0]

    assert nb_absents == skills[
        "reutilise_hors_agregateurs_100"
    ].isna().sum()

    print("Conservation des valeurs NULL : OK")


    # Verification de l'integrite SQLite

    integrite = conn.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    assert integrite == "ok", (
        "Erreur d'integrite SQLite"
    )

    print("Integrite SQLite : OK")


# Remplacement de la base uniquement apres validation

conn.close()



temp_db_path.replace(CLEAN_DB_PATH)


print("\nBase commune generee avec succes.")

print("Emplacement :", CLEAN_DB_PATH)

print(
    "Taille de la base :",
    round(CLEAN_DB_PATH.stat().st_size / (1024 ** 2), 2),
    "Mo"
)

# 13. Production du bilan de preparation

bilan = [
    ("Occurrences initiales", len(artifacts)),
    ("Occurrences retenues", len(occurrences)),
    ("Occurrences exclues", len(artifacts) - len(occurrences)),

    ("Contenus distincts initiaux", artifacts["file_sha"].nunique()),
    ("Contenus distincts retenus", len(skills)),
    ("Contenus exclus", len(representants) - len(skills)),

    ("Contenus verifies", (skills["content_sha_ok"] == 1).sum()),
    ("Contenus repares", skills["contenu_repare"].sum()),

    ("Depots", len(repositories)),
    ("Proprietaires distincts", repositories["owner"].nunique()),

    ("Forks identifies", (repositories["is_fork"] == 1).sum()),
    ("Statuts fork inconnus", repositories["fork_inconnu"].sum()),

    ("Agregateurs potentiels", repositories["agregateur"].sum()),
    ("Occurrences dans les agregateurs", occurrences["agregateur"].sum()),
    ("Contenus dans les agregateurs", skills["dans_un_agregateur"].sum()),

    ("Contenus reutilises entre depots", skills["reutilise_inter_repo"].sum()),
    ("Contenus reutilises entre proprietaires", skills["reutilise"].sum()),
    ("Contenus non reutilises", (skills["reutilise"] == 0).sum()),

    ("Compositions completes", skills["composition_complete"].sum()),
    ("Compositions incompletes", (skills["composition_complete"] == 0).sum()),
    ("Compositions non collectees", (skills["composition_fetched"] == 0).sum()),
    ("Compositions tronquees", (skills["composition_truncated"] == 1).sum()),

    ("Dates de creation manquantes", skills["date_creation_manquante"].sum()),
    ("Dates incoherentes", skills["dates_incoherentes"].sum()),
    ("Anciennetes manquantes", skills["age_depot_jours"].isna().sum()),

    ("Licences manquantes", skills["licence_reference"].isna().sum()),
    ("Etoiles manquantes", skills["etoiles_reference"].isna().sum())
]


# Ajout des analyses de sensibilite

for seuil in [50, 100, 200]:

    colonne = skills[f"reutilise_hors_agregateurs_{seuil}"]

    bilan.extend([
        (
            f"Contenus observables hors agregateurs {seuil}",
            colonne.notna().sum()
        ),
        (
            f"Contenus absents hors agregateurs {seuil}",
            colonne.isna().sum()
        ),
        (
            f"Contenus reutilises hors agregateurs {seuil}",
            (colonne == 1).sum()
        )
    ])


# Construction du DataFrame

bilan_df = pd.DataFrame(
    bilan,
    columns=["indicateur", "effectif"]
)


# Export du bilan

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

bilan_path = RESULTS_DIR / "bilan_preparation.csv"

bilan_df.to_csv(
    bilan_path,
    index=False,
    encoding="utf-8-sig",
    sep=";"
)

print("\n=== BILAN DE PREPARATION ===")

print(bilan_df.to_string(index=False))

print("\nBilan enregistre :", bilan_path)

print("\nPreparation commune terminee avec succes.")