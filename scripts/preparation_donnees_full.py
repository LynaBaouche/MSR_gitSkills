import re
import hashlib
import sqlite3
import duckdb
import numpy as np
import pandas as pd
from pathlib import Path
from huggingface_hub import HfApi
from project_config import RESULTS_DIR

# 1. Paramètres méthodologiques
REPO_ID = "mvaccargiu/gitskills"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FULL_CLEAN_DB_PATH = DATA_DIR / "cleaned_skills_full.db"
TEMP_DUCKDB_PATH = DATA_DIR / "temp_gitskills.duckdb"
CACHE_NORM_PATH = DATA_DIR / "norm_map_cache.parquet"

SEUIL_AGREGATEUR = 100
SEUILS_SENSIBILITE = [50, 200, 500, 1000]

DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# 2. Découverte des partitions Parquet sur Hugging Face
print(f"=== 1. CONNEXION AU DEPOT HUGGING FACE ({REPO_ID}) ===")
api = HfApi()
all_files = api.list_repo_files(repo_id=REPO_ID, repo_type="dataset")
parquet_files = [f for f in all_files if f.endswith(".parquet")]

def hf_uris(table_name: str) -> list[str]:
    matched = [
        f"hf://datasets/{REPO_ID}/{f}"
        for f in parquet_files
        if f"/{table_name}/" in f"/{f}" or f.startswith(f"{table_name}-") or f.startswith(f"data/{table_name}")
    ]
    if not matched:
        raise FileNotFoundError(f"Aucun fichier Parquet trouvé pour '{table_name}' parmi : {parquet_files}")
    return matched

uris_artifacts = hf_uris("artifacts")
uris_repos = hf_uris("repos")
uris_siblings = hf_uris("artifact_siblings")
print(f"Partitions -> artifacts: {len(uris_artifacts)}, repos: {len(uris_repos)}, siblings: {len(uris_siblings)}")

# 3. Traitement sur disque via DuckDB (économise la RAM sur siblings et artifacts)
if TEMP_DUCKDB_PATH.exists():
    TEMP_DUCKDB_PATH.unlink()

con_duck = duckdb.connect(str(TEMP_DUCKDB_PATH))
con_duck.execute("SET memory_limit='4GB';")
con_duck.execute("SET threads=4;")

print("\n=== 2. CHARGEMENT ET AGREGATION SQL SUR DISQUE (SANS TEXTE BRUT) ===")
repos = con_duck.execute(f"""
    SELECT full_name, owner, stars, forks, is_fork, language, license,
           description, created_at, pushed_at, metadata_fetched
    FROM read_parquet({uris_repos})
""").df()

# Agrégation des 7,26M lignes de artifact_siblings directement dans DuckDB (évite de charger en RAM)
statistiques_annexes = con_duck.execute(f"""
    SELECT repo_full_name AS depot_reference,
           artifact_path AS chemin_reference,
           COUNT(*) AS nb_entrees_annexes,
           SUM(CASE WHEN entry_type = 'file' THEN 1 ELSE 0 END) AS nb_fichiers_annexes,
           SUM(CASE WHEN entry_type = 'dir' THEN 1 ELSE 0 END) AS nb_repertoires_annexes
    FROM read_parquet({uris_siblings})
    GROUP BY repo_full_name, artifact_path
""").df()

# Chargement des métadonnées artifacts (sans la colonne lourde 'content')
artifacts = con_duck.execute(f"""
    SELECT repo_full_name, path, filename, location_class, file_sha,
           discovered_at, content_fetched, content_sha_ok, dedup_primary,
           name, description, body_chars, frontmatter_valid,
           composition_fetched, composition_truncated,
           has_scripts, has_references, sibling_count, sibling_bytes
    FROM read_parquet({uris_artifacts})
""").df()

print(f"Dimensions sources -> artifacts: {artifacts.shape}, repos: {repos.shape}, stats_annexes: {statistiques_annexes.shape}")

# 4. Vérification des contenus non nuls + calcul du hash normalisé D4 partition par partition [1/31]
print("\n=== 3. SELECTION DES CONTENUS VALIDES & HASH NORMALISE (D4) ===")
def normalize_text(text: str) -> str:
    text_no_fm = re.sub(r"^---\s*\n.*?\n---\s*\n", "", text, flags=re.DOTALL)
    return re.sub(r"\s+", " ", text_no_fm.strip().lower())

if CACHE_NORM_PATH.exists():
    cache_df = pd.read_parquet(CACHE_NORM_PATH)
    norm_map = dict(zip(cache_df["file_sha"], cache_df["norm_sha"]))
    print(f"Cache existant chargé : {len(norm_map):,} contenus déjà traités")
else:
    norm_map = {}

for idx, uri in enumerate(uris_artifacts, start=1):
    df_part = con_duck.execute(f"""
        SELECT file_sha, content
        FROM read_parquet('{uri}')
        WHERE dedup_primary = 1
          AND content_fetched = 1
          AND content_sha_ok IN (1, 2)
          AND content IS NOT NULL
    """).df()

    nouveaux = 0
    for sha, content in zip(df_part["file_sha"], df_part["content"]):
        if sha not in norm_map and content is not None:
            norm_map[sha] = hashlib.sha256(normalize_text(content).encode("utf-8")).hexdigest()
            nouveaux += 1

    print(f"  Partition [{idx:02d}/{len(uris_artifacts)}] (+{nouveaux:,} | total valides : {len(norm_map):,})")
    if idx % 5 == 0 or idx == len(uris_artifacts):
        pd.DataFrame({"file_sha": list(norm_map.keys()), "norm_sha": list(norm_map.values())}).to_parquet(
            CACHE_NORM_PATH, index=False
        )

con_duck.close()
if TEMP_DUCKDB_PATH.exists():
    TEMP_DUCKDB_PATH.unlink()

# 5. Sélection des représentants et occurrences exploitables (critères identiques à preparation_donnees.py)
representants = artifacts[artifacts["dedup_primary"] == 1].copy()
assert representants["file_sha"].is_unique, "Plusieurs représentants pour un même contenu"
assert set(representants["file_sha"]) == set(artifacts["file_sha"]), "Certains contenus n'ont pas de représentant"

representants_valides = representants[
    (representants["content_fetched"] == 1)
    & (representants["content_sha_ok"].isin([1, 2]))
    & (representants["file_sha"].isin(norm_map))
].copy()
representants_valides["norm_sha"] = representants_valides["file_sha"].map(norm_map)
representants_valides["contenu_repare"] = (representants_valides["content_sha_ok"] == 2).astype(int)

artifacts_valides = artifacts[artifacts["file_sha"].isin(representants_valides["file_sha"])].copy()
del artifacts  # Libération immédiate de la RAM

# 6. Enrichissement des dépôts & réévaluation empirique de la distribution des agrégateurs
assert repos["full_name"].is_unique, "Identifiants de dépôts non uniques"
assert artifacts_valides["repo_full_name"].isin(repos["full_name"]).all(), "Occurrences sans dépôt associé"

statistiques_depots = artifacts_valides.groupby("repo_full_name").agg(
    nb_contenus_distincts=("file_sha", "nunique"),
    nb_occurrences=("file_sha", "size")
).reset_index()

repositories = repos.merge(
    statistiques_depots, left_on="full_name", right_on="repo_full_name", how="left", validate="one_to_one"
).drop(columns="repo_full_name")
del repos

repositories[["nb_contenus_distincts", "nb_occurrences"]] = (
    repositories[["nb_contenus_distincts", "nb_occurrences"]].fillna(0).astype(int)
)

print("\n=== 4. DISTRIBUTION EMPIRIQUE DES CONTENUS PAR DEPOT (DATASET COMPLET) ===")
for p in [50, 75, 90, 95, 99, 99.9]:
    print(f"  Percentile P{p:<4} : {np.percentile(repositories['nb_contenus_distincts'], p):.1f} contenus distincts")
print(f"  Maximum         : {repositories['nb_contenus_distincts'].max()} contenus distincts")

repositories["agregateur"] = (repositories["nb_contenus_distincts"] > SEUIL_AGREGATEUR).astype(int)
for seuil in SEUILS_SENSIBILITE:
    repositories[f"agregateur_{seuil}"] = (repositories["nb_contenus_distincts"] > seuil).astype(int)

AGG_KEYWORDS = r"\b(skills|awesome|collection|hub|marketplace|curated|library|pack|catalog|directory)\b"
is_kw = (
    repositories["full_name"].str.lower().str.contains(AGG_KEYWORDS, regex=True, na=False)
    | repositories["description"].str.lower().str.contains(AGG_KEYWORDS, regex=True, na=False)
)
repositories["agregateur_hybride_rq1"] = (
    (repositories["nb_occurrences"] >= 10) | ((repositories["nb_occurrences"] >= 5) & is_kw)
).astype(int)
repositories["fork_inconnu"] = repositories["is_fork"].isna().astype(int)

for s in [50, 100, 200, 500, 1000]:
    col = "agregateur" if s == 100 else f"agregateur_{s}"
    n_dep = repositories[col].sum()
    n_occ = repositories.loc[repositories[col] == 1, "nb_occurrences"].sum()
    print(f"  Seuil > {s:<4} : {n_dep:5d} dépôts ({n_dep/len(repositories)*100:.2f}%) | {n_occ:8,d} occurrences")

# 7. Construction de la table occurrences
cols_repo_occ = ["full_name", "owner", "is_fork", "fork_inconnu", "agregateur", "agregateur_hybride_rq1"] + [
    f"agregateur_{s}" for s in SEUILS_SENSIBILITE
]
occurrences = artifacts_valides.merge(
    repositories[cols_repo_occ], left_on="repo_full_name", right_on="full_name", how="left", validate="many_to_one"
).drop(columns="full_name")

occurrences["norm_sha"] = occurrences["file_sha"].map(norm_map)
occurrences["contenu_repare"] = occurrences["file_sha"].map(
    representants_valides.set_index("file_sha")["contenu_repare"]
)

assert len(occurrences) == len(artifacts_valides), "Modification du nombre d'occurrences après jointure"
assert not occurrences.duplicated(subset=["repo_full_name", "path"]).any(), "Occurrences dupliquées"
assert occurrences["owner"].notna().all(), "Certaines occurrences n'ont pas de propriétaire"
assert occurrences["agregateur"].notna().all(), "Statut agrégateur manquant"

# 8. Calcul des indicateurs de réutilisation (RQ1 D1-D4 + RQ2/RQ3)
non_fork_occ = occurrences[occurrences["is_fork"] == 0]
repos_nf = non_fork_occ.groupby("file_sha")["repo_full_name"].nunique()
owners_nf = non_fork_occ.groupby("file_sha")["owner"].nunique()
owners_norm_nf = non_fork_occ.groupby("norm_sha")["owner"].nunique()

indicateurs = occurrences.groupby("file_sha").agg(
    nb_occurrences=("file_sha", "size"),
    nb_repos=("repo_full_name", "nunique"),
    nb_proprietaires=("owner", "nunique"),
    dans_un_agregateur=("agregateur", "max"),
    dans_un_agregateur_hybride=("agregateur_hybride_rq1", "max"),
    fork_inconnu_present=("fork_inconnu", "max"),
    norm_sha=("norm_sha", "first")
).reset_index()

indicateurs["nb_repos_non_fork"] = indicateurs["file_sha"].map(repos_nf).fillna(0).astype(int)
indicateurs["nb_proprietaires_non_forks_connus"] = indicateurs["file_sha"].map(owners_nf).fillna(0).astype(int)
indicateurs["nb_proprietaires_norm_non_fork"] = indicateurs["norm_sha"].map(owners_norm_nf).fillna(0).astype(int)

indicateurs["D1_raw"] = (indicateurs["nb_occurrences"] >= 2).astype(int)
indicateurs["D2_inter_repo"] = (indicateurs["nb_repos_non_fork"] >= 2).astype(int)
indicateurs["D3_inter_owner_exact"] = (indicateurs["nb_proprietaires_non_forks_connus"] >= 2).astype(int)
indicateurs["D4_inter_owner_norm"] = (indicateurs["nb_proprietaires_norm_non_fork"] >= 2).astype(int)
indicateurs["reutilise_inter_repo"] = (indicateurs["nb_repos"] >= 2).astype(int)
indicateurs["reutilise"] = (indicateurs["nb_proprietaires"] >= 2).astype(int)

indicateurs["reutilise_non_forks_connus"] = (
    indicateurs["nb_proprietaires_non_forks_connus"] >= 2
).astype("Int64")
indicateurs.loc[indicateurs["nb_proprietaires_non_forks_connus"] == 0, "reutilise_non_forks_connus"] = pd.NA

tous_seuils = sorted([SEUIL_AGREGATEUR] + SEUILS_SENSIBILITE)
for seuil in tous_seuils:
    col_agg = "agregateur" if seuil == SEUIL_AGREGATEUR else f"agregateur_{seuil}"
    hors_agg = occurrences[occurrences[col_agg] == 0]
    stats = hors_agg.groupby("file_sha").agg(
        nb_occurrences=("file_sha", "size"),
        nb_repos=("repo_full_name", "nunique"),
        nb_proprietaires=("owner", "nunique")
    ).add_suffix(f"_hors_agregateurs_{seuil}").reset_index()

    indicateurs = indicateurs.merge(stats, on="file_sha", how="left", validate="one_to_one")
    cols = [
        f"nb_occurrences_hors_agregateurs_{seuil}",
        f"nb_repos_hors_agregateurs_{seuil}",
        f"nb_proprietaires_hors_agregateurs_{seuil}"
    ]
    indicateurs[cols] = indicateurs[cols].fillna(0).astype(int)
    col_nb = f"nb_proprietaires_hors_agregateurs_{seuil}"
    col_reut = f"reutilise_hors_agregateurs_{seuil}"
    indicateurs[f"observable_hors_agregateurs_{seuil}"] = (indicateurs[col_nb] > 0).astype(int)
    indicateurs[col_reut] = (indicateurs[col_nb] >= 2).astype("Int64")
    indicateurs.loc[indicateurs[col_nb] == 0, col_reut] = pd.NA

# 9. Construction de la table skills & vérifications qualité complètes
skills = representants_valides[[
    "file_sha", "repo_full_name", "path", "location_class", "discovered_at",
    "name", "description", "body_chars", "frontmatter_valid",
    "content_fetched", "content_sha_ok", "contenu_repare",
    "composition_fetched", "composition_truncated",
    "has_scripts", "has_references", "sibling_count", "sibling_bytes"
]].rename(columns={"repo_full_name": "depot_reference", "path": "chemin_reference"})

skills = skills.merge(indicateurs, on="file_sha", how="left", validate="one_to_one")
skills["composition_complete"] = (
    (skills["composition_fetched"] == 1) & (skills["composition_truncated"] == 0)
).astype(int)

meta_cols = [
    "full_name", "owner", "stars", "forks", "is_fork", "fork_inconnu",
    "language", "license", "created_at", "pushed_at", "metadata_fetched",
    "agregateur", "agregateur_hybride_rq1"
] + [f"agregateur_{s}" for s in SEUILS_SENSIBILITE]

rename_map = {
    "full_name": "depot_reference", "owner": "proprietaire_reference",
    "stars": "etoiles_reference", "forks": "nb_forks_reference",
    "is_fork": "is_fork_reference", "fork_inconnu": "fork_inconnu_reference",
    "language": "langage_reference", "license": "licence_reference",
    "created_at": "creation_depot_reference", "pushed_at": "derniere_activite_reference",
    "metadata_fetched": "metadata_fetched_reference",
    "agregateur": "agregateur_reference", "agregateur_hybride_rq1": "agregateur_hybride_reference"
}
for s in SEUILS_SENSIBILITE:
    rename_map[f"agregateur_{s}"] = f"agregateur_{s}_reference"

skills = skills.merge(repositories[meta_cols].rename(columns=rename_map), on="depot_reference", how="left", validate="many_to_one")

# Contrôle des dates
date_creation = pd.to_datetime(skills["creation_depot_reference"], errors="coerce", utc=True)
date_decouverte = pd.to_datetime(skills["discovered_at"], errors="coerce", utc=True)
skills["age_depot_jours"] = (date_decouverte - date_creation).dt.total_seconds() / 86400
dates_incoherentes = date_decouverte < date_creation
skills.loc[dates_incoherentes, "age_depot_jours"] = float("nan")
skills["date_creation_manquante"] = skills["creation_depot_reference"].isna().astype(int)
skills["dates_incoherentes"] = dates_incoherentes.astype(int)

# Vérification des métriques de composition (siblings)
skills = skills.merge(statistiques_annexes, on=["depot_reference", "chemin_reference"], how="left", validate="one_to_one")
masque_complet = skills["composition_complete"] == 1
cols_annexes = ["nb_entrees_annexes", "nb_fichiers_annexes", "nb_repertoires_annexes"]
skills.loc[masque_complet, cols_annexes] = skills.loc[masque_complet, cols_annexes].fillna(0)

# Contrôles finaux de cohérence (identiques à preparation_donnees.py)
print("\n=== 5. CONTROLES FINAUX DE COHERENCE ===")
assert skills["file_sha"].is_unique
assert repositories["full_name"].is_unique
assert not occurrences.duplicated(subset=["repo_full_name", "path"]).any()
assert len(skills) == len(representants_valides)
assert len(occurrences) == len(artifacts_valides)
assert set(occurrences["file_sha"]) == set(skills["file_sha"])
assert occurrences["repo_full_name"].isin(repositories["full_name"]).all()
assert skills["depot_reference"].isin(repositories["full_name"]).all()
assert skills["nb_occurrences"].sum() == len(occurrences)
assert (skills["nb_proprietaires"] >= 1).all()
assert (skills["nb_proprietaires"] <= skills["nb_repos"]).all()
assert (skills["nb_repos"] <= skills["nb_occurrences"]).all()
assert (skills["reutilise"] == (skills["nb_proprietaires"] >= 2).astype(int)).all()
assert (skills["reutilise_inter_repo"] == (skills["nb_repos"] >= 2).astype(int)).all()
assert (skills["age_depot_jours"].dropna() >= 0).all()

completes = skills[skills["composition_complete"] == 1]
assert completes[["has_scripts", "has_references", "sibling_count", "nb_fichiers_annexes"]].notna().all().all()
assert (completes["nb_entrees_annexes"] == completes["nb_fichiers_annexes"] + completes["nb_repertoires_annexes"]).all()
print("Tous les contrôles de cohérence sont validés.")

# 10. Export SQLite atomique (avec fermeture explicite conn.close() pour Windows)
print("\n=== 6. GENERATION DE LA BASE COMMUNE ===")
temp_sqlite = FULL_CLEAN_DB_PATH.with_suffix(".tmp.db")
if temp_sqlite.exists():
    temp_sqlite.unlink()

conn = sqlite3.connect(temp_sqlite)
try:
    repositories.to_sql("repositories", conn, if_exists="fail", index=False)
    occurrences.to_sql("occurrences", conn, if_exists="fail", index=False)
    skills.to_sql("skills", conn, if_exists="fail", index=False)

    conn.execute("CREATE UNIQUE INDEX idx_repositories_full_name ON repositories(full_name)")
    conn.execute("CREATE UNIQUE INDEX idx_occurrences_unique ON occurrences(repo_full_name, path)")
    conn.execute("CREATE UNIQUE INDEX idx_skills_file_sha ON skills(file_sha)")
    conn.execute("CREATE INDEX idx_occurrences_file_sha ON occurrences(file_sha)")
    conn.execute("CREATE INDEX idx_occurrences_owner ON occurrences(owner)")
    conn.execute("CREATE INDEX idx_skills_depot_reference ON skills(depot_reference)")
    conn.execute("CREATE INDEX idx_skills_reutilise ON skills(reutilise)")
    conn.commit()

    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
finally:
    conn.close()  # Fermeture obligatoire avant replace() sous Windows

temp_sqlite.replace(FULL_CLEAN_DB_PATH)
print(f"Base complète générée : {FULL_CLEAN_DB_PATH} ({FULL_CLEAN_DB_PATH.stat().st_size / (1024**2):.2f} Mo)")

# 11. Production du bilan de preparation complet
bilan = [
    ("Occurrences initiales", len(representants) + (len(occurrences) - len(skills))),  # total brut loggé ci-dessous
    ("Occurrences retenues", len(occurrences)),
    ("Contenus distincts initiaux", len(representants)),
    ("Contenus distincts retenus", len(skills)),
    ("Contenus exclus", len(representants) - len(skills)),
    ("Contenus verifies", int((skills["content_sha_ok"] == 1).sum())),
    ("Contenus repares", int(skills["contenu_repare"].sum())),
    ("Depots", len(repositories)),
    ("Proprietaires distincts", repositories["owner"].nunique()),
    ("Forks identifies", int((repositories["is_fork"] == 1).sum())),
    ("Statuts fork inconnus", int(repositories["fork_inconnu"].sum())),
    ("Agregateurs potentiels (seuil 100)", int(repositories["agregateur"].sum())),
    ("Agregateurs hybrides RQ1", int(repositories["agregateur_hybride_rq1"].sum())),
    ("Occurrences dans les agregateurs (seuil 100)", int(occurrences["agregateur"].sum())),
    ("Contenus dans les agregateurs (seuil 100)", int(skills["dans_un_agregateur"].sum())),
    ("Contenus reutilises entre depots", int(skills["reutilise_inter_repo"].sum())),
    ("Contenus reutilises entre proprietaires", int(skills["reutilise"].sum())),
    ("Contenus non reutilises", int((skills["reutilise"] == 0).sum())),
    ("Compositions completes", int(skills["composition_complete"].sum())),
    ("Compositions incompletes", int((skills["composition_complete"] == 0).sum())),
    ("Compositions non collectees", int((skills["composition_fetched"] == 0).sum())),
    ("Compositions tronquees", int((skills["composition_truncated"] == 1).sum())),
    ("Dates de creation manquantes", int(skills["date_creation_manquante"].sum())),
    ("Dates incoherentes", int(skills["dates_incoherentes"].sum())),
    ("Anciennetes manquantes", int(skills["age_depot_jours"].isna().sum())),
    ("Licences manquantes", int(skills["licence_reference"].isna().sum())),
    ("Etoiles manquantes", int(skills["etoiles_reference"].isna().sum())),
]

for seuil in tous_seuils:
    colonne = skills[f"reutilise_hors_agregateurs_{seuil}"]
    bilan.extend([
        (f"Contenus observables hors agregateurs {seuil}", int(colonne.notna().sum())),
        (f"Contenus absents hors agregateurs {seuil}", int(colonne.isna().sum())),
        (f"Contenus reutilises hors agregateurs {seuil}", int((colonne == 1).sum())),
    ])

bilan_df = pd.DataFrame(bilan, columns=["indicateur", "effectif"])
bilan_path = RESULTS_DIR / "bilan_preparation_full.csv"
bilan_df.to_csv(bilan_path, index=False, encoding="utf-8-sig", sep=";")
print(f"\nBilan complet enregistré dans : {bilan_path}")