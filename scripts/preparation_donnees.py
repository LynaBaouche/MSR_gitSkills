import re
import hashlib
import sqlite3
import pandas as pd
from project_config import RAW_DB_URI, CLEAN_DB_PATH

CLEAN_DB_PATH.parent.mkdir(parents=True, exist_ok=True)

conn_raw = sqlite3.connect(RAW_DB_URI, uri=True)

n_total = pd.read_sql_query("SELECT COUNT(*) AS n FROM artifacts", conn_raw)["n"][0]
print(f"0. Volume initial brut dans artifacts : {n_total}")

df = pd.read_sql_query("""
    SELECT 
        a.repo_full_name, a.path, a.filename, a.location_class,
        a.file_sha, a.content, a.content_fetched, a.content_sha_ok,
        a.frontmatter_valid, a.name, a.description, a.body_chars,
        a.dedup_primary, a.first_commit_at, a.last_commit_at, a.commit_count,
        a.sibling_count, a.sibling_bytes, a.has_scripts, a.has_references,
        a.composition_fetched, a.composition_truncated,
        r.owner, r.stars, r.forks, r.is_fork, r.language, r.license,
        r.description AS repo_description, r.created_at AS repo_created_at,
        r.pushed_at AS repo_pushed_at, r.metadata_fetched
    FROM artifacts a
    LEFT JOIN repos r ON a.repo_full_name = r.full_name
""", conn_raw)
conn_raw.close()

# Filtre 1 : Dépôts sans métadonnées
n_before = len(df)
df = df[df["metadata_fetched"] == 1].copy()
print(f"1. Exclusion sans métadonnées (metadata_fetched != 1) : -{n_before - len(df)} -> reste {len(df)}")

# Filtre 2 : Hash SHA manquant
n_before = len(df)
df = df[df["file_sha"].notna()].copy()
print(f"2. Exclusion file_sha manquant : -{n_before - len(df)} -> reste {len(df)}")

# Propagation du contenu depuis l'occurrence primaire (content_fetched == 1 & content_sha_ok == 1)
valid_contents = (
    df[(df["content_fetched"] == 1) & (df["content_sha_ok"] == 1) & (df["content"].notna())]
    .drop_duplicates("file_sha")
    .set_index("file_sha")["content"]
)
df["resolved_content"] = df["content"].fillna(df["file_sha"].map(valid_contents))

# Filtre 3 : Contenu vide ou introuvable après résolution par file_sha
n_before = len(df)
df = df[df["resolved_content"].notna() & (df["resolved_content"].str.strip() != "")].copy()
print(f"3. Exclusion contenus vides/corrompus : -{n_before - len(df)} -> reste {len(df)}")

# Identification des dépôts agrégateurs (critère hybride validé en RQ1)
repo_counts = df.groupby("repo_full_name").size().reset_index(name="repo_skill_count")
AGG_KEYWORDS = r"\b(skills|awesome|collection|hub|marketplace|curated|library|pack|catalog|directory)\b"
repo_meta = (
    df[["repo_full_name", "repo_description"]]
    .drop_duplicates("repo_full_name")
    .merge(repo_counts, on="repo_full_name")
)
is_kw = (
    repo_meta["repo_full_name"].str.lower().str.contains(AGG_KEYWORDS, regex=True, na=False) |
    repo_meta["repo_description"].str.lower().str.contains(AGG_KEYWORDS, regex=True, na=False)
)
agg_repos = set(
    repo_meta[(repo_meta["repo_skill_count"] >= 10) | ((repo_meta["repo_skill_count"] >= 5) & is_kw)]["repo_full_name"]
)
df["in_aggregator"] = df["repo_full_name"].isin(agg_repos).astype(int)

# Normalisation du texte pour D4
def normalize_text(text: str) -> str:
    text_no_fm = re.sub(r"^---\s*\n.*?\n---\s*\n", "", text, flags=re.DOTALL)
    return re.sub(r"\s+", " ", text_no_fm.strip().lower())

df["norm_sha"] = df["resolved_content"].apply(
    lambda x: hashlib.sha256(normalize_text(x).encode("utf-8")).hexdigest()
)

# Calcul des métriques de réutilisation AVANT réduction à dedup_primary == 1
non_fork = df[df["is_fork"] == 0]

df["nb_occurrences"] = df.groupby("file_sha")["file_sha"].transform("count")
df["nb_repos"] = df.groupby("file_sha")["repo_full_name"].transform("nunique")
df["nb_repos_non_fork"] = df["file_sha"].map(non_fork.groupby("file_sha")["repo_full_name"].nunique()).fillna(0).astype(int)
df["nb_owners_non_fork"] = df["file_sha"].map(non_fork.groupby("file_sha")["owner"].nunique()).fillna(0).astype(int)
df["nb_owners_norm"] = df["norm_sha"].map(non_fork.groupby("norm_sha")["owner"].nunique()).fillna(0).astype(int)

# Indicateurs binaires de réutilisation
df["reutilise_brut_repos"] = (df["nb_repos"] > 1).astype(int)
df["D1_raw"] = (df["nb_occurrences"] >= 2).astype(int)
df["D2_inter_repo"] = ((df["is_fork"] == 0) & (df["nb_repos_non_fork"] >= 2)).astype(int)
df["D3_inter_owner_exact"] = ((df["is_fork"] == 0) & (df["nb_owners_non_fork"] >= 2)).astype(int)
df["D4_inter_owner_norm"] = ((df["is_fork"] == 0) & (df["nb_owners_norm"] >= 2)).astype(int)

# Suppression du texte brut avant stockage pour garder une base légère et rapide
df_export = df.drop(columns=["content", "resolved_content"])
skills = df_export[df_export["dedup_primary"] == 1].copy()

print(f"4. Skills uniques (dedup_primary == 1) : {len(skills)} (dont {int((skills['in_aggregator'] == 0).sum())} hors agrégateurs)")
print("\nRépartition D3_inter_owner_exact (cible principale RQ2 & RQ3) :")
print(skills["D3_inter_owner_exact"].value_counts())

# Sauvegarde dans data/cleaned_skills.db
if CLEAN_DB_PATH.exists():
    CLEAN_DB_PATH.unlink()

conn_clean = sqlite3.connect(str(CLEAN_DB_PATH))
df_export.to_sql("clean_occurrences", conn_clean, index=False)
skills.to_sql("unique_skills", conn_clean, index=False)

conn_clean.execute("CREATE INDEX idx_occ_sha ON clean_occurrences(file_sha)")
conn_clean.execute("CREATE INDEX idx_uniq_sha ON unique_skills(file_sha)")
conn_clean.close()

print(f"\nBase nettoyée sauvegardée dans : {CLEAN_DB_PATH}")