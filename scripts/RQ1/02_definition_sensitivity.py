import sys
import re
import hashlib
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.stats import chi2_contingency
from statsmodels.stats.contingency_tables import mcnemar

sys.path.append(str(Path(__file__).resolve().parent.parent))
from project_config import RAW_DB_URI, RESULTS_DIR, FIG_DIR

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

conn = sqlite3.connect(RAW_DB_URI, uri=True)
df = pd.read_sql_query("""
    SELECT a.repo_full_name, a.path, a.file_sha, a.content,
           a.content_fetched, a.content_sha_ok, a.dedup_primary,
           r.owner, r.is_fork, r.description AS repo_description, r.metadata_fetched
    FROM artifacts a
    LEFT JOIN repos r ON a.repo_full_name = r.full_name
    WHERE r.metadata_fetched = 1 AND a.file_sha IS NOT NULL
""", conn)
conn.close()

# Résolution du contenu via file_sha
valid_contents = (
    df[(df["content_fetched"] == 1) & (df["content_sha_ok"] == 1) & (df["content"].notna())]
    .drop_duplicates("file_sha")
    .set_index("file_sha")["content"]
)
df["resolved_content"] = df["content"].fillna(df["file_sha"].map(valid_contents))
df = df[df["resolved_content"].notna() & (df["resolved_content"].str.strip() != "")].copy()

# Identification des agrégateurs (critère hybride)
repo_counts = df.groupby("repo_full_name").size().reset_index(name="skill_count")
AGG_KEYWORDS = r"\b(skills|awesome|collection|hub|marketplace|curated|library|pack|catalog|directory)\b"
repo_meta = df[["repo_full_name", "repo_description"]].drop_duplicates("repo_full_name").merge(repo_counts, on="repo_full_name")
is_kw = (
    repo_meta["repo_full_name"].str.lower().str.contains(AGG_KEYWORDS, regex=True, na=False) |
    repo_meta["repo_description"].str.lower().str.contains(AGG_KEYWORDS, regex=True, na=False)
)
agg_repos = set(repo_meta[(repo_meta["skill_count"] >= 10) | ((repo_meta["skill_count"] >= 5) & is_kw)]["repo_full_name"])
df["in_aggregator"] = df["repo_full_name"].isin(agg_repos)

# Normalisation du contenu pour D4 (retrait frontmatter YAML + minuscules + espaces)
def normalize_text(text: str) -> str:
    text_no_fm = re.sub(r"^---\s*\n.*?\n---\s*\n", "", text, flags=re.DOTALL)
    return re.sub(r"\s+", " ", text_no_fm.strip().lower())

df["norm_sha"] = df["resolved_content"].apply(lambda x: hashlib.sha256(normalize_text(x).encode("utf-8")).hexdigest())

def compute_definitions(sub_df: pd.DataFrame) -> pd.DataFrame:
    res = sub_df.copy()
    non_fork = res[res["is_fork"] == 0]

    # D1 : Copie brute globale (même file_sha >= 2 fois, tout inclus)
    res["D1_raw"] = res.groupby("file_sha")["file_sha"].transform("count") >= 2

    # D2 : Inter-dépôts hors forks (même file_sha dans >= 2 dépôts non-forks)
    repos_per_sha = non_fork.groupby("file_sha")["repo_full_name"].nunique()
    res["D2_inter_repo"] = (res["is_fork"] == 0) & (res["file_sha"].map(repos_per_sha).fillna(0) >= 2)

    # D3 : Inter-propriétaires exact (même file_sha chez >= 2 owners non-forks)
    owners_per_sha = non_fork.groupby("file_sha")["owner"].nunique()
    res["D3_inter_owner_exact"] = (res["is_fork"] == 0) & (res["file_sha"].map(owners_per_sha).fillna(0) >= 2)

    # D4 : Inter-propriétaires normalisé (même norm_sha chez >= 2 owners non-forks)
    owners_per_norm = non_fork.groupby("norm_sha")["owner"].nunique()
    res["D4_inter_owner_norm"] = (res["is_fork"] == 0) & (res["norm_sha"].map(owners_per_norm).fillna(0) >= 2)
    return res

df_all = compute_definitions(df)
df_no_agg = compute_definitions(df[~df["in_aggregator"]])

defs = [
    ("D1_raw", "D1: Copie brute (tout inclus)"),
    ("D2_inter_repo", "D2: Inter-dépôts (hors forks)"),
    ("D3_inter_owner_exact", "D3: Inter-propriétaires (exact)"),
    ("D4_inter_owner_norm", "D4: Inter-propriétaires (normalisé)"),
]

print("=== 1. SENSIBILITÉ AUX DÉFINITIONS ET AUX AGRÉGATEURS (NIVEAU OCCURRENCES) ===")
table_rows = []
for col, label in defs:
    n_all, k_all = len(df_all), int(df_all[col].sum())
    n_no, k_no = len(df_no_agg), int(df_no_agg[col].sum())
    rate_all = k_all / n_all * 100
    rate_no = k_no / n_no * 100
    diff_pp = rate_no - rate_all

    # Test du Chi-2 + V de Cramér (Avec vs Sans agrégateurs)
    ct = np.array([[k_all, n_all - k_all], [k_no, n_no - k_no]])
    chi2, p_val, _, _ = chi2_contingency(ct)
    cramers_v = np.sqrt(chi2 / ct.sum())

    print(f"{label:<36} | Avec agg: {k_all:5d}/{n_all} ({rate_all:5.2f}%) | Sans agg: {k_no:5d}/{n_no} ({rate_no:5.2f}%) | Écart: {diff_pp:+6.2f} pts | p={p_val:.2e}, V={cramers_v:.3f}")
    table_rows.append({
        "Definition": label,
        "Avec_agg_n": k_all,
        "Avec_agg_pct": round(rate_all, 2),
        "Sans_agg_n": k_no,
        "Sans_agg_pct": round(rate_no, 2),
        "Ecart_pts": round(diff_pp, 2),
        "Chi2_p": p_val,
        "Cramers_V": round(cramers_v, 4),
    })

# Niveau Skills Uniques (dedup_primary == 1) pour cohérence avec RQ2 et RQ3
u_all = df_all[df_all["dedup_primary"] == 1]
u_no = df_no_agg[df_no_agg["dedup_primary"] == 1]
print("\n=== 2. TAUX SUR LES SKILLS UNIQUES (dedup_primary == 1) ===")
for col, label in defs:
    r_u_all = u_all[col].mean() * 100
    r_u_no = u_no[col].mean() * 100
    print(f"{label:<36} | Avec agg (N={len(u_all)}): {r_u_all:5.2f}% | Sans agg (N={len(u_no)}): {r_u_no:5.2f}%")

# Tests appariés de McNemar entre définitions successives (sur corpus complet)
print("\n=== 3. TESTS DE MCNEMAR ENTRE DÉFINITIONS (CORPUS COMPLET) ===")
pairs = [
    ("D1_raw", "D2_inter_repo", "D1 vs D2 (effet forks + intra-repo)"),
    ("D2_inter_repo", "D3_inter_owner_exact", "D2 vs D3 (effet multi-dépôts d'un même owner)"),
    ("D3_inter_owner_exact", "D4_inter_owner_norm", "D3 vs D4 (effet normalisation texte/YAML)"),
]
for c1, c2, desc in pairs:
    ct_mc = pd.crosstab(df_all[c1], df_all[c2])
    res_mc = mcnemar(ct_mc, exact=False)
    print(f"{desc:<48} | stat={res_mc.statistic:8.2f}, p={res_mc.pvalue:.2e}")

out_csv = RESULTS_DIR /"RQ1"/ "rq1_table_results.csv"
pd.DataFrame(table_rows).to_csv(out_csv, index=False)
print(f"\nRésultats sauvegardés dans : {out_csv}")

# --- FIGURE 1 : Barplot comparatif D1-D4 Avec vs Sans Agrégateurs ---
plot_df = pd.DataFrame([
    {"Définition": r["Definition"].split(": ")[1], "Périmètre": "Corpus complet", "Taux (%)": r["Avec_agg_pct"]}
    for r in table_rows
] + [
    {"Définition": r["Definition"].split(": ")[1], "Périmètre": "Hors agrégateurs", "Taux (%)": r["Sans_agg_pct"]}
    for r in table_rows
])

sns.set_theme(style="whitegrid", font_scale=1.05)
plt.figure(figsize=(8.5, 4.2))
ax = sns.barplot(data=plot_df, x="Définition", y="Taux (%)", hue="Périmètre", palette=["#1f4e78", "#d95f02"])
plt.xticks(rotation=12, ha="right")
plt.ylabel("Skills réutilisés (%)")
plt.xlabel("")
plt.ylim(0, max(plot_df["Taux (%)"]) * 1.18)
for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)
plt.legend(title="", frameon=True)
plt.tight_layout()
plt.savefig(FIG_DIR / "rq1_reuse_sensitivity.pdf")
plt.savefig(FIG_DIR / "rq1_reuse_sensitivity.png", dpi=300)

# --- FIGURE 2 : Courbe de concentration des skills par dépôt (Pareto / Lorenz) ---
counts_sorted = np.sort(repo_counts["skill_count"].values)[::-1]
cum_repos = np.arange(1, len(counts_sorted) + 1) / len(counts_sorted) * 100
cum_skills = np.cumsum(counts_sorted) / counts_sorted.sum() * 100

plt.figure(figsize=(6.5, 4.2))
plt.plot(cum_repos, cum_skills, color="#1f4e78", linewidth=2.2, label="Distribution observée")
plt.plot([0, 100], [0, 100], linestyle="--", color="gray", linewidth=1.2, label="Équirépartition")
plt.xlabel("Part cumulée des dépôts GitHub (%)")
plt.ylabel("Part cumulée des fichiers SKILL.md (%)")
plt.legend(frameon=True)
plt.tight_layout()
plt.savefig(FIG_DIR / "rq1_aggregator_concentration.pdf")
plt.savefig(FIG_DIR / "rq1_aggregator_concentration.png", dpi=300)
print(f"Figures sauvegardées dans : {FIG_DIR}")