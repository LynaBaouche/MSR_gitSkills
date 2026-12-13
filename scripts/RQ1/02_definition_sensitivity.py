import sys
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.stats import chi2_contingency
from statsmodels.stats.contingency_tables import mcnemar

sys.path.append(str(Path(__file__).resolve().parent.parent))
from project_config import CLEAN_DB_PATH, RESULTS_DIR, FIGURES_DIR

RQ1_RESULTS_DIR = RESULTS_DIR / "RQ1"
RQ1_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

if not CLEAN_DB_PATH.exists():
    raise FileNotFoundError(f"Base introuvable : {CLEAN_DB_PATH}")

# SHA-256 de la chaîne vide "" (apparaît si le fichier n'a qu'un frontmatter YAML sans corps)
EMPTY_BODY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

print("=== 0. CHARGEMENT DES DONNÉES DEPUIS LA BASE COMMUNE ===")
conn = sqlite3.connect(f"{CLEAN_DB_PATH.as_uri()}?mode=ro", uri=True)
try:
    df = pd.read_sql_query("""
        SELECT
            o.repo_full_name,
            o.file_sha,
            o.norm_sha,
            o.owner,
            o.is_fork,
            o.agregateur,
            o.agregateur_50,
            o.agregateur_200,
            o.agregateur_hybride_rq1,
            r.nb_contenus_distincts
        FROM occurrences o
        JOIN repositories r ON o.repo_full_name = r.full_name
    """, conn)
    repo_counts = pd.read_sql_query("""
        SELECT nb_occurrences AS skill_count, nb_contenus_distincts AS unique_shas
        FROM repositories
        WHERE nb_occurrences > 0
    """, conn)
finally:
    conn.close()

print(f"Occurrences chargées : {len(df):,} | Skills uniques : {df['file_sha'].nunique():,}")

# Garde-fou D4 : neutraliser les collisions artificielles entre corps vides après retrait YAML
is_empty_norm = df["norm_sha"] == EMPTY_BODY_SHA256
n_empty_occ = int(is_empty_norm.sum())
n_empty_sha = int(df.loc[is_empty_norm, "file_sha"].nunique())
print(
    f"Contrôle D4 (corps vide après retrait YAML) : {n_empty_occ:,} occurrences "
    f"({n_empty_sha:,} file_sha distincts) -> repli sur file_sha pour éviter les fausses collisions."
)
df["norm_sha_clean"] = np.where(is_empty_norm, df["file_sha"], df["norm_sha"])


def compute_definitions(sub_df: pd.DataFrame) -> pd.DataFrame:
    """Calcule D1 à D4 sur un sous-ensemble d'occurrences."""
    non_fork = sub_df[sub_df["is_fork"] == 0]

    sha_counts = sub_df["file_sha"].value_counts()
    repos_nf = non_fork.groupby("file_sha")["repo_full_name"].nunique()
    owners_nf = non_fork.groupby("file_sha")["owner"].nunique()
    owners_norm_nf = non_fork.groupby("norm_sha_clean")["owner"].nunique()

    is_nf = (sub_df["is_fork"] == 0).values
    return pd.DataFrame(
        {
            "file_sha": sub_df["file_sha"].values,
            "D1_raw": (sub_df["file_sha"].map(sha_counts).values >= 2),
            "D2_inter_repo": is_nf & (sub_df["file_sha"].map(repos_nf).fillna(0).values >= 2),
            "D3_inter_owner_exact": is_nf & (sub_df["file_sha"].map(owners_nf).fillna(0).values >= 2),
            "D4_inter_owner_norm": is_nf & (sub_df["norm_sha_clean"].map(owners_norm_nf).fillna(0).values >= 2),
        },
        index=sub_df.index,
    )


DEFS = [
    ("D1_raw", "D1: Copie brute (tout inclus)"),
    ("D2_inter_repo", "D2: Inter-dépôts (hors forks)"),
    ("D3_inter_owner_exact", "D3: Inter-propriétaires (exact)"),
    ("D4_inter_owner_norm", "D4: Inter-propriétaires (normalisé)"),
]

# Analyse principale alignée sur le seuil commun de l'équipe (> 100 contenus distincts)
mask_no_agg_main = df["agregateur"] == 0
res_all = compute_definitions(df)
res_no_agg = compute_definitions(df[mask_no_agg_main])

print("\n=== 1. SENSIBILITÉ AUX DÉFINITIONS ET AUX AGRÉGATEURS (> 100 CONTENUS) — NIVEAU OCCURRENCES ===")
table_rows = []
for col, label in DEFS:
    n_all, k_all = len(res_all), int(res_all[col].sum())
    n_no, k_no = len(res_no_agg), int(res_no_agg[col].sum())
    rate_all = k_all / n_all * 100
    rate_no = k_no / n_no * 100
    diff_pp = rate_no - rate_all

    # Test 1 (valide, indépendant) : Chi-2 + V de Cramér entre Dans agrégateurs vs Hors agrégateurs
    in_agg_vals = res_all.loc[~mask_no_agg_main, col]
    out_agg_vals = res_all.loc[mask_no_agg_main, col]
    k_in, n_in = int(in_agg_vals.sum()), len(in_agg_vals)
    k_out_init, n_out_init = int(out_agg_vals.sum()), len(out_agg_vals)
    ct_indep = np.array([[k_in, n_in - k_in], [k_out_init, n_out_init - k_out_init]])
    chi2_indep, p_indep, _, _ = chi2_contingency(ct_indep)
    cramers_v_indep = float(np.sqrt(chi2_indep / ct_indep.sum()))

    # Test 2 (valide, apparié) : McNemar sur les mêmes occurrences hors agrégateurs
    # (statut calculé sur corpus complet vs recalculé après retrait des agrégateurs)
    ct_mc_agg = pd.crosstab(
        res_all.loc[res_no_agg.index, col],
        res_no_agg[col],
    ).reindex(index=[False, True], columns=[False, True], fill_value=0)
    mc_agg = mcnemar(ct_mc_agg, exact=False)

    print(
        f"{label:<36} | Complet: {k_all:9,d}/{n_all:,} ({rate_all:5.2f}%) "
        f"| Hors agg: {k_no:9,d}/{n_no:,} ({rate_no:5.2f}%) "
        f"| Écart: {diff_pp:+6.2f} pts | V(in vs out)={cramers_v_indep:.3f}, McNemar p={mc_agg.pvalue:.2e}"
    )
    table_rows.append({
        "Definition": label,
        "Complet_n": k_all,
        "Complet_N": n_all,
        "Complet_pct": round(rate_all, 2),
        "Hors_agg100_n": k_no,
        "Hors_agg100_N": n_no,
        "Hors_agg100_pct": round(rate_no, 2),
        "Ecart_pts": round(diff_pp, 2),
        "Dans_agg100_pct": round(k_in / n_in * 100, 2),
        "Hors_agg100_avant_recalcul_pct": round(k_out_init / n_out_init * 100, 2),
        "Chi2_indep_p": p_indep,
        "Cramers_V_indep": round(cramers_v_indep, 4),
        "McNemar_recalcul_stat": round(float(mc_agg.statistic), 2),
        "McNemar_recalcul_p": float(mc_agg.pvalue),
    })

# Niveau Skills Uniques (1 ligne par file_sha observable, cohérent avec RQ2 et RQ3)
print("\n=== 2. TAUX SUR LES SKILLS UNIQUES OBSERVABLES (1 LIGNE PAR file_sha) ===")
def_cols = [c for c, _ in DEFS]
u_all = res_all.groupby("file_sha")[def_cols].max()
u_no = res_no_agg.groupby("file_sha")[def_cols].max()

unique_rows = []
for col, label in DEFS:
    k_u_all, n_u_all = int(u_all[col].sum()), len(u_all)
    k_u_no, n_u_no = int(u_no[col].sum()), len(u_no)
    r_u_all = k_u_all / n_u_all * 100
    r_u_no = k_u_no / n_u_no * 100
    diff_u = r_u_no - r_u_all
    print(
        f"{label:<36} | Complet (N={n_u_all:,}): {r_u_all:5.2f}% ({k_u_all:,}) "
        f"| Hors agg (N={n_u_no:,}): {r_u_no:5.2f}% ({k_u_no:,}) | Écart: {diff_u:+6.2f} pts"
    )
    unique_rows.append({
        "Definition": label,
        "Uniques_complet_n": k_u_all,
        "Uniques_complet_N": n_u_all,
        "Uniques_complet_pct": round(r_u_all, 2),
        "Uniques_hors_agg100_n": k_u_no,
        "Uniques_hors_agg100_N": n_u_no,
        "Uniques_hors_agg100_pct": round(r_u_no, 2),
        "Ecart_pts": round(diff_u, 2),
    })

# Tests appariés de McNemar entre définitions successives (corpus complet)
print("\n=== 3. TESTS DE MCNEMAR ENTRE DÉFINITIONS SUCCESSIVES (CORPUS COMPLET) ===")
pairs = [
    ("D1_raw", "D2_inter_repo", "D1 vs D2 (effet forks + intra-dépôt)"),
    ("D2_inter_repo", "D3_inter_owner_exact", "D2 vs D3 (effet multi-dépôts même propriétaire)"),
    ("D3_inter_owner_exact", "D4_inter_owner_norm", "D3 vs D4 (effet normalisation texte/YAML)"),
]
mcnemar_rows = []
for c1, c2, desc in pairs:
    ct_mc = pd.crosstab(res_all[c1], res_all[c2]).reindex(index=[False, True], columns=[False, True], fill_value=0)
    res_mc = mcnemar(ct_mc, exact=False)
    diff_n = int(res_all[c2].sum() - res_all[c1].sum())
    print(f"{desc:<50} | delta_n={diff_n:+10,d} | stat={res_mc.statistic:12.2f}, p={res_mc.pvalue:.2e}")
    mcnemar_rows.append({
        "Comparaison": desc,
        "Delta_occurrences": diff_n,
        "McNemar_stat": round(float(res_mc.statistic), 2),
        "McNemar_p": float(res_mc.pvalue),
    })

# Sensibilité multi-seuils d'agrégateurs (pour D3 et D4, niveaux occurrences et uniques)
print("\n=== 4. SENSIBILITÉ MULTI-SEUILS D'AGRÉGATEURS (D3 & D4) ===")
thresholds = [
    ("Corpus complet (aucune exclusion)", pd.Series(True, index=df.index)),
    ("Hors agrégateurs (> 1000 contenus)", df["nb_contenus_distincts"] <= 1000),
    ("Hors agrégateurs (> 500 contenus)", df["nb_contenus_distincts"] <= 500),
    ("Hors agrégateurs (> 200 contenus)", df["agregateur_200"] == 0),
    ("Hors agrégateurs (> 100 contenus — principal)", df["agregateur"] == 0),
    ("Hors agrégateurs (> 50 contenus)", df["agregateur_50"] == 0),
    ("Hors agrégateurs (critère hybride RQ1)", df["agregateur_hybride_rq1"] == 0),
]

sens_rows = []
for name, mask in thresholds:
    if name.startswith("Corpus complet"):
        r_sub = res_all
        u_sub = u_all
    elif "principal" in name:
        r_sub = res_no_agg
        u_sub = u_no
    else:
        r_sub = compute_definitions(df[mask])
        u_sub = r_sub.groupby("file_sha")[["D3_inter_owner_exact", "D4_inter_owner_norm"]].max()

    row = {
        "Perimetre": name,
        "Nb_occurrences": len(r_sub),
        "Nb_uniques_observables": len(u_sub),
        "D3_occ_pct": round(r_sub["D3_inter_owner_exact"].mean() * 100, 2),
        "D4_occ_pct": round(r_sub["D4_inter_owner_norm"].mean() * 100, 2),
        "D3_uniques_pct": round(u_sub["D3_inter_owner_exact"].mean() * 100, 2),
        "D4_uniques_pct": round(u_sub["D4_inter_owner_norm"].mean() * 100, 2),
    }
    sens_rows.append(row)
    print(
        f"{name:<46} | Occ: D3={row['D3_occ_pct']:5.2f}%, D4={row['D4_occ_pct']:5.2f}% "
        f"| Uniques: D3={row['D3_uniques_pct']:5.2f}%, D4={row['D4_uniques_pct']:5.2f}%"
    )

# Sauvegarde des CSV
pd.DataFrame(table_rows).to_csv(RQ1_RESULTS_DIR / "rq1_table_results.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(unique_rows).to_csv(RQ1_RESULTS_DIR / "rq1_table_results_uniques.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(mcnemar_rows).to_csv(RQ1_RESULTS_DIR / "rq1_mcnemar_definitions.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(sens_rows).to_csv(RQ1_RESULTS_DIR / "rq1_aggregator_threshold_sensitivity.csv", index=False, encoding="utf-8-sig")
print(f"\nTableaux sauvegardés dans : {RQ1_RESULTS_DIR}")

# --- FIGURE 1 : Barplot comparatif D1-D4 (Corpus complet vs Hors agrégateurs > 100) ---
plot_df = pd.DataFrame(
    [
        {"Définition": r["Definition"].split(": ")[1], "Périmètre": "Corpus complet", "Taux (%)": r["Complet_pct"]}
        for r in table_rows
    ]
    + [
        {"Définition": r["Definition"].split(": ")[1], "Périmètre": "Hors agrégateurs (> 100)", "Taux (%)": r["Hors_agg100_pct"]}
        for r in table_rows
    ]
)

sns.set_theme(style="whitegrid", font_scale=1.05)
plt.figure(figsize=(8.5, 4.3))
ax = sns.barplot(data=plot_df, x="Définition", y="Taux (%)", hue="Périmètre", palette=["#1f4e78", "#d95f02"])
plt.xticks(rotation=12, ha="right")
plt.ylabel("Occurrences réutilisées (%)")
plt.xlabel("")
plt.ylim(0, max(plot_df["Taux (%)"]) * 1.18)
for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)
plt.legend(title="", frameon=True)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "rq1_reuse_sensitivity.pdf")
plt.savefig(FIGURES_DIR / "rq1_reuse_sensitivity.png", dpi=300)
plt.close()

# --- FIGURE 2 : Courbe de concentration des skills par dépôt (Pareto / Lorenz) ---
counts_sorted = np.sort(repo_counts["skill_count"].values)[::-1]
cum_repos = np.arange(1, len(counts_sorted) + 1) / len(counts_sorted) * 100
cum_skills = np.cumsum(counts_sorted) / counts_sorted.sum() * 100

# Sous-échantillonnage régulier à 1 000 points pour un PDF vectoriel léger et net
idx_sample = np.unique(np.linspace(0, len(counts_sorted) - 1, 1000, dtype=int))
x_plot = np.concatenate(([0.0], cum_repos[idx_sample]))
y_plot = np.concatenate(([0.0], cum_skills[idx_sample]))

# Point marquant les 1 % plus gros dépôts (seuil > 100 contenus)
top_1pct_idx = int(0.01 * len(counts_sorted))
y_top1 = cum_skills[top_1pct_idx]

plt.figure(figsize=(6.5, 4.3))
plt.plot(x_plot, y_plot, color="#1f4e78", linewidth=2.2, label="Distribution observée (N = 282 200 dépôts)")
plt.plot([0, 100], [0, 100], linestyle="--", color="gray", linewidth=1.2, label="Équirépartition")
plt.scatter([1.0], [y_top1], color="#d95f02", zorder=5, s=45)
plt.annotate(
    f"Top 1 % des dépôts\n≈ {y_top1:.1f} % des occurrences",
    xy=(1.0, y_top1),
    xytext=(14, y_top1 - 12),
    arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.2),
    fontsize=9.5,
    color="#b34d00",
    fontweight="bold",
)
plt.xlabel("Part cumulée des dépôts GitHub (%)")
plt.ylabel("Part cumulée des fichiers SKILL.md (%)")
plt.xlim(0, 100)
plt.ylim(0, 102)
plt.legend(frameon=True, loc="lower right")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "rq1_aggregator_concentration.pdf")
plt.savefig(FIGURES_DIR / "rq1_aggregator_concentration.png", dpi=300)
plt.close()

print(f"Figures sauvegardées dans : {FIGURES_DIR}")