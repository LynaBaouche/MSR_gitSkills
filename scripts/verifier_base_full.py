import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path
from project_config import RESULTS_DIR

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "cleaned_skills_full.db"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

conn = sqlite3.connect(DB_PATH)
try:
    print(f"Base : {DB_PATH.name} ({DB_PATH.stat().st_size / (1024**2):.2f} Mo)", flush=True)

    # 1. Distribution des dépôts (léger : 282k lignes, 4 colonnes)
    repos = pd.read_sql_query(
        "SELECT owner, is_fork, fork_inconnu, nb_contenus_distincts, nb_occurrences, "
        "agregateur, agregateur_hybride_rq1 FROM repositories",
        conn,
    )

    # 2. Comptages directement en SQL (pas de chargement RAM)
    nb_occ, nb_occ_agg100 = conn.execute(
        "SELECT COUNT(*), SUM(CASE WHEN agregateur = 1 THEN 1 ELSE 0 END) FROM occurrences"
    ).fetchone()

    s_stats = conn.execute("""
        SELECT
            COUNT(*),
            SUM(CASE WHEN content_sha_ok = 1 THEN 1 ELSE 0 END),
            SUM(CASE WHEN contenu_repare = 1 THEN 1 ELSE 0 END),
            SUM(CASE WHEN dans_un_agregateur = 1 THEN 1 ELSE 0 END),
            SUM(CASE WHEN reutilise_inter_repo = 1 THEN 1 ELSE 0 END),
            SUM(CASE WHEN reutilise = 1 THEN 1 ELSE 0 END),
            SUM(CASE WHEN D3_inter_owner_exact = 1 THEN 1 ELSE 0 END),
            SUM(CASE WHEN D4_inter_owner_norm = 1 THEN 1 ELSE 0 END),
            SUM(CASE WHEN composition_complete = 1 THEN 1 ELSE 0 END),
            SUM(CASE WHEN creation_depot_reference IS NULL THEN 1 ELSE 0 END),
            SUM(CASE WHEN creation_depot_reference IS NOT NULL AND discovered_at IS NOT NULL AND age_depot_jours IS NULL THEN 1 ELSE 0 END),
            SUM(CASE WHEN licence_reference IS NULL THEN 1 ELSE 0 END),
            SUM(CASE WHEN etoiles_reference IS NULL THEN 1 ELSE 0 END),
            SUM(CASE WHEN reutilise_hors_agregateurs_50 IS NOT NULL THEN 1 ELSE 0 END),
            SUM(CASE WHEN reutilise_hors_agregateurs_50 = 1 THEN 1 ELSE 0 END),
            SUM(CASE WHEN reutilise_hors_agregateurs_100 IS NOT NULL THEN 1 ELSE 0 END),
            SUM(CASE WHEN reutilise_hors_agregateurs_100 = 1 THEN 1 ELSE 0 END),
            SUM(CASE WHEN reutilise_hors_agregateurs_200 IS NOT NULL THEN 1 ELSE 0 END),
            SUM(CASE WHEN reutilise_hors_agregateurs_200 = 1 THEN 1 ELSE 0 END)
        FROM skills
    """).fetchone()
finally:
    conn.close()

print("\n=== DISTRIBUTION DES CONTENUS DISTINCTS PAR DEPOT ===")
for p in [50, 75, 90, 95, 99, 99.9]:
    print(f"  P{p:<4} : {np.percentile(repos['nb_contenus_distincts'], p):.1f}")
print(f"  Max   : {repos['nb_contenus_distincts'].max()}")

for s in [10, 50, 100, 200, 500, 1000]:
    m = repos["nb_contenus_distincts"] > s
    print(f"  Seuil > {s:<4} : {m.sum():6,d} dépôts ({m.mean()*100:.3f}%) | {repos.loc[m, 'nb_occurrences'].sum():9,d} occurrences")

bilan = [
    ("Occurrences retenues", nb_occ),
    ("Contenus distincts retenus", s_stats[0]),
    ("Contenus verifies", s_stats[1]),
    ("Contenus repares", s_stats[2]),
    ("Depots", len(repos)),
    ("Proprietaires distincts", int(repos["owner"].nunique())),
    ("Forks identifies", int((repos["is_fork"] == 1).sum())),
    ("Statuts fork inconnus", int(repos["fork_inconnu"].sum())),
    ("Agregateurs (seuil > 100)", int(repos["agregateur"].sum())),
    ("Agregateurs hybrides RQ1", int(repos["agregateur_hybride_rq1"].sum())),
    ("Occurrences dans agregateurs (> 100)", nb_occ_agg100),
    ("Contenus dans agregateurs (> 100)", s_stats[3]),
    ("Reutilises inter-depots", s_stats[4]),
    ("Reutilises inter-proprietaires", s_stats[5]),
    ("Reutilises D3 (inter-proprietaires hors forks)", s_stats[6]),
    ("Reutilises D4 (normalises hors forks)", s_stats[7]),
    ("Compositions completes", s_stats[8]),
    ("Dates de creation manquantes", s_stats[9]),
    ("Dates incoherentes", s_stats[10]),
    ("Licences manquantes", s_stats[11]),
    ("Etoiles manquantes", s_stats[12]),
    ("Observables hors agregateurs 50", s_stats[13]),
    ("Reutilises hors agregateurs 50", s_stats[14]),
    ("Observables hors agregateurs 100", s_stats[15]),
    ("Reutilises hors agregateurs 100", s_stats[16]),
    ("Observables hors agregateurs 200", s_stats[17]),
    ("Reutilises hors agregateurs 200", s_stats[18]),
]

bilan_df = pd.DataFrame(bilan, columns=["indicateur", "effectif"])
out_path = RESULTS_DIR / "bilan_preparation_full.csv"
bilan_df.to_csv(out_path, index=False, encoding="utf-8-sig", sep=";")
print("\n=== BILAN COMPLET ===")
print(bilan_df.to_string(index=False))
print(f"\nEnregistré dans : {out_path}")