"""
RQ3 — Fonctions communes : chargement des données et construction de la table d'analyse.

Unité d'analyse : le contenu distinct d'un SKILL.md (file_sha), représenté par son
occurrence représentative (dedup_primary = 1). Le "dépôt de référence" est le dépôt
de cette occurrence (ce n'est PAS forcément le dépôt d'origine du contenu).

Variable dépendante : reutilise = 1 si le contenu apparaît chez >= 2 propriétaires distincts.
Variables explicatives : catégorie de licence, popularité (étoiles) du dépôt de référence.
Contrôles : ancienneté du dépôt de référence (années), statut d'agrégateur du dépôt de référence.
"""
import sys
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from project_config import CLEAN_DB_PATH, RESULTS_DIR, FIG_DIR  # noqa: E402

RQ3_DIR = RESULTS_DIR / "RQ3"
RQ3_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEUIL_AGREGATEUR = 100          # > 100 contenus distincts (choix commun de l'équipe)
SEUILS_SENSIBILITE = [50, 200]

# --- Catégorisation des licences (identifiants SPDX renvoyés par l'API GitHub) ---
PERMISSIVES = {
    "MIT", "MIT-0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "0BSD", "ISC",
    "Unlicense", "CC0-1.0", "WTFPL", "BSL-1.0", "UPL-1.0", "Zlib", "CC-BY-4.0",
    "MulanPSL-2.0", "NCSA", "PostgreSQL", "Artistic-2.0",
}
COPYLEFT = {
    "GPL-2.0", "GPL-3.0", "AGPL-3.0", "LGPL-2.1", "LGPL-3.0", "MPL-2.0",
    "EPL-1.0", "EPL-2.0", "EUPL-1.1", "EUPL-1.2", "CC-BY-SA-4.0", "OSL-3.0",
}


def categorie_licence(lic):
    if lic is None or (isinstance(lic, float) and np.isnan(lic)):
        return np.nan                       # métadonnées du dépôt non collectées
    if lic == "":
        return "Aucune"                     # aucun fichier de licence détecté
    if lic == "NOASSERTION":
        return "Non reconnue"               # fichier de licence présent mais non identifié
    if lic in PERMISSIVES:
        return "Permissive"
    if lic in COPYLEFT:
        return "Copyleft"
    return "Non reconnue"                   # licences rares restantes (LPPL, etc.)


ORDRE_LICENCES = ["Aucune", "Permissive", "Copyleft", "Non reconnue"]
TRANCHES_ETOILES = [-1, 0, 9, 99, 999, np.inf]
LABELS_ETOILES = ["0", "1-9", "10-99", "100-999", ">=1000"]


def charger_occurrences():
    """Charge les occurrences depuis la base commune préparée."""
    with sqlite3.connect(
            f"{CLEAN_DB_PATH.as_uri()}?mode=ro", uri=True
    ) as conn:
        return pd.read_sql_query("""
            SELECT a.file_sha, a.repo_full_name,
                   a.dedup_primary, a.discovered_at,
                   r.owner, r.stars, r.forks,
                   r.is_fork, r.license, r.created_at
            FROM occurrences a
            JOIN repositories r
                ON r.full_name = a.repo_full_name
        """, conn)


def agregateurs(occ, seuil=SEUIL_AGREGATEUR):
    """Dépôts contenant strictement plus de `seuil` contenus distincts."""
    n = occ.groupby("repo_full_name")["file_sha"].nunique()
    return set(n[n > seuil].index)


def construire_table(occ=None, seuil=SEUIL_AGREGATEUR, reference="representant"):
    """
    Une ligne par contenu distinct.
    reference = "representant" : dépôt de l'occurrence dedup_primary = 1 (analyse principale)
    reference = "plus_ancien"  : dépôt le plus anciennement créé parmi les copies (sensibilité)
    """
    if occ is None:
        occ = charger_occurrences()
    agg = agregateurs(occ, seuil)

    diffusion = occ.groupby("file_sha").agg(
        nb_proprietaires=("owner", "nunique"),
        nb_depots=("repo_full_name", "nunique"),
        nb_occurrences=("repo_full_name", "size"),
    )

    if reference == "representant":
        ref = occ[occ["dedup_primary"] == 1].copy()
    elif reference == "plus_ancien":
        tmp = occ.copy()
        tmp["_cr"] = pd.to_datetime(tmp["created_at"], utc=True, format="ISO8601")
        tmp = tmp.sort_values(["file_sha", "_cr", "repo_full_name"], na_position="last")
        ref = tmp.drop_duplicates("file_sha").drop(columns="_cr")
    else:
        raise ValueError(reference)

    t = ref.merge(diffusion, left_on="file_sha", right_index=True, how="left")
    t["reutilise"] = (t["nb_proprietaires"] >= 2).astype(int)
    t["reutilise_depots"] = (t["nb_depots"] >= 2).astype(int)

    t["licence_cat"] = t["license"].map(categorie_licence)
    t["a_une_licence"] = t["licence_cat"].map(
        lambda c: np.nan if pd.isna(c) else int(c != "Aucune"))
    t["log_etoiles"] = np.log1p(t["stars"])
    t["tranche_etoiles"] = pd.cut(t["stars"], TRANCHES_ETOILES, labels=LABELS_ETOILES)

    created = pd.to_datetime(t["created_at"], utc=True, format="ISO8601")
    discovered = pd.to_datetime(t["discovered_at"], utc=True, format="ISO8601")
    t["anciennete_ans"] = (
            (discovered - created).dt.total_seconds()
            / (86400 * 365.25)
    )
    t.loc[t["anciennete_ans"] < 0, "anciennete_ans"] = np.nan   # incohérences chronologiques

    t["agregateur"] = t["repo_full_name"].isin(agg).astype(int)
    t["fork_inconnu"] = t["is_fork"].isna().astype(int)
    return t.reset_index(drop=True)


def selectionner_representants(occ):
    """Conserve le représentant initial s'il est encore observable."""
    occ = occ.copy()

    ref = occ.sort_values(
        ["file_sha", "dedup_primary", "repo_full_name", "discovered_at"],
        ascending=[True, False, True, True]
    ).drop_duplicates("file_sha")

    occ["dedup_primary"] = 0
    occ.loc[ref.index, "dedup_primary"] = 1

    return occ


def table_hors_agregateurs(occ=None, seuil=SEUIL_AGREGATEUR):
    """Recalcule la réutilisation après exclusion des agrégateurs."""
    if occ is None:
        occ = charger_occurrences()

    agg = agregateurs(occ, seuil)

    occ_sans = occ[~occ["repo_full_name"].isin(agg)].copy()
    occ_sans = selectionner_representants(occ_sans)

    return construire_table(occ_sans, seuil=seuil)


def table_non_forks_connus(occ=None):
    """Recalcule la réutilisation parmi les non-forks connus."""
    if occ is None:
        occ = charger_occurrences()

    agg = agregateurs(occ)

    occ_sans = occ[occ["is_fork"] == 0].copy()
    occ_sans = selectionner_representants(occ_sans)

    t = construire_table(occ_sans)
    t["agregateur"] = t["repo_full_name"].isin(agg).astype(int)

    return t
