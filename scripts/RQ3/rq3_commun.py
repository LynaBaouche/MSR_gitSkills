"""
RQ3 — Fonctions communes de chargement et de préparation des données.

Unité d'analyse : contenu distinct d'un SKILL.md (file_sha).
Réutilisation : présence chez au moins deux propriétaires distincts.

Les analyses utilisent la base commune du dataset complet.
"""

import sys
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path
from contextlib import closing

sys.path.append(str(Path(__file__).resolve().parent.parent))

from project_config import CLEAN_DB_PATH, RESULTS_DIR, FIGURES_DIR as FIG_DIR

RQ3_DIR = RESULTS_DIR / "RQ3"
RQ3_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Paramètres méthodologiques

SEUIL_AGREGATEUR = 100
SEUILS_SENSIBILITE = [50, 200, 500, 1000]

# Catégories de licences

PERMISSIVES = {
    "MIT", "MIT-0", "Apache-2.0", "BSD-2-Clause",
    "BSD-3-Clause", "0BSD", "ISC", "Unlicense",
    "CC0-1.0", "WTFPL", "BSL-1.0", "UPL-1.0",
    "Zlib", "CC-BY-4.0", "MulanPSL-2.0",
    "NCSA", "PostgreSQL", "Artistic-2.0",
}

COPYLEFT = {
    "GPL-2.0", "GPL-3.0", "AGPL-3.0",
    "LGPL-2.1", "LGPL-3.0", "MPL-2.0",
    "EPL-1.0", "EPL-2.0", "EUPL-1.1",
    "EUPL-1.2", "CC-BY-SA-4.0", "OSL-3.0",
}

ORDRE_LICENCES = [
    "Aucune", "Permissive", "Copyleft", "Non reconnue"
]

TRANCHES_ETOILES = [-1, 0, 9, 99, 999, np.inf]

LABELS_ETOILES = [
    "0", "1-9", "10-99", "100-999", ">=1000"
]


def connexion():
    """Ouvre la base commune en lecture seule."""

    return sqlite3.connect(
        f"{CLEAN_DB_PATH.as_uri()}?mode=ro",
        uri=True
    )


def categorie_licence(lic):
    """Classe les licences en quatre catégories."""

    if pd.isna(lic):
        return np.nan

    if lic == "":
        return "Aucune"

    if lic in PERMISSIVES:
        return "Permissive"

    if lic in COPYLEFT:
        return "Copyleft"

    return "Non reconnue"


def enrichir_table(t):
    """Construit les variables nécessaires aux analyses RQ3."""

    t["licence_cat"] = t["license"].map(
        categorie_licence
    )

    t["a_une_licence"] = t["licence_cat"].map(
        lambda c: np.nan if pd.isna(c)
        else int(c != "Aucune")
    )

    t["log_etoiles"] = np.log1p(t["stars"])

    t["tranche_etoiles"] = pd.cut(
        t["stars"],
        TRANCHES_ETOILES,
        labels=LABELS_ETOILES
    )

    t["fork_inconnu"] = (
        t["is_fork"].isna()
    ).astype(int)

    return t.reset_index(drop=True)


def table_principale(seuil=SEUIL_AGREGATEUR):
    """
    Lecture directe de la table skills.

    Les indicateurs de réutilisation sont déjà calculés
    dans la préparation commune.
    """

    requete = """
        SELECT
            s.file_sha,
            s.depot_reference AS repo_full_name,
            1 AS dedup_primary,
            s.discovered_at,
            s.proprietaire_reference AS owner,
            s.etoiles_reference AS stars,
            s.nb_forks_reference AS forks,
            s.is_fork_reference AS is_fork,
            s.licence_reference AS license,
            s.creation_depot_reference AS created_at,
            s.nb_proprietaires,
            s.nb_repos AS nb_depots,
            s.nb_occurrences,
            s.reutilise,
            s.reutilise_inter_repo AS reutilise_depots,
            s.age_depot_jours / 365.25 AS anciennete_ans,
            CASE
                WHEN r.nb_contenus_distincts > ?
                THEN 1 ELSE 0
            END AS agregateur
        FROM skills s
        JOIN repositories r
            ON r.full_name = s.depot_reference
    """

    with closing(connexion()) as conn:

        t = pd.read_sql_query(
            requete,
            conn,
            params=(seuil,)
        )

    return enrichir_table(t)


def table_recalculee(
        seuil=SEUIL_AGREGATEUR,
        reference="representant",
        exclure_agregateurs=False,
        non_forks_connus=False
):
    """
    Recalcule les indicateurs de diffusion en SQL.

    Utilisé lorsque la population ou le dépôt de référence
    change dans une analyse de sensibilité.
    """

    conditions = []

    if exclure_agregateurs:
        conditions.append(
            "r.nb_contenus_distincts <= :seuil"
        )

    if non_forks_connus:
        conditions.append("r.is_fork = 0")

    filtre = (
        "WHERE " + " AND ".join(conditions)
        if conditions else ""
    )

    if reference == "representant":

        ordre = """
            dedup_primary DESC,
            repo_full_name ASC,
            julianday(discovered_at) IS NULL,
            julianday(discovered_at) ASC,
            path ASC
        """

    elif reference == "plus_ancien":

        ordre = """
            julianday(created_at) IS NULL,
            julianday(created_at) ASC,
            repo_full_name ASC,
            path ASC
        """

    else:
        raise ValueError(
            f"Référence inconnue : {reference}"
        )

    requete = f"""
        WITH occurrences_filtrees AS (
            SELECT
                o.file_sha,
                o.repo_full_name,
                o.path,
                o.dedup_primary,
                o.discovered_at,
                r.owner,
                r.stars,
                r.forks,
                r.is_fork,
                r.license,
                r.created_at,
                r.nb_contenus_distincts
            FROM occurrences o
            JOIN repositories r
                ON r.full_name = o.repo_full_name
            {filtre}
        ),

        diffusion AS (
            SELECT
                file_sha,
                COUNT(DISTINCT owner) AS nb_proprietaires,
                COUNT(DISTINCT repo_full_name) AS nb_depots,
                COUNT(*) AS nb_occurrences
            FROM occurrences_filtrees
            GROUP BY file_sha
        ),

        representants AS (
            SELECT *,
                ROW_NUMBER() OVER (
                    PARTITION BY file_sha
                    ORDER BY {ordre}
                ) AS rang
            FROM occurrences_filtrees
        )

        SELECT
            r.file_sha,
            r.repo_full_name,
            1 AS dedup_primary,
            r.discovered_at,
            r.owner,
            r.stars,
            r.forks,
            r.is_fork,
            r.license,
            r.created_at,
            d.nb_proprietaires,
            d.nb_depots,
            d.nb_occurrences,

            CASE
                WHEN d.nb_proprietaires >= 2
                THEN 1 ELSE 0
            END AS reutilise,

            CASE
                WHEN d.nb_depots >= 2
                THEN 1 ELSE 0
            END AS reutilise_depots,

            CASE
                WHEN r.nb_contenus_distincts > :seuil
                THEN 1 ELSE 0
            END AS agregateur,

            CASE
                WHEN julianday(r.discovered_at)
                     >= julianday(r.created_at)
                THEN (
                    julianday(r.discovered_at)
                    - julianday(r.created_at)
                ) / 365.25
                ELSE NULL
            END AS anciennete_ans

        FROM representants r
        JOIN diffusion d
            ON d.file_sha = r.file_sha
        WHERE r.rang = 1
    """

    with closing(connexion()) as conn:

        # Les opérations temporaires volumineuses peuvent
        # utiliser le disque plutôt que seulement la RAM.
        conn.execute("PRAGMA temp_store = FILE")

        t = pd.read_sql_query(
            requete,
            conn,
            params={"seuil": seuil}
        )

    return enrichir_table(t)


def construire_table(
        occ=None,
        seuil=SEUIL_AGREGATEUR,
        reference="representant"
):
    """Construit la table d'analyse RQ3."""

    if occ is not None:
        raise ValueError(
            "Utiliser directement la base commune "
            "sans charger les occurrences dans pandas."
        )

    if reference == "representant":
        return table_principale(seuil)

    if reference == "plus_ancien":
        return table_recalculee(
            seuil=seuil,
            reference=reference
        )

    raise ValueError(reference)


def table_hors_agregateurs(
        occ=None,
        seuil=SEUIL_AGREGATEUR
):
    """Recalcule la réutilisation hors agrégateurs."""

    if occ is not None:
        raise ValueError(
            "Ne pas charger les occurrences dans pandas."
        )

    return table_recalculee(
        seuil=seuil,
        exclure_agregateurs=True
    )


def table_non_forks_connus(occ=None):
    """Recalcule la réutilisation hors forks et statuts inconnus."""

    if occ is not None:
        raise ValueError(
            "Ne pas charger les occurrences dans pandas."
        )

    return table_recalculee(
        non_forks_connus=True
    )