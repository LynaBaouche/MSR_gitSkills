
import sys
import sqlite3
import time
import gc

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from scipy.special import expit
from scipy.stats import norm, chi2
from statsmodels.stats.multitest import multipletests

sys.path.append(
    str(Path(__file__).resolve().parents[1])
)

from project_config import (
    FULL_CLEAN_DB_PATH,
    RESULTS_DIR
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

RQ2_DIR = RESULTS_DIR / "RQ2"

RQ2_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CHUNK_SIZE = 100000
MAX_ITER = 200
TOLERANCE = 1e-8
ALPHA = 0.05

Z_CRITIQUE = norm.ppf(
    1 - ALPHA / 2
)

debut_total = time.perf_counter()

print(
    "=== ANALYSE DE SENSIBILITE RQ2 "
    "- DATASET COMPLET ==="
)


def verifier(condition, message):

    if not condition:
        raise ValueError(message)

    print(message + " : OK")


def exporter(df, nom):

    chemin = RQ2_DIR / nom

    df.to_csv(
        chemin,
        sep=";",
        encoding="utf-8-sig",
        index=False
    )

    verifier(
        chemin.exists()
        and chemin.stat().st_size > 0,
        "Export " + nom
    )


def lire_csv(nom):

    return pd.read_csv(
        RQ2_DIR / nom,
        sep=";",
        encoding="utf-8-sig"
    )


# ============================================================
# 2. CONNEXION A LA BASE COMPLETE
# ============================================================

conn = sqlite3.connect(
    FULL_CLEAN_DB_PATH.as_uri() + "?mode=ro",
    uri=True
)

conn.execute(
    "PRAGMA cache_size = -32768"
)

conn.execute(
    "PRAGMA temp_store = FILE"
)


# ============================================================
# 3. DEFINITION DES POPULATIONS
# ============================================================

condition_contenu = """
    body_chars IS NOT NULL
    AND frontmatter_valid IS NOT NULL
    AND reutilise IS NOT NULL
"""

condition_composition = """
    composition_complete = 1
    AND has_scripts IS NOT NULL
    AND has_references IS NOT NULL
    AND sibling_count IS NOT NULL
    AND reutilise IS NOT NULL
"""

condition_composition_collectee = f"""
    ({condition_contenu})
    AND composition_fetched = 1
    AND has_scripts IS NOT NULL
    AND has_references IS NOT NULL
    AND sibling_count IS NOT NULL
"""

populations = {
    "Contenu": condition_contenu,
    "Composition": condition_composition,
    "Composition_collectee":
        condition_composition_collectee
}

effectifs_reference = {}

print("\n=== POPULATIONS DE REFERENCE ===")

for nom, condition in populations.items():

    n = conn.execute(f"""
        SELECT COUNT(*)
        FROM skills
        WHERE {condition}
    """).fetchone()[0]

    effectifs_reference[nom] = n

    print(nom, ":", n)

bilan_preparation = lire_csv(
    "bilan_populations.csv"
)

for nom, libelle in [
    ("Contenu", "Population contenu"),
    ("Composition", "Population composition")
]:

    reference = bilan_preparation.loc[
        bilan_preparation["population"]
        == libelle,
        "effectif"
    ].iloc[0]

    verifier(
        effectifs_reference[nom] == reference,
        "Concordance avec preparation.py - " + nom
    )

verifier(
    effectifs_reference["Composition_collectee"]
    >= effectifs_reference["Composition"],
    "Coherence des populations de composition"
)


# ============================================================
# 4. DEFINITION DES SCENARIOS
# ============================================================

scenarios = [
    {
        "nom": "S0_reference",
        "cible": "reutilise",
        "filtre": "1 = 1",
        "modeles": ["M1", "M2"],
        "composition": "Composition"
    },
    {
        "nom": "S1_hors_agregateurs_100",
        "cible": "reutilise_hors_agregateurs_100",
        "filtre": "1 = 1",
        "modeles": ["M1", "M2"],
        "composition": "Composition"
    },
    {
        "nom": "S2_hors_agregateurs_50",
        "cible": "reutilise_hors_agregateurs_50",
        "filtre": "1 = 1",
        "modeles": ["M1", "M2"],
        "composition": "Composition"
    },
    {
        "nom": "S3_hors_agregateurs_200",
        "cible": "reutilise_hors_agregateurs_200",
        "filtre": "1 = 1",
        "modeles": ["M1", "M2"],
        "composition": "Composition"
    },
    {
        "nom": "S4_non_forks_connus",
        "cible": "reutilise_non_forks_connus",
        "filtre": "1 = 1",
        "modeles": ["M1", "M2"],
        "composition": "Composition"
    },
    {
        "nom": "S5_sans_contenus_repares",
        "cible": "reutilise",
        "filtre": "contenu_repare = 0",
        "modeles": ["M1", "M2"],
        "composition": "Composition"
    },
    {
        "nom": "S6_composition_collectee",
        "cible": "reutilise",
        "filtre": "1 = 1",
        "modeles": ["M2"],
        "composition": "Composition_collectee"
    }
]


# ============================================================
# 5. VARIABLES EXPLICATIVES
# ============================================================

variables_m1 = [
    "log_body_chars",
    "frontmatter_valid"
]

variables_m2 = [
    "log_body_chars",
    "frontmatter_valid",
    "has_scripts",
    "has_references",
    "log_sibling_count"
]

variables_quantitatives = [
    "log_body_chars",
    "log_sibling_count"
]

resultats_lineaires = []
resultats_quadratiques = []
resultats_wald = []
resultats_ajustement = []
resultats_populations = []
resultats_centres = []
resultats_contrastes = []


# ============================================================
# 6. CHARGEMENT OPTIMISE D'UN SCENARIO
# ============================================================

def charger_population(scenario, nom_modele):

    nom_scenario = scenario["nom"]
    cible = scenario["cible"]
    filtre = scenario["filtre"]

    nom_population = (
        "Contenu"
        if nom_modele == "M1"
        else scenario["composition"]
    )

    variables = (
        variables_m1
        if nom_modele == "M1"
        else variables_m2
    )

    condition_base = populations[
        nom_population
    ]

    condition_avant = f"""
        ({condition_base})
        AND ({filtre})
    """

    condition_finale = f"""
        ({condition_avant})
        AND {cible} IS NOT NULL
    """

    n_reference = effectifs_reference[
        nom_population
    ]

    n_avant = conn.execute(f"""
        SELECT COUNT(*)
        FROM skills
        WHERE {condition_avant}
    """).fetchone()[0]

    bilan = pd.read_sql_query(f"""
        SELECT
            COUNT(*) AS effectif,
            COUNT(DISTINCT file_sha) AS distincts,
            SUM({cible} = 1) AS reutilises,
            SUM({cible} = 0) AS non_reutilises,
            SUM(
                CASE
                    WHEN {cible} NOT IN (0, 1)
                    THEN 1 ELSE 0
                END
            ) AS cibles_invalides,
            SUM(
                proprietaire_reference IS NULL
            ) AS proprietaires_manquants
        FROM skills
        WHERE {condition_finale}
    """, conn).iloc[0]

    n = int(bilan["effectif"])

    nb_reutilises = int(
        bilan["reutilises"]
    )

    nb_non_reutilises = int(
        bilan["non_reutilises"]
    )

    nb_exclus_filtre = (
        n_reference - n_avant
    )

    nb_non_observables = n_avant - n

    verifier(
        n == bilan["distincts"],
        "Unicite des contenus"
    )

    verifier(
        bilan["cibles_invalides"] == 0,
        "Validite de la cible"
    )

    verifier(
        bilan["proprietaires_manquants"] == 0,
        "Absence de proprietaires manquants"
    )

    verifier(
        nb_reutilises > 0
        and nb_non_reutilises > 0,
        "Presence des deux groupes"
    )

    verifier(
        n_reference
        == n
        + nb_exclus_filtre
        + nb_non_observables,
        "Conservation des effectifs"
    )

    proprietaires = pd.read_sql_query(f"""
        SELECT DISTINCT proprietaire_reference
        FROM skills
        WHERE {condition_finale}
        ORDER BY proprietaire_reference
    """, conn)

    mapping = {
        proprietaire: indice
        for indice, proprietaire in enumerate(
            proprietaires["proprietaire_reference"]
        )
    }

    nb_proprietaires = len(mapping)

    X = np.empty(
        (n, len(variables)),
        dtype=np.float64
    )

    y = np.empty(
        n,
        dtype=np.int8
    )

    groupes = np.empty(
        n,
        dtype=np.int32
    )

    colonnes_sql = [
        "body_chars",
        "frontmatter_valid"
    ]

    if nom_modele == "M2":

        colonnes_sql += [
            "has_scripts",
            "has_references",
            "sibling_count"
        ]

    colonnes_sql += [
        cible,
        "proprietaire_reference"
    ]

    requete = f"""
        SELECT {", ".join(colonnes_sql)}
        FROM skills
        WHERE {condition_finale}
    """

    position = 0

    for bloc in pd.read_sql_query(
        requete,
        conn,
        chunksize=CHUNK_SIZE
    ):

        fin = position + len(bloc)

        if bloc.isna().any().any():

            raise ValueError(
                "Valeurs manquantes inattendues."
            )

        if not bloc[cible].isin([0, 1]).all():

            raise ValueError(
                "Valeur de cible invalide."
            )

        for j, variable in enumerate(variables):

            if variable == "log_body_chars":

                valeurs = bloc[
                    "body_chars"
                ].to_numpy(dtype=float)

                if np.any(valeurs < 0):

                    raise ValueError(
                        "Taille negative."
                    )

                X[position:fin, j] = np.log1p(
                    valeurs
                )

            elif variable == "log_sibling_count":

                valeurs = bloc[
                    "sibling_count"
                ].to_numpy(dtype=float)

                if np.any(valeurs < 0):

                    raise ValueError(
                        "Nombre d'annexes negatif."
                    )

                X[position:fin, j] = np.log1p(
                    valeurs
                )

            else:

                if not bloc[variable].isin(
                    [0, 1]
                ).all():

                    raise ValueError(
                        "Variable binaire invalide."
                    )

                X[position:fin, j] = bloc[
                    variable
                ].to_numpy(dtype=float)

        y[position:fin] = bloc[
            cible
        ].to_numpy(dtype=np.int8)

        codes = bloc[
            "proprietaire_reference"
        ].map(mapping)

        if codes.isna().any():

            raise ValueError(
                "Proprietaire non reconnu."
            )

        groupes[position:fin] = codes.to_numpy(
            dtype=np.int32
        )

        position = fin

    verifier(
        position == n,
        "Conservation des observations"
    )

    verifier(
        int(y.sum()) == nb_reutilises,
        "Conservation des contenus reutilises"
    )

    verifier(
        np.unique(groupes).size
        == nb_proprietaires,
        "Conservation des proprietaires"
    )

    verifier(
        np.isfinite(X).all(),
        "Validite des variables explicatives"
    )

    informations = {
        "scenario": nom_scenario,
        "modele": nom_modele,
        "population": nom_population,
        "cible": cible,
        "effectif_reference": n_reference,
        "nb_exclus_filtre": nb_exclus_filtre,
        "nb_non_observables": nb_non_observables,
        "effectif": n,
        "nb_reutilises": nb_reutilises,
        "nb_non_reutilises": nb_non_reutilises,
        "taux_reutilisation_pct":
            100 * nb_reutilises / n,
        "nb_proprietaires": nb_proprietaires
    }

    resultats_populations.append(
        informations.copy()
    )

    print("Population :", nom_population)
    print("Effectif initial :", n_reference)
    print("Exclus par filtre :", nb_exclus_filtre)
    print("Non observables :", nb_non_observables)
    print("Effectif analyse :", n)
    print("Reutilises :", nb_reutilises)

    print(
        "Taux de reutilisation :",
        round(
            informations["taux_reutilisation_pct"],
            4
        ),
        "%"
    )

    print(
        "Memoire des tableaux :",
        round(
            (
                X.nbytes
                + y.nbytes
                + groupes.nbytes
            ) / 1024**2,
            2
        ),
        "Mio"
    )

    del proprietaires, mapping

    gc.collect()

    return X, y, groupes, variables, informations


# ============================================================
# 7. CONSTRUCTION DES MATRICES PAR BLOCS
# ============================================================

def construire_bloc(
    X,
    debut,
    fin,
    centres,
    indices_quadratiques
):

    valeurs = X[debut:fin]

    p = X.shape[1]

    Z = np.empty(
        (
            len(valeurs),
            1 + p + len(indices_quadratiques)
        ),
        dtype=np.float64
    )

    Z[:, 0] = 1.0

    Z[:, 1:1 + p] = valeurs - centres

    for j, indice in enumerate(
        indices_quadratiques
    ):

        Z[:, 1 + p + j] = (
            Z[:, 1 + indice] ** 2
        )

    return Z


# ============================================================
# 8. ESTIMATEUR LOGISTIQUE PAR BLOCS
# ============================================================

def ajuster_logit(
    X,
    y,
    groupes,
    variables,
    quadratique=False,
    verbose=True
):

    n, p = X.shape

    nb_proprietaires = int(
        groupes.max()
    ) + 1

    centres = np.zeros(p)

    indices_quadratiques = []

    noms = ["const"] + list(variables)

    if quadratique:

        for j, variable in enumerate(variables):

            if variable in variables_quantitatives:

                centres[j] = X[:, j].mean()

                indices_quadratiques.append(j)

                noms.append(
                    variable + "_carre"
                )

    k = len(noms)

    verifier(
        n > k
        and nb_proprietaires > 1,
        "Dimensions du modele"
    )

    taux = float(y.mean())

    verifier(
        0 < taux < 1,
        "Validite du taux de reutilisation"
    )

    beta = np.zeros(k)

    beta[0] = np.log(
        taux / (1 - taux)
    )

    def calculer(beta, derivees=True):

        ll = 0.0

        gradient = np.zeros(k)

        information = np.zeros((k, k))

        for debut in range(
            0, n, CHUNK_SIZE
        ):

            fin = min(
                debut + CHUNK_SIZE,
                n
            )

            Z = construire_bloc(
                X,
                debut,
                fin,
                centres,
                indices_quadratiques
            )

            y_bloc = y[debut:fin]

            eta = Z @ beta

            ll += np.sum(
                -np.logaddexp(
                    0,
                    (1 - 2 * y_bloc) * eta
                )
            )

            if derivees:

                probabilites = expit(eta)

                residus = (
                    y_bloc - probabilites
                )

                gradient += Z.T @ residus

                poids = (
                    probabilites
                    * (1 - probabilites)
                )

                information += (
                    Z.T @ (
                        Z * poids[:, None]
                    )
                )

        return ll, gradient, information

    convergence = False

    # Newton-Raphson avec reduction du pas.

    for iteration in range(
        1, MAX_ITER + 1
    ):

        ll, gradient, information = calculer(
            beta
        )

        direction = np.linalg.solve(
            information,
            gradient
        )

        pas = 1.0

        for tentative in range(30):

            beta_nouveau = (
                beta + pas * direction
            )

            ll_nouveau, _, _ = calculer(
                beta_nouveau,
                derivees=False
            )

            if (
                np.isfinite(ll_nouveau)
                and ll_nouveau >= ll - 1e-8
            ):

                break

            pas *= 0.5

        else:

            raise RuntimeError(
                "Echec de la recherche du pas."
            )

        variation = np.max(
            np.abs(beta_nouveau - beta)
        )

        beta = beta_nouveau

        if verbose:

            print(
                f"Iteration {iteration}"
                f" - LL = {ll_nouveau:.6f}"
                f" - Variation = {variation:.3e}",
                flush=True
            )

        if variation < TOLERANCE:

            convergence = True

            break

    verifier(
        convergence,
        "Convergence du modele"
    )

    ll, gradient, information = calculer(
        beta
    )

    verifier(
        np.max(np.abs(gradient)) / n < 1e-8,
        "Gradient final proche de zero"
    )

    # ========================================================
    # 8.1. COVARIANCE ROBUSTE PAR PROPRIETAIRE
    # ========================================================

    scores_groupes = np.zeros(
        (nb_proprietaires, k),
        dtype=np.float64
    )

    for debut in range(
        0, n, CHUNK_SIZE
    ):

        fin = min(
            debut + CHUNK_SIZE,
            n
        )

        Z = construire_bloc(
            X,
            debut,
            fin,
            centres,
            indices_quadratiques
        )

        probabilites = expit(
            Z @ beta
        )

        residus = (
            y[debut:fin] - probabilites
        )

        groupes_bloc = groupes[debut:fin]

        for j in range(k):

            scores_groupes[:, j] += np.bincount(
                groupes_bloc,
                weights=Z[:, j] * residus,
                minlength=nb_proprietaires
            )

    verifier(
        np.allclose(
            scores_groupes.sum(axis=0),
            gradient,
            rtol=1e-6,
            atol=1e-5
        ),
        "Concordance des scores par proprietaire"
    )

    inverse_information = np.linalg.inv(
        information
    )

    matrice_scores = (
        scores_groupes.T @ scores_groupes
    )

    correction = (
        nb_proprietaires
        / (nb_proprietaires - 1)
        * (n - 1)
        / (n - k)
    )

    covariance = (
        correction
        * inverse_information
        @ matrice_scores
        @ inverse_information
    )

    covariance = (
        covariance + covariance.T
    ) / 2

    verifier(
        np.isfinite(covariance).all()
        and np.all(
            np.diag(covariance) > 0
        ),
        "Validite de la covariance robuste"
    )

    erreurs = np.sqrt(
        np.diag(covariance)
    )

    p_values = 2 * norm.sf(
        np.abs(beta / erreurs)
    )

    ic_inf = beta - Z_CRITIQUE * erreurs

    ic_sup = beta + Z_CRITIQUE * erreurs

    # ========================================================
    # 8.2. INDICATEURS D'AJUSTEMENT
    # ========================================================

    nb_reutilises = int(y.sum())

    ll_null = (
        nb_reutilises * np.log(taux)
        + (n - nb_reutilises)
        * np.log1p(-taux)
    )

    verifier(
        np.isfinite(beta).all()
        and np.isfinite(erreurs).all()
        and np.all(
            (p_values >= 0)
            & (p_values <= 1)
        ),
        "Validite des estimations"
    )

    return {
        "noms": noms,
        "beta": beta,
        "centres": centres.copy(),
        "covariance": covariance,
        "erreurs": erreurs,
        "p_values": p_values,
        "ic_inf": ic_inf,
        "ic_sup": ic_sup,
        "log_likelihood": ll,
        "log_likelihood_null": ll_null,
        "pseudo_r2_mcfadden":
            1 - ll / ll_null,
        "AIC": 2 * k - 2 * ll,
        "BIC": np.log(n) * k - 2 * ll,
        "convergence": convergence
    }


# ============================================================
# 9. TEST DE WALD CONJOINT ROBUSTE
# ============================================================

def test_wald_conjoint(resultat, termes):

    indices = [
        resultat["noms"].index(terme)
        for terme in termes
    ]

    beta = resultat["beta"][indices]

    covariance = resultat["covariance"][
        np.ix_(indices, indices)
    ]

    verifier(
        np.all(
            np.linalg.eigvalsh(covariance) > 0
        ),
        "Covariance de Wald definie positive"
    )

    statistique = float(
        beta.T @ np.linalg.solve(
            covariance,
            beta
        )
    )

    ddl = len(indices)

    p_value = float(
        chi2.sf(statistique, ddl)
    )

    verifier(
        statistique >= 0
        and 0 <= p_value <= 1,
        "Validite du test de Wald"
    )

    return statistique, ddl, p_value


# ============================================================
# 10. VALIDATION NUMERIQUE CONTRE STATSMODELS
# ============================================================

print("\n=== VALIDATION NUMERIQUE ===")

rng = np.random.default_rng(42)

n_test = 2000

X_test = np.column_stack([
    rng.normal(8, 1.5, n_test),
    rng.binomial(1, 0.85, n_test)
])

groupes_test = np.repeat(
    np.arange(200),
    10
)

z = (
    X_test[:, 0]
    - X_test[:, 0].mean()
)

effets_groupes = rng.normal(
    0, 0.4, 200
)

eta_test = (
    -2
    + 0.3 * z
    + 0.6 * X_test[:, 1]
    + 0.08 * z ** 2
    + effets_groupes[groupes_test]
)

y_test = rng.binomial(
    1,
    expit(eta_test)
).astype(np.int8)

for quadratique in [False, True]:

    if quadratique:

        Z_test = np.column_stack([
            np.ones(n_test),
            z,
            X_test[:, 1],
            z ** 2
        ])

    else:

        Z_test = sm.add_constant(
            X_test
        )

    reference = sm.Logit(
        y_test,
        Z_test
    ).fit(
        disp=False,
        maxiter=200,
        cov_type="cluster",
        cov_kwds={
            "groups": groupes_test,
            "use_correction": True
        }
    )

    optimise = ajuster_logit(
        X_test,
        y_test,
        groupes_test,
        variables_m1,
        quadratique=quadratique,
        verbose=False
    )

    verifier(
        np.allclose(
            optimise["beta"],
            reference.params,
            rtol=1e-6,
            atol=1e-8
        ),
        "Concordance des coefficients"
    )

    verifier(
        np.allclose(
            optimise["covariance"],
            reference.cov_params(),
            rtol=1e-6,
            atol=1e-8
        ),
        "Concordance de la covariance"
    )

    verifier(
        np.allclose(
            optimise["p_values"],
            reference.pvalues,
            rtol=1e-6,
            atol=1e-8
        ),
        "Concordance des p-values"
    )

    verifier(
        np.isclose(
            optimise["log_likelihood"],
            reference.llf
        ),
        "Concordance de la log-vraisemblance"
    )

    if quadratique:

        stat, ddl, p = test_wald_conjoint(
            optimise,
            [
                "log_body_chars",
                "log_body_chars_carre"
            ]
        )

        R = np.array([
            [0, 1, 0, 0],
            [0, 0, 0, 1]
        ])

        wald_reference = reference.wald_test(
            R,
            use_f=False,
            scalar=True
        )

        verifier(
            np.isclose(
                stat,
                float(
                    wald_reference.statistic
                ),
                rtol=1e-6,
                atol=1e-8
            )
            and np.isclose(
                p,
                float(
                    wald_reference.pvalue
                ),
                rtol=1e-6,
                atol=1e-12
            )
            and ddl == 2,
            "Concordance du test de Wald"
        )

del X_test, y_test, groupes_test
del Z_test, reference, optimise

gc.collect()


# ============================================================
# 11. CONTRASTES QUADRATIQUES COMPARABLES
# ============================================================

# Valeurs fixees a partir de la population
# de composition complete du modele M2.
#
# Elles restent identiques dans tous les scenarios
# afin de permettre une comparaison coherente.

contrastes_reference = {
    "log_body_chars": [
        ("Q1_vers_Q3", 2028, 8933)
    ],
    "log_sibling_count": [
        ("0_vers_1", 0, 1),
        ("0_vers_4", 0, 4)
    ]
}


def calculer_contrastes(
    resultat,
    variables,
    informations,
    X
):

    for variable in variables:

        if variable not in contrastes_reference:

            continue

        j = variables.index(variable)

        centre = resultat["centres"][j]

        indice_lineaire = resultat[
            "noms"
        ].index(variable)

        indice_carre = resultat[
            "noms"
        ].index(variable + "_carre")

        for nom, valeur_a, valeur_b in (
            contrastes_reference[variable]
        ):

            z_a = (
                np.log1p(valeur_a) - centre
            )

            z_b = (
                np.log1p(valeur_b) - centre
            )

            contraste = np.zeros(
                len(resultat["beta"])
            )

            contraste[indice_lineaire] = (
                z_b - z_a
            )

            contraste[indice_carre] = (
                z_b ** 2 - z_a ** 2
            )

            log_or = float(
                contraste @ resultat["beta"]
            )

            variance = float(
                contraste
                @ resultat["covariance"]
                @ contraste
            )

            verifier(
                variance >= -1e-10,
                "Validite de la variance du contraste"
            )

            erreur = np.sqrt(
                max(variance, 0)
            )

            verifier(
                erreur > 0,
                "Erreur standard du contraste positive"
            )

            p_value = float(
                2 * norm.sf(
                    abs(log_or / erreur)
                )
            )

            dans_plage = (
                X[:, j].min()
                <= np.log1p(valeur_a)
                <= X[:, j].max()
                and X[:, j].min()
                <= np.log1p(valeur_b)
                <= X[:, j].max()
            )

            resultats_contrastes.append({
                **informations,
                "variable": variable,
                "contraste": nom,
                "valeur_initiale": valeur_a,
                "valeur_finale": valeur_b,
                "log_odds_ratio": log_or,
                "odds_ratio": np.exp(log_or),
                "ic95_inf": np.exp(
                    log_or - Z_CRITIQUE * erreur
                ),
                "ic95_sup": np.exp(
                    log_or + Z_CRITIQUE * erreur
                ),
                "p_value": p_value,
                "dans_plage_observee": dans_plage
            })


# ============================================================
# 12. ENREGISTREMENT DES RESULTATS
# ============================================================

def enregistrer_ajustement(
    resultat,
    informations,
    specification
):

    resultats_ajustement.append({
        **informations,
        "specification": specification,
        "log_likelihood":
            resultat["log_likelihood"],
        "log_likelihood_null":
            resultat["log_likelihood_null"],
        "pseudo_r2_mcfadden":
            resultat["pseudo_r2_mcfadden"],
        "AIC": resultat["AIC"],
        "BIC": resultat["BIC"],
        "convergence":
            resultat["convergence"]
    })


def enregistrer_lineaire(
    resultat,
    variables,
    informations
):

    for variable in variables:

        j = resultat["noms"].index(
            variable
        )

        resultats_lineaires.append({
            **informations,
            "variable": variable,
            "coefficient":
                resultat["beta"][j],
            "erreur_standard_robuste":
                resultat["erreurs"][j],
            "odds_ratio":
                np.exp(resultat["beta"][j]),
            "ic95_inf":
                np.exp(resultat["ic_inf"][j]),
            "ic95_sup":
                np.exp(resultat["ic_sup"][j]),
            "p_value":
                resultat["p_values"][j]
        })

    enregistrer_ajustement(
        resultat,
        informations,
        "lineaire"
    )


def enregistrer_quadratique(
    resultat,
    variables,
    informations,
    X
):

    for j, terme in enumerate(
        resultat["noms"]
    ):

        resultats_quadratiques.append({
            **informations,
            "terme": terme,
            "coefficient":
                resultat["beta"][j],
            "erreur_standard_robuste":
                resultat["erreurs"][j],
            "ic95_inf":
                resultat["ic_inf"][j],
            "ic95_sup":
                resultat["ic_sup"][j],
            "p_value":
                resultat["p_values"][j]
        })

    for j, variable in enumerate(variables):

        if variable in variables_quantitatives:

            termes = [
                variable,
                variable + "_carre"
            ]

            resultats_centres.append({
                **informations,
                "variable": variable,
                "centre":
                    resultat["centres"][j]
            })

        else:

            termes = [variable]

        statistique, ddl, p_value = (
            test_wald_conjoint(
                resultat,
                termes
            )
        )

        ligne = {
            **informations,
            "variable": variable,
            "termes_testes":
                " + ".join(termes),
            "statistique_wald":
                statistique,
            "degres_liberte": ddl,
            "p_value": p_value,
            "odds_ratio": np.nan,
            "ic95_inf": np.nan,
            "ic95_sup": np.nan
        }

        # Un OR constant est interpretable
        # uniquement pour les variables binaires.

        if len(termes) == 1:

            indice = resultat["noms"].index(
                variable
            )

            ligne["odds_ratio"] = np.exp(
                resultat["beta"][indice]
            )

            ligne["ic95_inf"] = np.exp(
                resultat["ic_inf"][indice]
            )

            ligne["ic95_sup"] = np.exp(
                resultat["ic_sup"][indice]
            )

            verifier(
                np.isclose(
                    p_value,
                    resultat["p_values"][indice],
                    rtol=1e-8,
                    atol=1e-12
                ),
                "Concordance Wald et test z"
            )

        resultats_wald.append(ligne)

    calculer_contrastes(
        resultat,
        variables,
        informations,
        X
    )

    enregistrer_ajustement(
        resultat,
        informations,
        "quadratique"
    )


# ============================================================
# 13. EXECUTION DES SCENARIOS
# ============================================================

print("\n=== ANALYSE DE SENSIBILITE ===")

for scenario in scenarios:

    print(
        "\n" + "=" * 60
    )

    print(
        "SCENARIO :", scenario["nom"]
    )

    print("=" * 60)

    debut_scenario = time.perf_counter()

    for nom_modele in scenario["modeles"]:

        print(
            "\n=== MODELE :", nom_modele, "==="
        )

        debut_modele = time.perf_counter()

        X, y, groupes, variables, informations = (
            charger_population(
                scenario,
                nom_modele
            )
        )

        print("\n--- Modele initial ---")

        resultat = ajuster_logit(
            X,
            y,
            groupes,
            variables,
            quadratique=False
        )

        enregistrer_lineaire(
            resultat,
            variables,
            informations
        )

        print("\n--- Modele quadratique ---")

        resultat_quad = ajuster_logit(
            X,
            y,
            groupes,
            variables,
            quadratique=True
        )

        verifier(
            resultat_quad["log_likelihood"]
            >= resultat["log_likelihood"] - 1e-6,
            "Coherence des modeles emboites"
        )

        enregistrer_quadratique(
            resultat_quad,
            variables,
            informations,
            X
        )

        print(
            "Temps du modele :",
            round(
                (
                    time.perf_counter()
                    - debut_modele
                ) / 60,
                2
            ),
            "minutes"
        )

        del X, y, groupes, variables
        del resultat, resultat_quad
        del informations

        gc.collect()

    print(
        "\nTemps du scenario :",
        round(
            (
                time.perf_counter()
                - debut_scenario
            ) / 60,
            2
        ),
        "minutes"
    )

    # Sauvegarde intermediaire.
    # Ces fichiers sont partiels tant que
    # les sept scenarios ne sont pas termines.

    exporter(
        pd.DataFrame(resultats_lineaires),
        "sensibilite_lineaire_partielle.csv"
    )

    exporter(
        pd.DataFrame(resultats_wald),
        "sensibilite_wald_partielle.csv"
    )

conn.close()


# ============================================================
# 14. CONSTRUCTION DES TABLEAUX FINAUX
# ============================================================

sensibilite = pd.DataFrame(
    resultats_lineaires
)

sensibilite_quad = pd.DataFrame(
    resultats_quadratiques
)

wald = pd.DataFrame(
    resultats_wald
)

ajustements = pd.DataFrame(
    resultats_ajustement
)

bilan = pd.DataFrame(
    resultats_populations
)

centres = pd.DataFrame(
    resultats_centres
)

contrastes = pd.DataFrame(
    resultats_contrastes
)


# ============================================================
# 15. CORRECTION DE HOLM
# ============================================================

def corriger_holm(df):

    df = df.copy()

    df["p_value_holm"] = (
        df.groupby(
            ["scenario", "modele"]
        )["p_value"].transform(
            lambda p: multipletests(
                p,
                alpha=ALPHA,
                method="holm"
            )[1]
        )
    )

    df["significatif_holm"] = (
        df["p_value_holm"] <= ALPHA
    )

    verifier(
        df["p_value_holm"].notna().all(),
        "Correction de Holm complete"
    )

    verifier(
        (
            df["p_value_holm"]
            >= df["p_value"] - 1e-15
        ).all(),
        "Coherence de Holm"
    )

    return df


sensibilite = corriger_holm(
    sensibilite
)

wald = corriger_holm(
    wald
)

# Les contrastes sont des analyses descriptives
# complementaires avec IC individuels.
# Ils ne constituent pas les cinq hypotheses
# principales du modele quadratique.


# ============================================================
# 16. VERIFICATION DES RESULTATS
# ============================================================

print("\n=== CONTROLES FINAUX ===")

verifier(
    len(sensibilite) == 47,
    "Nombre de coefficients lineaires"
)

verifier(
    len(wald) == 47,
    "Nombre de tests de Wald"
)

# Six M1 quadratiques avec 4 coefficients.
# Sept M2 quadratiques avec 8 coefficients.
# Total : 6 * 4 + 7 * 8 = 80.

verifier(
    len(sensibilite_quad) == 80,
    "Nombre de coefficients quadratiques"
)

verifier(
    len(ajustements) == 26,
    "Nombre total de modeles"
)

verifier(
    len(bilan) == 13,
    "Nombre de populations analysees"
)

verifier(
    len(centres) == 20,
    "Nombre de centres quadratiques"
)

verifier(
    len(contrastes) == 27,
    "Nombre de contrastes quadratiques"
)

verifier(
    ajustements["convergence"].all(),
    "Convergence des 26 modeles"
)

for df, colonnes in [
    (
        sensibilite,
        ["scenario", "modele", "variable"]
    ),
    (
        wald,
        ["scenario", "modele", "variable"]
    ),
    (
        sensibilite_quad,
        ["scenario", "modele", "terme"]
    ),
    (
        ajustements,
        ["scenario", "modele", "specification"]
    )
]:

    verifier(
        not df.duplicated(
            subset=colonnes
        ).any(),
        "Unicite des resultats"
    )

verifier(
    (
        bilan["effectif_reference"]
        == bilan["effectif"]
        + bilan["nb_exclus_filtre"]
        + bilan["nb_non_observables"]
    ).all(),
    "Conservation globale des effectifs"
)

verifier(
    (
        bilan["effectif"]
        == bilan["nb_reutilises"]
        + bilan["nb_non_reutilises"]
    ).all(),
    "Conservation des groupes de reutilisation"
)

verifier(
    (
        sensibilite["ic95_inf"]
        <= sensibilite["odds_ratio"]
    ).all()
    and (
        sensibilite["odds_ratio"]
        <= sensibilite["ic95_sup"]
    ).all(),
    "Coherence des IC lineaires"
)

verifier(
    (
        sensibilite_quad["ic95_inf"]
        <= sensibilite_quad["coefficient"]
    ).all()
    and (
        sensibilite_quad["coefficient"]
        <= sensibilite_quad["ic95_sup"]
    ).all(),
    "Coherence des IC quadratiques"
)

verifier(
    (
        contrastes["ic95_inf"]
        <= contrastes["odds_ratio"]
    ).all()
    and (
        contrastes["odds_ratio"]
        <= contrastes["ic95_sup"]
    ).all(),
    "Coherence des IC des contrastes"
)


# ============================================================
# 17. CONCORDANCE DE S0 AVEC L'ETAPE 19
# ============================================================

print(
    "\n=== VALIDATION DU SCENARIO S0 ==="
)

reference_lineaire = lire_csv(
    "regression_logistique.csv"
)

reference_wald = lire_csv(
    "tests_wald_quadratiques.csv"
)

reference_quad = lire_csv(
    "regression_quadratique.csv"
)

correspondance_modeles = {
    "M1": "M1_contenu",
    "M2": "M2_complet"
}

for modele, nom_reference in (
    correspondance_modeles.items()
):

    s0 = sensibilite.loc[
        (
            sensibilite["scenario"]
            == "S0_reference"
        )
        & (
            sensibilite["modele"]
            == modele
        )
    ].set_index("variable")

    ref = reference_lineaire.loc[
        reference_lineaire["modele"]
        == nom_reference
    ].set_index("variable")

    ref = ref.reindex(s0.index)

    verifier(
        np.array_equal(
            s0["effectif"].to_numpy(),
            ref["effectif"].to_numpy()
        ),
        "Concordance des effectifs - " + modele
    )

    verifier(
        np.array_equal(
            s0["nb_proprietaires"].to_numpy(),
            ref["nb_proprietaires"].to_numpy()
        ),
        "Concordance des proprietaires - "
        + modele
    )

    for colonne in [
        "coefficient",
        "erreur_standard_robuste",
        "p_value"
    ]:

        verifier(
            np.allclose(
                s0[colonne],
                ref[colonne],
                rtol=1e-5,
                atol=1e-8
            ),
            "Concordance S0 lineaire - "
            + modele + " - " + colonne
        )

    s0_wald = wald.loc[
        (
            wald["scenario"]
            == "S0_reference"
        )
        & (
            wald["modele"]
            == modele
        )
    ].set_index("variable")

    ref_wald = reference_wald.loc[
        reference_wald["modele"]
        == nom_reference
    ].set_index("variable")

    ref_wald = ref_wald.reindex(
        s0_wald.index
    )

    for colonne in [
        "statistique_wald",
        "p_value",
        "p_value_holm"
    ]:

        verifier(
            np.allclose(
                s0_wald[colonne],
                ref_wald[colonne],
                rtol=1e-5,
                atol=1e-8
            ),
            "Concordance S0 Wald - "
            + modele + " - " + colonne
        )

    s0_quad = sensibilite_quad.loc[
        (
            sensibilite_quad["scenario"]
            == "S0_reference"
        )
        & (
            sensibilite_quad["modele"]
            == modele
        )
    ].set_index("terme")

    ref_quad = reference_quad.loc[
        reference_quad["modele"]
        == nom_reference
    ].set_index("terme")

    ref_quad = ref_quad.reindex(
        s0_quad.index
    )

    for colonne in [
        "coefficient",
        "erreur_standard_robuste",
        "p_value"
    ]:

        verifier(
            np.allclose(
                s0_quad[colonne],
                ref_quad[colonne],
                rtol=1e-5,
                atol=1e-8
            ),
            "Concordance S0 quadratique - "
            + modele + " - " + colonne
        )


# ============================================================
# 18. SYNTHESE DE ROBUSTESSE
# ============================================================

def synthetiser_robustesse(df):

    lignes = []

    for (modele, variable), groupe in df.groupby(
        ["modele", "variable"]
    ):

        nb_scenarios = len(groupe)

        nb_significatifs = int(
            groupe["significatif_holm"].sum()
        )

        lignes.append({
            "modele": modele,
            "variable": variable,
            "nb_scenarios": nb_scenarios,
            "nb_significatifs_holm":
                nb_significatifs,
            "proportion_significative_pct":
                100 * nb_significatifs
                / nb_scenarios,
            "significatif_tous_scenarios":
                nb_significatifs == nb_scenarios
        })

    return pd.DataFrame(lignes)


robustesse_lineaire = (
    synthetiser_robustesse(sensibilite)
)

robustesse_lineaire["specification"] = (
    "lineaire"
)

robustesse_quad = (
    synthetiser_robustesse(wald)
)

robustesse_quad["specification"] = (
    "quadratique"
)

robustesse = pd.concat(
    [
        robustesse_lineaire,
        robustesse_quad
    ],
    ignore_index=True
)

verifier(
    len(robustesse) == 14,
    "Nombre de syntheses de robustesse"
)


# ============================================================
# 19. AFFICHAGE DES RESULTATS
# ============================================================

print("\n=== BILAN DES POPULATIONS ===")

print(
    bilan[[
        "scenario",
        "modele",
        "effectif_reference",
        "nb_exclus_filtre",
        "nb_non_observables",
        "effectif",
        "nb_reutilises",
        "taux_reutilisation_pct",
        "nb_proprietaires"
    ]].round(4).to_string(index=False)
)

print("\n=== RESULTATS LINEAIRES ===")

print(
    sensibilite[[
        "scenario",
        "modele",
        "variable",
        "effectif",
        "odds_ratio",
        "ic95_inf",
        "ic95_sup",
        "p_value_holm",
        "significatif_holm"
    ]].to_string(
        index=False,
        formatters={
            "odds_ratio":
                lambda x: f"{x:.6f}",
            "ic95_inf":
                lambda x: f"{x:.6f}",
            "ic95_sup":
                lambda x: f"{x:.6f}",
            "p_value_holm":
                lambda x: f"{x:.6e}"
        }
    )
)

print(
    "\n=== RESULTATS QUADRATIQUES : WALD ==="
)

print(
    wald[[
        "scenario",
        "modele",
        "variable",
        "statistique_wald",
        "degres_liberte",
        "p_value_holm",
        "significatif_holm"
    ]].to_string(
        index=False,
        formatters={
            "statistique_wald":
                lambda x: f"{x:.6f}",
            "p_value_holm":
                lambda x: f"{x:.6e}"
        }
    )
)

print(
    "\n=== CONTRASTES QUADRATIQUES ==="
)

print(
    contrastes[[
        "scenario",
        "modele",
        "variable",
        "contraste",
        "odds_ratio",
        "ic95_inf",
        "ic95_sup",
        "dans_plage_observee"
    ]].round(6).to_string(index=False)
)

print(
    "\n=== INDICATEURS D'AJUSTEMENT ==="
)

print(
    ajustements[[
        "scenario",
        "modele",
        "specification",
        "effectif",
        "pseudo_r2_mcfadden",
        "AIC",
        "BIC",
        "convergence"
    ]].round(6).to_string(index=False)
)

print(
    "\n=== SYNTHESE DE ROBUSTESSE ==="
)

print(
    robustesse.to_string(
        index=False
    )
)


# ============================================================
# 20. EXPORT DES RESULTATS
# ============================================================

print("\n=== EXPORT DES RESULTATS ===")

fichiers = {
    "analyse_sensibilite.csv":
        sensibilite,

    "sensibilite_coefficients_quadratiques.csv":
        sensibilite_quad,

    "sensibilite_wald_quadratique.csv":
        wald,

    "sensibilite_ajustements.csv":
        ajustements,

    "sensibilite_populations.csv":
        bilan,

    "sensibilite_centres.csv":
        centres,

    "sensibilite_contrastes.csv":
        contrastes,

    "sensibilite_robustesse.csv":
        robustesse
}

for nom, df in fichiers.items():

    exporter(df, nom)

# Suppression des sauvegardes intermediaires
# uniquement apres validation des exports finaux.

for nom in [
    "sensibilite_lineaire_partielle.csv",
    "sensibilite_wald_partielle.csv"
]:

    chemin = RQ2_DIR / nom

    if chemin.exists():

        chemin.unlink()


# ============================================================
# 21. FIN DE L'ANALYSE
# ============================================================

print(
    "\nNombre de scenarios :",
    len(scenarios)
)

print(
    "Nombre de modeles :",
    len(ajustements)
)

print(
    "Nombre de fichiers CSV :",
    len(fichiers)
)

print(
    "Temps total :",
    round(
        (
            time.perf_counter()
            - debut_total
        ) / 60,
        2
    ),
    "minutes"
)

print(
    "\nLes intervalles de confiance "
    "sont individuels."
)

print(
    "Les erreurs standards sont robustes "
    "par proprietaire de reference."
)

print(
    "La correction de Holm est appliquee "
    "par scenario et par modele."
)

print(
    "Les contrastes quadratiques utilisent "
    "les memes valeurs dans tous les scenarios."
)

print(
    "Les caracteristiques du contenu "
    "restent celles du representant initial."
)

print(
    "Les scenarios hors agregateurs "
    "modifient la cible et la population observable."
)

print(
    "Les compositions tronquees peuvent "
    "sous-estimer les fichiers annexes."
)

print(
    "Les modeles quadratiques constituent "
    "une analyse exploratoire."
)

print(
    "Les associations ne constituent pas "
    "des relations causales."
)

print(
    "\nAnalyse de sensibilite RQ2 "
    "sur le dataset complet terminee."
)
