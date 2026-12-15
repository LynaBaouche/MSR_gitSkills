import sys
import sqlite3
import time
import gc

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from scipy.special import expit
from scipy.stats import norm, rankdata, chi2
from statsmodels.stats.multitest import multipletests

sys.path.append(
    str(Path(__file__).resolve().parents[1])
)

from project_config import FULL_CLEAN_DB_PATH, RESULTS_DIR


# ============================================================
# 1. CONFIGURATION
# ============================================================

RQ2_DIR = RESULTS_DIR / "RQ2"
RQ2_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 100000
MAX_ITER = 200
TOLERANCE = 1e-8
ALPHA = 0.05

debut_total = time.perf_counter()

print("=== ANALYSE MULTIVARIEE RQ2 - DATASET COMPLET ===")

db_uri = FULL_CLEAN_DB_PATH.as_uri() + "?mode=ro"

conn = sqlite3.connect(db_uri, uri=True)

conn.execute("PRAGMA cache_size = -32768")
conn.execute("PRAGMA temp_store = FILE")


def verifier(condition, message):

    if not condition:
        raise ValueError(message)

    print(message + " : OK")


def tableau(requete):

    return pd.read_sql_query(requete, conn)


def exporter(df, nom, index=False):

    chemin = RQ2_DIR / nom

    df.to_csv(
        chemin,
        sep=";",
        encoding="utf-8-sig",
        index=index
    )

    verifier(
        chemin.exists() and chemin.stat().st_size > 0,
        "Export " + nom
    )


# ============================================================
# 2. DEFINITION DES POPULATIONS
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

populations = {
    "Contenu": condition_contenu,
    "Composition": condition_composition
}

bilan = {}

bilan_preparation = pd.read_csv(
    RQ2_DIR / "bilan_populations.csv",
    sep=";",
    encoding="utf-8-sig"
)

print("\n=== VERIFICATION DES POPULATIONS ===")

for nom, condition in populations.items():

    resultat = tableau(f"""
        SELECT
            COUNT(*) AS effectif,
            COUNT(DISTINCT file_sha) AS distincts,
            SUM(reutilise = 0) AS non_reutilises,
            SUM(reutilise = 1) AS reutilises,
            SUM(
                CASE
                    WHEN reutilise IS NULL
                    OR reutilise NOT IN (0, 1)
                    THEN 1 ELSE 0
                END
            ) AS cibles_invalides,
            SUM(
                proprietaire_reference IS NULL
            ) AS proprietaires_manquants

        FROM skills

        WHERE {condition}
    """).iloc[0]

    n = int(resultat["effectif"])

    verifier(
        n == resultat["distincts"],
        "Unicite des contenus - " + nom
    )

    verifier(
        resultat["cibles_invalides"] == 0,
        "Validite de la cible - " + nom
    )

    verifier(
        resultat["proprietaires_manquants"] == 0,
        "Absence de proprietaires manquants - " + nom
    )

    verifier(
        resultat["non_reutilises"] > 0
        and resultat["reutilises"] > 0,
        "Presence des deux groupes - " + nom
    )

    bilan[nom] = {
        "effectif": n,
        "non_reutilises": int(
            resultat["non_reutilises"]
        ),
        "reutilises": int(
            resultat["reutilises"]
        )
    }

    nom_reference = (
        "Population contenu"
        if nom == "Contenu"
        else "Population composition"
    )

    reference = bilan_preparation.loc[
        bilan_preparation["population"]
        == nom_reference
    ].iloc[0]

    verifier(
        n == reference["effectif"]
        and resultat["reutilises"]
        == reference["reutilises"]
        and resultat["non_reutilises"]
        == reference["non_reutilises"],
        "Concordance avec preparation.py - " + nom
    )

    print(nom, ":", bilan[nom])


# ============================================================
# 3. VARIABLES EXPLICATIVES ET RESULTATS
# ============================================================

variables_modele_1 = [
    "log_body_chars",
    "frontmatter_valid"
]

variables_modele_2 = [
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

resultats_vif = []
resultats_regression = []
resultats_ajustement = []
resultats_linearite = []

resultats_quadratiques = []
ajustements_quadratiques = []

resultats_wald = []
resultats_centres = []
resultats_covariances = []


# ============================================================
# 4. CHARGEMENT OPTIMISE D'UNE POPULATION
# ============================================================

def charger_population(nom):

    print("\nChargement de la population :", nom)

    condition = populations[nom]

    variables = (
        variables_modele_1
        if nom == "Contenu"
        else variables_modele_2
    )

    colonnes_sql = [
        "body_chars",
        "frontmatter_valid"
    ]

    if nom == "Composition":

        colonnes_sql += [
            "has_scripts",
            "has_references",
            "sibling_count"
        ]

    proprietaires = tableau(f"""
        SELECT DISTINCT proprietaire_reference
        FROM skills
        WHERE {condition}
        ORDER BY proprietaire_reference
    """)

    mapping = {
        proprietaire: indice
        for indice, proprietaire in enumerate(
            proprietaires["proprietaire_reference"]
        )
    }

    nb_proprietaires = len(mapping)

    n = bilan[nom]["effectif"]

    X = np.empty(
        (n, len(variables)),
        dtype=np.float64
    )

    y = np.empty(n, dtype=np.int8)

    groupes = np.empty(n, dtype=np.int32)

    position = 0

    colonnes = ", ".join(
        colonnes_sql
        + ["reutilise", "proprietaire_reference"]
    )

    requete = f"""
        SELECT {colonnes}
        FROM skills
        WHERE {condition}
    """

    for bloc in pd.read_sql_query(
        requete,
        conn,
        chunksize=CHUNK_SIZE
    ):

        fin = position + len(bloc)

        if bloc.isna().any().any():
            raise ValueError(
                "Valeurs manquantes dans la population."
            )

        if not bloc["reutilise"].isin([0, 1]).all():
            raise ValueError("Cible invalide.")

        for j, variable in enumerate(variables):

            if variable == "log_body_chars":

                valeurs = bloc[
                    "body_chars"
                ].to_numpy(dtype=np.float64)

                if np.any(valeurs < 0):
                    raise ValueError("Taille negative.")

                X[position:fin, j] = np.log1p(
                    valeurs
                )

            elif variable == "log_sibling_count":

                valeurs = bloc[
                    "sibling_count"
                ].to_numpy(dtype=np.float64)

                if np.any(valeurs < 0):
                    raise ValueError(
                        "Nombre de fichiers negatif."
                    )

                X[position:fin, j] = np.log1p(
                    valeurs
                )

            else:

                if not bloc[variable].isin([0, 1]).all():
                    raise ValueError(
                        "Variable binaire invalide."
                    )

                X[position:fin, j] = bloc[
                    variable
                ].to_numpy(dtype=np.float64)

        y[position:fin] = bloc[
            "reutilise"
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
        int(y.sum()) == bilan[nom]["reutilises"],
        "Conservation des contenus reutilises"
    )

    verifier(
        np.unique(groupes).size == nb_proprietaires,
        "Conservation des proprietaires"
    )

    verifier(
        np.isfinite(X).all(),
        "Validite des variables explicatives"
    )

    print("Dimensions de X :", X.shape)

    print(
        "Memoire de X, y et groupes :",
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

    return X, y, groupes, variables


# ============================================================
# 5. CORRELATION DE SPEARMAN
# ============================================================

def calculer_spearman(X, variables):

    print("\n=== CORRELATION DE SPEARMAN ===")

    rangs = np.empty_like(X)

    for j, variable in enumerate(variables):

        print("Calcul des rangs :", variable)

        rangs[:, j] = rankdata(
            X[:, j],
            method="average"
        )

    matrice = np.corrcoef(
        rangs,
        rowvar=False
    )

    correlation = pd.DataFrame(
        matrice,
        index=variables,
        columns=variables
    )

    verifier(
        np.isfinite(matrice).all(),
        "Validite de la matrice de correlation"
    )

    verifier(
        np.allclose(matrice, matrice.T),
        "Symetrie de la matrice"
    )

    verifier(
        np.allclose(np.diag(matrice), 1),
        "Validite de la diagonale"
    )

    print(correlation.round(4).to_string())

    exporter(
        correlation,
        "correlation_spearman.csv",
        index=True
    )

    del rangs

    gc.collect()


# ============================================================
# 6. DIAGNOSTIC VIF
# ============================================================

def calculer_vif(X, variables, nom):

    print("\n=== VIF :", nom, "===")

    correlation = np.corrcoef(
        X,
        rowvar=False
    )

    verifier(
        np.isfinite(correlation).all(),
        "Validite de la correlation de Pearson"
    )

    verifier(
        np.linalg.matrix_rank(correlation)
        == len(variables),
        "Absence de colinearite parfaite"
    )

    vif = np.diag(
        np.linalg.inv(correlation)
    )

    verifier(
        np.all(vif >= 1 - 1e-8),
        "Validite des VIF"
    )

    for variable, valeur in zip(variables, vif):

        resultats_vif.append({
            "modele": nom,
            "variable": variable,
            "VIF": float(valeur)
        })

        print(
            variable,
            ":",
            round(float(valeur), 4)
        )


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

    # Constante
    Z[:, 0] = 1.0

    # Variables explicatives centrees ou non
    Z[:, 1:1 + p] = valeurs - centres

    # Termes quadratiques
    for j, indice in enumerate(
        indices_quadratiques
    ):

        Z[:, 1 + p + j] = (
            Z[:, 1 + indice] ** 2
        )

    return Z


# ============================================================
# 8. REGRESSION LOGISTIQUE PAR BLOCS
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

    nb_proprietaires = int(groupes.max()) + 1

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
        n > k and nb_proprietaires > 1,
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

        log_likelihood = 0.0

        gradient = np.zeros(k)

        information = np.zeros((k, k))

        for debut in range(0, n, CHUNK_SIZE):

            fin = min(debut + CHUNK_SIZE, n)

            Z = construire_bloc(
                X,
                debut,
                fin,
                centres,
                indices_quadratiques
            )

            y_bloc = y[debut:fin]

            eta = Z @ beta

            log_likelihood += np.sum(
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
                    Z.T @ (Z * poids[:, None])
                )

        return (
            log_likelihood,
            gradient,
            information
        )

    convergence = False

    # Newton-Raphson avec reduction du pas

    for iteration in range(1, MAX_ITER + 1):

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
                "Impossible d'ameliorer "
                "la log-vraisemblance."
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

    for debut in range(0, n, CHUNK_SIZE):

        fin = min(debut + CHUNK_SIZE, n)

        Z = construire_bloc(
            X,
            debut,
            fin,
            centres,
            indices_quadratiques
        )

        probabilites = expit(Z @ beta)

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
        and np.all(np.diag(covariance) > 0),
        "Validite de la covariance robuste"
    )

    erreurs = np.sqrt(
        np.diag(covariance)
    )

    statistiques_z = beta / erreurs

    p_values = 2 * norm.sf(
        np.abs(statistiques_z)
    )

    quantile_normal = norm.ppf(
        1 - ALPHA / 2
    )

    ic_inf = beta - quantile_normal * erreurs

    ic_sup = beta + quantile_normal * erreurs

    # ========================================================
    # 8.2. INDICATEURS D'AJUSTEMENT
    # ========================================================

    nb_reutilises = int(y.sum())

    ll_null = (
        nb_reutilises * np.log(taux)
        + (n - nb_reutilises)
        * np.log1p(-taux)
    )

    pseudo_r2 = 1 - ll / ll_null

    aic = 2 * k - 2 * ll

    bic = np.log(n) * k - 2 * ll

    verifier(
        np.isfinite(beta).all()
        and np.isfinite(erreurs).all()
        and np.all(
            (p_values >= 0)
            & (p_values <= 1)
        ),
        "Validite des resultats statistiques"
    )

    return {
        "noms": noms,
        "centres": centres.copy(),
        "beta": beta,
        "erreurs": erreurs,
        "covariance": covariance,
        "p_values": p_values,
        "ic_inf": ic_inf,
        "ic_sup": ic_sup,
        "effectif": n,
        "nb_proprietaires": nb_proprietaires,
        "log_likelihood": ll,
        "log_likelihood_null": ll_null,
        "pseudo_r2_mcfadden": pseudo_r2,
        "AIC": aic,
        "BIC": bic,
        "convergence": convergence
    }


# ============================================================
# 9. VALIDATION CONTRE STATSMODELS
# ============================================================

print("\n=== VALIDATION NUMERIQUE ===")

rng = np.random.default_rng(42)

n_test = 2000

X_test = rng.normal(
    size=(n_test, 2)
)

groupes_test = np.repeat(
    np.arange(200),
    10
)

effets_groupes = rng.normal(
    0,
    0.4,
    size=200
)

eta_test = (
    -1
    + 0.5 * X_test[:, 0]
    - 0.3 * X_test[:, 1]
    + effets_groupes[groupes_test]
)

y_test = rng.binomial(
    1,
    expit(eta_test)
).astype(np.int8)

reference = sm.Logit(
    y_test,
    sm.add_constant(X_test)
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
    ["x1", "x2"],
    verbose=False
)

verifier(
    np.allclose(
        optimise["beta"],
        reference.params,
        rtol=1e-6,
        atol=1e-8
    ),
    "Concordance des coefficients avec Statsmodels"
)

verifier(
    np.allclose(
        optimise["covariance"],
        reference.cov_params(),
        rtol=1e-6,
        atol=1e-8
    ),
    "Concordance de la covariance robuste"
)

verifier(
    np.allclose(
        optimise["erreurs"],
        reference.bse,
        rtol=1e-6,
        atol=1e-8
    ),
    "Concordance des erreurs standards"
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

verifier(
    np.isclose(
        optimise["pseudo_r2_mcfadden"],
        reference.prsquared
    )
    and np.isclose(
        optimise["AIC"],
        reference.aic
    )
    and np.isclose(
        optimise["BIC"],
        reference.bic
    ),
    "Concordance des indicateurs d'ajustement"
)


# ============================================================
# 9.1. TEST DE WALD CONJOINT ROBUSTE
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

    ddl = len(indices)

    verifier(
        np.isfinite(covariance).all(),
        "Validite de la covariance du test de Wald"
    )

    verifier(
        np.all(np.linalg.eigvalsh(covariance) > 0),
        "Covariance de Wald definie positive"
    )

    statistique = float(
        beta.T @ np.linalg.solve(
            covariance,
            beta
        )
    )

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
# 9.2. VALIDATION DU TEST DE WALD CONTRE STATSMODELS
# ============================================================

stat_wald, ddl_wald, p_wald = test_wald_conjoint(
    optimise,
    ["x1", "x2"]
)

R = np.array([
    [0, 1, 0],
    [0, 0, 1]
])

wald_reference = reference.wald_test(
    R,
    use_f=False,
    scalar=True
)

verifier(
    np.isclose(
        stat_wald,
        float(wald_reference.statistic),
        rtol=1e-6,
        atol=1e-8
    ),
    "Concordance de Wald avec Statsmodels"
)

verifier(
    np.isclose(
        p_wald,
        float(wald_reference.pvalue),
        rtol=1e-6,
        atol=1e-12
    ),
    "Concordance de la p-value de Wald"
)

verifier(
    ddl_wald == 2,
    "Validite des degres de liberte de Wald"
)

del X_test, y_test, groupes_test
del reference, optimise, wald_reference

gc.collect()


# ============================================================
# 10. EXECUTION D'UN MODELE
# ============================================================

def executer_modele(
    nom,
    X,
    y,
    groupes,
    variables
):

    print("\n=== MODELE :", nom, "===")

    debut = time.perf_counter()

    calculer_vif(
        X,
        variables,
        nom
    )

    resultat = ajuster_logit(
        X,
        y,
        groupes,
        variables
    )

    # ========================================================
    # 10.1. RESULTATS DU MODELE INITIAL
    # ========================================================

    for j, variable in enumerate(
        resultat["noms"]
    ):

        if variable == "const":
            continue

        resultats_regression.append({
            "modele": nom,
            "variable": variable,
            "effectif": resultat["effectif"],
            "nb_proprietaires":
                resultat["nb_proprietaires"],
            "coefficient": resultat["beta"][j],
            "erreur_standard_robuste":
                resultat["erreurs"][j],
            "odds_ratio_ajuste":
                np.exp(resultat["beta"][j]),
            "ic95_inf":
                np.exp(resultat["ic_inf"][j]),
            "ic95_sup":
                np.exp(resultat["ic_sup"][j]),
            "p_value":
                resultat["p_values"][j]
        })

    resultats_ajustement.append({
        "modele": nom,
        "effectif": resultat["effectif"],
        "log_likelihood":
            resultat["log_likelihood"],
        "log_likelihood_null":
            resultat["log_likelihood_null"],
        "pseudo_r2_mcfadden":
            resultat["pseudo_r2_mcfadden"],
        "AIC": resultat["AIC"],
        "BIC": resultat["BIC"],
        "convergence": resultat["convergence"]
    })

    print("\n=== ODDS RATIOS AJUSTES ===")

    print(
        pd.DataFrame(resultats_regression)
        .query("modele == @nom")
        .round(6)
        .to_string(index=False)
    )

    # ========================================================
    # 10.2. ESTIMATION DU MODELE QUADRATIQUE
    # ========================================================

    print("\n=== DIAGNOSTIC DE LINEARITE ===")

    resultat_quad = ajuster_logit(
        X,
        y,
        groupes,
        variables,
        quadratique=True
    )

    verifier(
        resultat_quad["effectif"]
        == resultat["effectif"],
        "Conservation de la population quadratique"
    )

    verifier(
        resultat_quad["log_likelihood"]
        >= resultat["log_likelihood"] - 1e-6,
        "Coherence des modeles lineaire et quadratique"
    )

    # ========================================================
    # 10.3. COEFFICIENTS QUADRATIQUES
    # ========================================================

    for j, terme in enumerate(
        resultat_quad["noms"]
    ):

        resultats_quadratiques.append({
            "modele": nom,
            "terme": terme,
            "effectif": resultat_quad["effectif"],
            "coefficient":
                resultat_quad["beta"][j],
            "erreur_standard_robuste":
                resultat_quad["erreurs"][j],
            "ic95_inf":
                resultat_quad["ic_inf"][j],
            "ic95_sup":
                resultat_quad["ic_sup"][j],
            "p_value":
                resultat_quad["p_values"][j]
        })

    # ========================================================
    # 10.4. AJUSTEMENT DES MODELES QUADRATIQUES
    # ========================================================

    ajustements_quadratiques.append({
        "modele": nom,
        "effectif": resultat_quad["effectif"],
        "log_likelihood":
            resultat_quad["log_likelihood"],
        "pseudo_r2_mcfadden":
            resultat_quad["pseudo_r2_mcfadden"],
        "AIC": resultat_quad["AIC"],
        "BIC": resultat_quad["BIC"],
        "convergence":
            resultat_quad["convergence"]
    })

    # ========================================================
    # 10.5. DIAGNOSTIC DE LINEARITE
    # ========================================================

    for j, terme in enumerate(
        resultat_quad["noms"]
    ):

        if not terme.endswith("_carre"):
            continue

        resultats_linearite.append({
            "modele": nom,
            "terme_quadratique": terme,
            "coefficient":
                resultat_quad["beta"][j],
            "p_value":
                resultat_quad["p_values"][j],
            "non_linearite_detectee":
                resultat_quad["p_values"][j] < ALPHA
        })

        print(
            terme,
            "- p-value :",
            resultat_quad["p_values"][j]
        )

    # ========================================================
    # 10.6. TESTS DE WALD ROBUSTES
    # ========================================================

    print("\n=== TESTS DE WALD ROBUSTES ===")

    for variable in variables:

        if variable in variables_quantitatives:

            termes = [
                variable,
                variable + "_carre"
            ]

        else:

            termes = [variable]

        statistique, ddl, p_value = (
            test_wald_conjoint(
                resultat_quad,
                termes
            )
        )

        resultats_wald.append({
            "modele": nom,
            "variable": variable,
            "effectif": resultat_quad["effectif"],
            "nb_proprietaires":
                resultat_quad["nb_proprietaires"],
            "termes_testes": " + ".join(termes),
            "statistique_wald": statistique,
            "degres_liberte": ddl,
            "p_value": p_value
        })

        print(
            variable,
            "- Wald :", round(statistique, 6),
            "- ddl :", ddl,
            "- p-value :", f"{p_value:.6e}"
        )

        # Pour une variable binaire, le test de Wald
        # doit correspondre au test z individuel.

        if len(termes) == 1:

            indice = resultat_quad["noms"].index(
                variable
            )

            verifier(
                np.isclose(
                    p_value,
                    resultat_quad["p_values"][indice],
                    rtol=1e-8,
                    atol=1e-12
                ),
                "Concordance Wald et test z"
            )

    # ========================================================
    # 10.7. CONSERVATION DES CENTRES ET DISTRIBUTIONS
    # ========================================================

    for j, variable in enumerate(variables):

        if variable in variables_quantitatives:

            valeurs = X[:, j]

            quantiles = np.quantile(
                valeurs,
                [0.01, 0.25, 0.50, 0.75, 0.99]
            )

            resultats_centres.append({
                "modele": nom,
                "variable": variable,
                "centre":
                    resultat_quad["centres"][j],
                "minimum": float(valeurs.min()),
                "maximum": float(valeurs.max()),
                "P1": float(quantiles[0]),
                "Q1": float(quantiles[1]),
                "mediane": float(quantiles[2]),
                "Q3": float(quantiles[3]),
                "P99": float(quantiles[4])
            })

    # ========================================================
    # 10.8. CONSERVATION DE LA COVARIANCE ROBUSTE
    # ========================================================

    for i, terme_i in enumerate(
        resultat_quad["noms"]
    ):

        for j, terme_j in enumerate(
            resultat_quad["noms"]
        ):

            resultats_covariances.append({
                "modele": nom,
                "terme_ligne": terme_i,
                "terme_colonne": terme_j,
                "covariance":
                    resultat_quad["covariance"][i, j]
            })

    print(
        "Temps du modele et diagnostics :",
        round(
            (time.perf_counter() - debut) / 60,
            2
        ),
        "minutes"
    )

    del resultat, resultat_quad

    gc.collect()


# ============================================================
# 11. MODELE M1 : POPULATION CONTENU
# ============================================================

X, y, groupes, variables = charger_population(
    "Contenu"
)

executer_modele(
    "M1_contenu",
    X,
    y,
    groupes,
    variables_modele_1
)

del X, y, groupes, variables

gc.collect()


# ============================================================
# 12. MODELES SUR LA COMPOSITION COMPLETE
# ============================================================

X, y, groupes, variables = charger_population(
    "Composition"
)

calculer_spearman(
    X,
    variables_modele_2
)

# M1 restreint : memes variables que M1,
# mais sur la population composition complete.

executer_modele(
    "M1_composition_complete",
    X[:, :2],
    y,
    groupes,
    variables_modele_1
)

# M2 : cinq variables explicatives

executer_modele(
    "M2_complet",
    X,
    y,
    groupes,
    variables_modele_2
)

del X, y, groupes, variables

gc.collect()

conn.close()


# ============================================================
# 13. SYNTHESE DES RESULTATS INITIAUX
# ============================================================

diagnostic_vif = pd.DataFrame(
    resultats_vif
)

regression_logistique = pd.DataFrame(
    resultats_regression
)

ajustement_modeles = pd.DataFrame(
    resultats_ajustement
)

diagnostic_linearite = pd.DataFrame(
    resultats_linearite
)

print("\n=== SYNTHESE DES VIF ===")

print(
    diagnostic_vif.round(4)
    .to_string(index=False)
)

print("\n=== SYNTHESE DES ODDS RATIOS AJUSTES ===")

print(
    regression_logistique.to_string(
        index=False,
        formatters={
            "coefficient":
                lambda x: f"{x:.6f}",
            "erreur_standard_robuste":
                lambda x: f"{x:.6f}",
            "odds_ratio_ajuste":
                lambda x: f"{x:.6f}",
            "ic95_inf":
                lambda x: f"{x:.6f}",
            "ic95_sup":
                lambda x: f"{x:.6f}",
            "p_value":
                lambda x: f"{x:.6e}"
        }
    )
)

print("\n=== INDICATEURS D'AJUSTEMENT ===")

print(
    ajustement_modeles.round(6)
    .to_string(index=False)
)

print("\n=== DIAGNOSTIC DE LINEARITE ===")

print(
    diagnostic_linearite.to_string(
        index=False
    )
)


# ============================================================
# 14. CORRECTION DE HOLM DU MODELE M2 INITIAL
# ============================================================

print("\n=== CORRECTION DE HOLM : M2 ===")

resultats_m2 = regression_logistique.loc[
    regression_logistique["modele"]
    == "M2_complet"
].copy()

rejets, p_corrigees, _, _ = multipletests(
    resultats_m2["p_value"],
    alpha=ALPHA,
    method="holm"
)

resultats_m2["p_value_holm"] = p_corrigees

resultats_m2["significatif_holm"] = rejets

print(
    resultats_m2[[
        "variable",
        "odds_ratio_ajuste",
        "p_value",
        "p_value_holm",
        "significatif_holm"
    ]].to_string(index=False)
)


# ============================================================
# 15. CONTROLES DES MODELES INITIAUX
# ============================================================

print("\n=== CONTROLES FINAUX ===")

verifier(
    len(diagnostic_vif) == 9,
    "Nombre de VIF"
)

verifier(
    len(regression_logistique) == 9,
    "Nombre de coefficients"
)

verifier(
    len(ajustement_modeles) == 3,
    "Nombre de modeles"
)

verifier(
    len(diagnostic_linearite) == 4,
    "Nombre de diagnostics de linearite"
)

verifier(
    len(resultats_m2) == 5,
    "Nombre de tests corriges par Holm"
)

verifier(
    ajustement_modeles["convergence"].all(),
    "Convergence des trois modeles"
)

verifier(
    (
        regression_logistique["ic95_inf"]
        <= regression_logistique[
            "odds_ratio_ajuste"
        ]
    ).all()
    and (
        regression_logistique["odds_ratio_ajuste"]
        <= regression_logistique["ic95_sup"]
    ).all(),
    "Coherence des intervalles de confiance"
)

verifier(
    (
        resultats_m2["p_value_holm"]
        >= resultats_m2["p_value"] - 1e-15
    ).all(),
    "Coherence de la correction de Holm"
)

m1_restreint = ajustement_modeles.loc[
    ajustement_modeles["modele"]
    == "M1_composition_complete"
].iloc[0]

m2 = ajustement_modeles.loc[
    ajustement_modeles["modele"]
    == "M2_complet"
].iloc[0]

verifier(
    m1_restreint["effectif"] == m2["effectif"],
    "Comparabilite des populations M1 restreint et M2"
)

verifier(
    m2["log_likelihood"]
    >= m1_restreint["log_likelihood"] - 1e-6,
    "Coherence des modeles emboites"
)


# ============================================================
# 16. SYNTHESE DES MODELES QUADRATIQUES
# ============================================================

print("\n=== MODELES QUADRATIQUES ===")

df_quadratiques = pd.DataFrame(
    resultats_quadratiques
)

df_ajustements_quad = pd.DataFrame(
    ajustements_quadratiques
)

print("\n=== COEFFICIENTS DES MODELES QUADRATIQUES ===")

print(
    df_quadratiques.to_string(
        index=False,
        formatters={
            "coefficient":
                lambda x: f"{x:.6f}",
            "erreur_standard_robuste":
                lambda x: f"{x:.6f}",
            "ic95_inf":
                lambda x: f"{x:.6f}",
            "ic95_sup":
                lambda x: f"{x:.6f}",
            "p_value":
                lambda x: f"{x:.6e}"
        }
    )
)

print("\n=== AJUSTEMENT DES MODELES QUADRATIQUES ===")

print(
    df_ajustements_quad.round(6)
    .to_string(index=False)
)

verifier(
    len(df_quadratiques) == 16,
    "Nombre de coefficients quadratiques"
)

verifier(
    len(df_ajustements_quad) == 3,
    "Nombre de modeles quadratiques"
)

verifier(
    df_ajustements_quad["convergence"].all(),
    "Convergence des modeles quadratiques"
)

verifier(
    not df_quadratiques.duplicated(
        subset=["modele", "terme"]
    ).any(),
    "Unicite des coefficients quadratiques"
)

verifier(
    (
        df_quadratiques["ic95_inf"]
        <= df_quadratiques["coefficient"]
    ).all()
    and (
        df_quadratiques["coefficient"]
        <= df_quadratiques["ic95_sup"]
    ).all(),
    "Coherence des IC quadratiques"
)


# ============================================================
# 17. TESTS DE WALD ET CORRECTION DE HOLM
# ============================================================

print("\n=== SYNTHESE DES TESTS DE WALD ===")

df_wald = pd.DataFrame(
    resultats_wald
)

verifier(
    len(df_wald) == 9,
    "Nombre total de tests de Wald"
)

verifier(
    not df_wald.duplicated(
        subset=["modele", "variable"]
    ).any(),
    "Unicite des tests de Wald"
)

verifier(
    df_wald["p_value"].between(0, 1).all(),
    "Validite des p-values de Wald"
)

df_wald["p_value_holm"] = np.nan

df_wald["significatif_holm"] = False

# Correction separee pour chaque modele.
# M1 : 2 hypotheses.
# M1 restreint : 2 hypotheses.
# M2 : 5 hypotheses.

for nom in df_wald["modele"].unique():

    masque = df_wald["modele"] == nom

    rejets, p_corrigees, _, _ = multipletests(
        df_wald.loc[masque, "p_value"],
        alpha=ALPHA,
        method="holm"
    )

    df_wald.loc[
        masque,
        "p_value_holm"
    ] = p_corrigees

    df_wald.loc[
        masque,
        "significatif_holm"
    ] = rejets

verifier(
    df_wald["p_value_holm"].notna().all(),
    "Correction de Holm complete"
)

verifier(
    (
        df_wald["p_value_holm"]
        >= df_wald["p_value"] - 1e-15
    ).all(),
    "Coherence de la correction de Holm"
)

verifier(
    (
        df_wald["significatif_holm"]
        == (df_wald["p_value_holm"] <= ALPHA)
    ).all(),
    "Coherence des decisions statistiques"
)

print(
    df_wald.to_string(
        index=False,
        formatters={
            "statistique_wald":
                lambda x: f"{x:.6f}",
            "p_value":
                lambda x: f"{x:.6e}",
            "p_value_holm":
                lambda x: f"{x:.6e}"
        }
    )
)


# ============================================================
# 17.1. RESULTATS DU MODELE M2 QUADRATIQUE
# ============================================================

wald_m2 = df_wald.loc[
    df_wald["modele"] == "M2_complet"
].copy()

verifier(
    len(wald_m2) == 5,
    "Nombre de caracteristiques testees dans M2"
)

verifier(
    wald_m2["degres_liberte"].sum() == 7,
    "Nombre total de coefficients testes dans M2"
)

verifier(
    set(wald_m2["variable"])
    == set(variables_modele_2),
    "Conservation des cinq caracteristiques RQ2"
)

print("\n=== M2 QUADRATIQUE : WALD ET HOLM ===")

print(
    wald_m2[[
        "variable",
        "statistique_wald",
        "degres_liberte",
        "p_value",
        "p_value_holm",
        "significatif_holm"
    ]].to_string(
        index=False,
        formatters={
            "statistique_wald":
                lambda x: f"{x:.6f}",
            "p_value":
                lambda x: f"{x:.6e}",
            "p_value_holm":
                lambda x: f"{x:.6e}"
        }
    )
)


# ============================================================
# 18. PREPARATION DES DONNEES POUR LES COURBES
# ============================================================

df_centres = pd.DataFrame(
    resultats_centres
)

df_covariances = pd.DataFrame(
    resultats_covariances
)

verifier(
    len(df_centres) == 4,
    "Nombre de centres des variables quantitatives"
)

verifier(
    not df_centres.duplicated(
        subset=["modele", "variable"]
    ).any(),
    "Unicite des centres"
)

verifier(
    (
        df_centres["minimum"]
        <= df_centres["centre"]
    ).all()
    and (
        df_centres["centre"]
        <= df_centres["maximum"]
    ).all(),
    "Validite des centres"
)

colonnes_quantiles = [
    "minimum",
    "P1",
    "Q1",
    "mediane",
    "Q3",
    "P99",
    "maximum"
]

verifier(
    np.all(
        np.diff(
            df_centres[
                colonnes_quantiles
            ].to_numpy(),
            axis=1
        ) >= -1e-12
    ),
    "Coherence des quantiles"
)

# M1 : 4 x 4 = 16
# M1 restreint : 4 x 4 = 16
# M2 : 8 x 8 = 64
# Total : 96 valeurs

verifier(
    len(df_covariances) == 96,
    "Nombre de valeurs des matrices de covariance"
)

verifier(
    not df_covariances.duplicated(
        subset=[
            "modele",
            "terme_ligne",
            "terme_colonne"
        ]
    ).any(),
    "Unicite des valeurs de covariance"
)

print("\n=== CENTRES ET DISTRIBUTIONS ===")

print(
    df_centres.round(6)
    .to_string(index=False)
)


# ============================================================
# 18.1. VALIDATION DES MATRICES DE COVARIANCE
# ============================================================

for nom in df_covariances["modele"].unique():

    coefficients = df_quadratiques.loc[
        df_quadratiques["modele"] == nom
    ].copy()

    ordre_termes = coefficients[
        "terme"
    ].tolist()

    matrice = df_covariances.loc[
        df_covariances["modele"] == nom
    ].pivot(
        index="terme_ligne",
        columns="terme_colonne",
        values="covariance"
    )

    # Meme ordre pour les lignes, les colonnes
    # et les coefficients du modele.

    matrice = matrice.reindex(
        index=ordre_termes,
        columns=ordre_termes
    )

    valeurs = matrice.to_numpy()

    verifier(
        np.isfinite(valeurs).all(),
        "Validite de la covariance - " + nom
    )

    verifier(
        np.allclose(
            valeurs,
            valeurs.T
        ),
        "Symetrie de la covariance - " + nom
    )

    verifier(
        np.all(np.diag(valeurs) > 0),
        "Positivite des variances - " + nom
    )

    erreurs = coefficients[
        "erreur_standard_robuste"
    ].to_numpy()

    verifier(
        np.allclose(
            np.sqrt(np.diag(valeurs)),
            erreurs,
            rtol=1e-8,
            atol=1e-12
        ),
        "Concordance covariance et erreurs standards - "
        + nom
    )


# ============================================================
# 19. EXPORT DE TOUS LES RESULTATS
# ============================================================

print("\n=== EXPORT DES RESULTATS ===")

# Modeles initiaux

exporter(
    diagnostic_vif,
    "diagnostic_vif.csv"
)

exporter(
    regression_logistique,
    "regression_logistique.csv"
)

exporter(
    ajustement_modeles,
    "ajustement_modeles.csv"
)

exporter(
    resultats_m2,
    "regression_m2_holm.csv"
)

exporter(
    diagnostic_linearite,
    "diagnostic_linearite.csv"
)

# Modeles quadratiques

exporter(
    df_quadratiques,
    "regression_quadratique.csv"
)

exporter(
    df_ajustements_quad,
    "ajustement_quadratique.csv"
)

# Tests de Wald et correction de Holm

exporter(
    df_wald,
    "tests_wald_quadratiques.csv"
)

exporter(
    wald_m2,
    "regression_m2_quadratique_holm.csv"
)

# Donnees necessaires aux futures visualisations

exporter(
    df_centres,
    "centres_modeles_quadratiques.csv"
)

exporter(
    df_covariances,
    "covariances_modeles_quadratiques.csv"
)


# ============================================================
# 20. VERIFICATION DES FICHIERS PRODUITS
# ============================================================

fichiers_attendus = [
    "correlation_spearman.csv",
    "diagnostic_vif.csv",
    "regression_logistique.csv",
    "ajustement_modeles.csv",
    "regression_m2_holm.csv",
    "diagnostic_linearite.csv",
    "regression_quadratique.csv",
    "ajustement_quadratique.csv",
    "tests_wald_quadratiques.csv",
    "regression_m2_quadratique_holm.csv",
    "centres_modeles_quadratiques.csv",
    "covariances_modeles_quadratiques.csv"
]

print("\n=== VERIFICATION DES FICHIERS PRODUITS ===")

for fichier in fichiers_attendus:

    chemin = RQ2_DIR / fichier

    verifier(
        chemin.exists()
        and chemin.stat().st_size > 0,
        fichier
    )

print(
    "Nombre de fichiers attendus :",
    len(fichiers_attendus)
)


# ============================================================
# 21. FIN DE L'ANALYSE
# ============================================================

print(
    "\nTemps total :",
    round(
        (time.perf_counter() - debut_total) / 60,
        2
    ),
    "minutes"
)

print(
    "\nLes intervalles de confiance sont individuels."
)

print(
    "Les erreurs standards sont robustes "
    "par proprietaire de reference."
)

print(
    "Les p-values du modele M2 initial "
    "sont corrigees par Holm."
)

print(
    "Les tests de Wald des modeles quadratiques "
    "sont corriges par Holm separement "
    "pour chaque modele."
)

print(
    "Les variables quantitatives des modeles "
    "quadratiques sont testees conjointement "
    "avec leurs termes au carre."
)

print(
    "Les modeles quadratiques constituent "
    "une analyse complementaire exploratoire."
)

print(
    "Les associations observees "
    "ne constituent pas des relations causales."
)

print(
    "\nAnalyse multivariee RQ2 "
    "sur le dataset complet terminee."
)