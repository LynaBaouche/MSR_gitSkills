# MSR 2027 Mining Challenge — Étude empirique de la réutilisation des skills sur GitHub (GitSkills)

Projet réalisé dans le cadre du cours **Recherche et Développement** (Master 2 MIAGE — Université Paris Nanterre, Prof. Adel Noureddine), s'inscrivant dans le **MSR 2027 Mining Challenge** sur le dataset **GitSkills**.

---

## 1. Questions de recherche (RQs) & Répartition

Notre étude analyse les mécanismes de duplication, de diffusion et d'adoption des fichiers `SKILL.md` (instructions pour agents IA) au sein des dépôts GitHub :

* **RQ1 — Sensibilité de la mesure et rôle des agrégateurs *(Membre 1)*** :
  > *Dans quelle mesure les différentes définitions de la réutilisation et la présence de dépôts agrégateurs influencent-elles l'estimation de la réutilisation des skills sur GitHub ?*
* **RQ2 — Facteurs intrinsèques de réutilisation *(Membre 2)*** :
  > *Quelles caractéristiques du contenu (taille, validité des métadonnées) et de la composition (scripts, références, fichiers annexes) des skills pour agents IA sont associées à leur réutilisation entre au moins deux propriétaires GitHub distincts ?*
* **RQ3 — Facteurs contextuels et popularité *(Membre 3)*** :
  > *Dans quelle mesure la licence et la popularité du dépôt de référence sont-elles associées à la réutilisation des skills, après contrôle de l'ancienneté du dépôt et prise en compte des agrégateurs ?*

---

## 2. Architecture du dépôt

```text
MSR_gitSkills/
├── data/
│   ├── agent_skills_sample.db   # Échantillon officiel
│   └── cleaned_skills.db        # Base commune préparée
├── scripts/
│   ├── project_config.py        # Configuration des chemins
│   ├── exploration.py           # Exploration des données
│   ├── qualite_donnees.py       # Audit de la qualité
│   ├── analyse_agregateurs.py   # Analyse des seuils de concentration
│   ├── preparation_donnees.py   # Préparation commune
│   ├── RQ1/                    # Analyse de la RQ1
│   ├── RQ2/                    # Analyse de la RQ2
│   ├── RQ3/                    # Analyse de la RQ3
│   └── resultats/
│       ├── bilan_preparation.csv
│       ├── RQ1/
│       ├── RQ2/
│       └── RQ3/
├── figures/
├── IEEE/
├── .gitignore
└── README.md
```
## 3. Données utilisées

L'étude repose sur l'échantillon officiel GitSkills du MSR 2027 Mining Challenge.

**Source :** [GitSkills Sample](https://github.com/giuseppedestefanis/gitskills-sample)

| Indicateur | Effectif |
|---|---:|
| Occurrences de fichiers SKILL.md | 29 786 |
| Contenus distincts | 13 000 |
| Dépôts GitHub | 11 841 |
| Propriétaires distincts | 10 786 |

La base source est conservée en lecture seule. Les transformations sont réalisées dans une base SQLite distincte, `cleaned_skills.db`.

---

## 4. Définition opérationnelle de la réutilisation

L'unité d'analyse principale des RQ2 et RQ3 est le contenu distinct d'un fichier `SKILL.md`, identifié par son empreinte `file_sha`.

Un contenu est considéré comme **réutilisé** lorsqu'il est présent dans des dépôts appartenant à au moins deux propriétaires GitHub distincts.

Cette définition mesure une duplication observable entre propriétaires. Elle ne permet pas de démontrer une utilisation effective du skill par un agent IA, ni d'identifier son auteur ou son dépôt d'origine.

La RQ1 étudie la sensibilité des estimations aux différentes définitions de la réutilisation.

---

## 5. Préparation commune des données

### 5.1. Sélection des contenus

- Conservation d'une occurrence représentative par contenu distinct pour les analyses au niveau du contenu.
- Conservation de toutes les occurrences pour mesurer la diffusion entre dépôts et propriétaires.
- Inclusion des contenus vérifiés (`content_sha_ok = 1`) et réparés (`content_sha_ok = 2`).
- Vérification de l'unicité des identifiants et de l'intégrité référentielle.

Les **13 000 contenus distincts** et les **29 786 occurrences** ont été conservés, dont 151 contenus réparés.

### 5.2. Identification des agrégateurs potentiels

Un dépôt est considéré comme un agrégateur potentiel lorsqu'il contient strictement plus de **100 contenus distincts** dans l'échantillon.

Ce seuil se situe au-delà du 99,9e percentile de la distribution du nombre de contenus distincts par dépôt.

Onze dépôts répondent à ce critère et concentrent 28,46 % des occurrences.

Les seuils alternatifs de 50 et 200 contenus distincts sont utilisés pour les analyses de sensibilité.

Cette classification repose sur le volume observé dans l'échantillon et ne constitue pas une preuve de l'activité réelle d'agrégation du dépôt.

Les agrégateurs potentiels sont conservés dans l'analyse principale. Leur exclusion fait l'objet d'analyses de sensibilité avec recalcul des indicateurs de réutilisation.

Les contenus qui ne sont plus observables après exclusion ne sont pas assimilés à des contenus non réutilisés.

### 5.3. Traitement des données manquantes

Les données manquantes ne font pas l'objet d'une imputation systématique. Les exclusions sont réalisées selon les variables nécessaires à chaque analyse.

**Concernant la composition des skills :**

- 11 235 compositions complètes ;
- 1 755 compositions tronquées ;
- 10 compositions non collectées.

Les analyses principales portant sur la composition utilisent uniquement les compositions complètes.

**Concernant l'ancienneté du dépôt de référence :**

- 5 dates de création manquantes ;
- 39 incohérences chronologiques ;
- 44 anciennetés non calculables.

Les anciennetés non calculables sont conservées comme valeurs manquantes.

**Concernant les forks :**

Aucun fork n'a été identifié dans l'échantillon, mais 37 dépôts présentent un statut de fork inconnu. Ces dépôts sont conservés dans l'analyse principale et leur exclusion est étudiée séparément.

### 5.4. Base commune

La base `cleaned_skills.db` contient trois tables :

| Table | Unité d'observation | Lignes |
|---|---|---:|
| `repositories` | Dépôt GitHub | 11 841 |
| `occurrences` | Occurrence d'un fichier SKILL.md | 29 786 |
| `skills` | Contenu distinct | 13 000 |

Les caractéristiques de composition et les métadonnées contextuelles sont associées à l'occurrence représentative. Le dépôt de référence ne doit pas être interprété comme le dépôt d'origine du contenu.

---

## 6. Reproductibilité


### 6.1. Prérequis

- Python 3.13.0
- SQLite (module standard `sqlite3` de Python)

Les dépendances Python nécessaires aux trois questions de recherche
sont centralisées dans le fichier `requirements.txt`.

Depuis la racine du projet, installer les dépendances :

```bash
python -m pip install -r requirements.txt
```


### 6.2. Préparation des données

Télécharger l'échantillon officiel GitSkills, extraire la base `agent_skills_sample.db` et la placer dans le répertoire `data/`.

Depuis la racine du projet, exécuter :

```bash
python scripts/exploration.py
python scripts/qualite_donnees.py
python scripts/analyse_agregateurs.py
python scripts/preparation_donnees.py
```

Le script de préparation génère automatiquement :

- `data/cleaned_skills.db`
- `scripts/resultats/bilan_preparation.csv`

Des contrôles d'unicité, de conservation des effectifs, de cohérence des indicateurs et d'intégrité SQLite sont exécutés avant la validation de la base commune.

Les fichiers de bases de données ne sont pas versionnés sur GitHub.

---

### 6.3. Analyse de la RQ2 : Caractéristiques du contenu et de la composition

L'analyse étudie les associations entre les caractéristiques des skills et leur réutilisation entre au moins deux propriétaires GitHub distincts.

#### Populations d'analyse

Deux populations sont construites à partir de la table `skills` de la base commune `cleaned_skills.db`.

| Population | Effectif | Réutilisés | Non réutilisés |
|---|---:|---:|---:|
| Contenu | 13 000 | 2 391 | 10 609 |
| Composition complète | 11 235 | 2 175 | 9 060 |

Les 1 765 contenus dont la composition est incomplète sont exclus des analyses principales de composition, mais conservés dans les analyses du contenu.

Un diagnostic de sélection compare les populations de composition complète et incomplète.

#### Variables étudiées

| Variable | Description |
|---|---|
| `body_chars` | Taille du contenu en caractères |
| `frontmatter_valid` | Validité du frontmatter YAML |
| `has_scripts` | Présence de scripts |
| `has_references` | Présence de références |
| `sibling_count` | Nombre de fichiers annexes |
| `reutilise` | Présence du contenu chez au moins deux propriétaires distincts |

#### Exécution

Après la préparation commune des données, exécuter depuis la racine du projet :

```bash
python scripts/RQ2/preparation.py
python scripts/RQ2/analyse_descriptive.py
python scripts/RQ2/visualisations.py
python scripts/RQ2/tests_statistiques.py
python scripts/RQ2/analyse_multivariee.py
python scripts/RQ2/analyse_sensibilite.py
```

#### Description des scripts

| Script | Fonction |
|---|---|
| `preparation.py` | Construction des populations d'analyse et diagnostic du biais de sélection |
| `analyse_descriptive.py` | Statistiques descriptives et comparaison des groupes |
| `visualisations.py` | Génération des graphiques |
| `tests_statistiques.py` | Tests bivariés, tailles d'effet, correction de Holm et bootstrap par propriétaire |
| `analyse_multivariee.py` | Régressions logistiques, diagnostic de multicolinéarité et de linéarité du logit |
| `analyse_sensibilite.py` | Évaluation de la robustesse des associations selon différents scénarios |

#### Méthodes statistiques

- Test bilatéral de Mann-Whitney U et delta de Cliff pour les variables quantitatives.
- Test du Khi-deux ou test exact de Fisher selon les effectifs théoriques, avec V de Cramér pour les variables binaires.
- Correction de Holm pour les comparaisons multiples, avec un seuil de significativité de 5 %.
- Bootstrap par propriétaire de référence avec 5 000 réplications et une graine aléatoire fixée à 42.
- Régressions logistiques avec erreurs standards robustes groupées par propriétaire de référence.
- Estimation des odds ratios et de leurs intervalles de confiance individuels à 95 %.
- Diagnostic de multicolinéarité par corrélations de Spearman et VIF.
- Transformation logarithmique des variables quantitatives avec `log1p`.
- Diagnostic de linéarité du logit par introduction de termes quadratiques.

#### Modèles de régression

| Modèle | Variables explicatives | Effectif |
|---|---|---:|
| M1 contenu | Taille du contenu et validité YAML | 13 000 |
| M1 composition complète | Taille du contenu et validité YAML | 11 235 |
| M2 complet | Taille, validité YAML, scripts, références et fichiers annexes | 11 235 |

L'estimation de M1 sur les deux populations permet de distinguer les différences liées à la sélection des observations de celles liées à l'introduction des variables de composition.

#### Analyse de sensibilité

| Scénario | Description |
|---|---|
| S0 | Population de référence |
| S1 | Exclusion des occurrences des agrégateurs potentiels de plus de 100 contenus |
| S2 | Exclusion des occurrences des agrégateurs potentiels de plus de 50 contenus |
| S3 | Exclusion des occurrences des agrégateurs potentiels de plus de 200 contenus |
| S4 | Conservation des occurrences dont le statut de non-fork est connu |
| S5 | Exclusion des contenus réparés |
| S6 | Inclusion des compositions collectées, y compris les compositions tronquées |

Les indicateurs de réutilisation sont recalculés après exclusion des occurrences concernées. Les caractéristiques du contenu et de la composition restent celles de l'occurrence représentative initiale.

Les sept scénarios conduisent à l'estimation de 13 modèles et de 47 coefficients d'intérêt. La correction de Holm est appliquée séparément pour chaque combinaison de scénario et de modèle.

#### Fichiers générés

Les résultats statistiques sont enregistrés dans `scripts/resultats/RQ2/`.

Les principales catégories de résultats sont :

- Bilans des populations et diagnostics de sélection.
- Statistiques descriptives.
- Tests statistiques et tailles d'effet.
- Intervalles de confiance du bootstrap.
- Diagnostics de régression.
- Odds ratios ajustés.
- Résultats des analyses de sensibilité.

Les graphiques sont enregistrés dans `figures/RQ2/`, aux formats PNG et PDF.

Les fichiers intermédiaires `population_contenu.csv` et `population_composition.csv` sont générés localement et ne sont pas versionnés.

#### Précautions d'interprétation

Les analyses sont exploratoires et portent sur des associations statistiques, sans établir de causalité.

La réutilisation correspond à une duplication observable du contenu entre propriétaires distincts, et non à une utilisation effective du skill.

Les caractéristiques de composition décrivent uniquement l'occurrence représentative.

#### Vérification de la reproductibilité

L'ensemble des scripts de la RQ2 a été réexécuté après régénération de la base commune. Les résultats numériques ont été reproduits dans le même environnement d'exécution.

---

### 6.4. Analyse de la RQ3 : Facteurs contextuels et popularité

L'analyse étudie l'association entre la réutilisation des skills,
la licence et la popularité du dépôt de référence, en contrôlant
son ancienneté et son statut d'agrégateur potentiel.

#### Population d'analyse

L'analyse repose sur le corpus complet GitSkills, à partir de la
base commune `cleaned_skills_full.db`, utilisée en lecture seule.

| Indicateur | Effectif |
|---|---:|
| Contenus distincts | 1 877 937 |
| Contenus réutilisés | 230 351 |
| Contenus non réutilisés | 1 647 586 |
| Taux de réutilisation | 12,27 % |
| Observations complètes pour la régression | 1 871 764 |
| Dépôts de référence dans la régression | 241 346 |

#### Exécution

Depuis la racine du projet :

```bash
python scripts/RQ3/01_descriptif_tests.py
python scripts/RQ3/02_regression.py
python scripts/RQ3/03_sensibilite.py
python scripts/RQ3/04_figures.py

#### Description des scripts

| Script | Fonction |
|---|---|
| `rq3_commun.py` | Chargement des données et construction des variables |
| `01_descriptif_tests.py` | Statistiques descriptives et tests bivariés |
| `02_regression.py` | Régressions logistiques et calcul des VIF |
| `03_sensibilite.py` | Analyses de sensibilité |
| `04_figures.py` | Génération des graphiques |

Les indicateurs principaux sont lus directement depuis la table
`skills`. Les analyses nécessitant un nouveau calcul de la
diffusion sont effectuées en SQL afin de limiter la consommation
de mémoire.

#### Méthodes statistiques

- Test du Khi-deux et V de Cramér pour les variables catégorielles.
- Test de Mann-Whitney et delta de Cliff pour les variables quantitatives.
- Transformation logarithmique du nombre d'étoiles avec `log1p`.
- Régressions logistiques avec erreurs standard groupées par dépôt.
- Estimation des odds ratios et des intervalles de confiance à 95 %.
- Diagnostic de multicolinéarité par les VIF.

#### Modèles de régression

| Modèle | Variables explicatives |
|---|---|
| M1 | Licence |
| M2 | Licence et popularité |
| M3 | Licence, popularité et ancienneté |
| M4 | Licence, popularité, ancienneté et agrégateur |

Les quatre modèles utilisent les mêmes 1 871 764 observations
complètes afin de permettre leur comparaison.

#### Analyses de sensibilité

| Scénario | Description |
|---|---|
| S0 | Modèle principal, seuil agrégateur > 100 |
| S1 | Seuil agrégateur > 50 |
| S2 | Seuil agrégateur > 200 |
| S3 | Exclusion des agrégateurs et recalcul de la réutilisation |
| S4 | Réutilisation entre au moins deux dépôts |
| S5 | Dépôt de référence le plus ancien |
| S6 | Conservation des non-forks connus |
| S7 | Popularité mesurée par le nombre de forks |
| S8 | Erreurs standard non groupées |
| S9 | Seuil agrégateur > 500 |
| S10 | Seuil agrégateur > 1 000 |

Les indicateurs de réutilisation sont recalculés lorsque la
population d'occurrences change. Un nouveau représentant est
sélectionné lorsque le représentant initial est exclu mais que
le contenu reste observable.

#### Principaux résultats

Dans le modèle principal M4, le statut d'agrégateur est la seule
variable significativement associée à la réutilisation au seuil
de 5 % (OR = 1,948 ; IC 95 % [1,403 ; 2,706]).

La licence, la popularité et l'ancienneté ne présentent pas
d'association statistiquement significative dans ce modèle.

L'association avec les agrégateurs reste positive pour les
différents seuils étudiés, mais n'est plus significative pour
les seuils de 500 et 1 000 contenus.

Ces résultats décrivent des associations et ne permettent pas
d'établir des relations de causalité.

#### Fichiers générés

Les résultats statistiques sont enregistrés dans
`scripts/resultats/RQ3/` et les graphiques dans `figures/`,
aux formats PNG et PDF.

La table détaillée `rq3_table_analyse.csv`, lorsqu'elle est
exportée localement, n'est pas versionnée.

---
## 7. Utilisation de l'intelligence artificielle

