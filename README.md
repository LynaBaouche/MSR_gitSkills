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
├── Data/
│   ├── agent_skills_sample.db   # Échantillon officiel
│   ├── cleaned_skills.db        # Base préparée de l'échantillon
│   └── cleaned_skills_full.db   # Base préparée du corpus complet
├── scripts/
│   ├── project_config.py        # Configuration des chemins
│   ├── exploration.py           # Exploration des données
│   ├── qualite_donnees.py       # Audit de la qualité
│   ├── analyse_agregateurs.py
│   ├── preparation_donnees.py
│   ├── preparation_donnees_full.py
│   ├── verifier_base_full.py
│   ├── analyse_agregateurs_full.py
│   ├── RQ1/                    # Analyse de la RQ1
│   ├── RQ2/                    # Analyse de la RQ2
│   ├── RQ3/                    # Analyse de la RQ3
│   └── resultats/
│       ├── bilan_preparation.csv
│       ├── bilan_preparation_full.csv
│       ├── audit_full/
│       ├── RQ1/
│       ├── RQ2/
│       └── RQ3/
├── figures/
├── IEEE/
├── .gitignore
└── README.md
```
## 3. Données utilisées

L'étude repose sur le dataset officiel GitSkills du MSR 2027 Mining Challenge.

Une première phase exploratoire a été réalisée sur l'échantillon officiel afin de comprendre la structure des données, de vérifier leur qualité et de développer les scripts d'analyse. Les analyses finales ont ensuite été réalisées sur le corpus complet.

**Sources :**

- [GitSkills Sample](https://github.com/giuseppedestefanis/gitskills-sample)
- [GitSkills — Corpus complet](https://huggingface.co/datasets/mvaccargiu/gitskills)

| Indicateur | Échantillon préparé | Corpus complet préparé |
|---|---:|---:|
| Occurrences de fichiers SKILL.md | 29 786 | 3 797 068 |
| Contenus distincts | 13 000 | 1 877 937 |
| Dépôts GitHub | 11 841 | 282 200 |
| Propriétaires distincts | 10 786 | 195 841 |

Les transformations sont réalisées dans deux bases SQLite distinctes : `cleaned_skills.db` pour l'échantillon et `cleaned_skills_full.db` pour le corpus complet.

Les bases préparées sont utilisées en lecture seule lors des analyses statistiques.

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
- Conservation de toutes les occurrences des contenus retenus pour mesurer la diffusion entre dépôts et propriétaires.
- Inclusion des contenus vérifiés (`content_sha_ok = 1`) et réparés (`content_sha_ok = 2`).
- Vérification de l'unicité des identifiants et de l'intégrité référentielle.

Après préparation du corpus complet, la base d'analyse contient **1 877 937 contenus distincts** et **3 797 068 occurrences**, dont 1 851 133 contenus vérifiés et 26 804 contenus réparés.

### 5.2. Identification des agrégateurs potentiels

Un dépôt est considéré comme un agrégateur potentiel lorsqu'il contient strictement plus de **100 contenus distincts**.

Ce seuil a initialement été étudié sur l'échantillon, puis réévalué sur le corpus complet. Dans le corpus complet, le 99e percentile du nombre de contenus distincts par dépôt est égal à 101.

| Seuil | Nombre de dépôts | Part des occurrences |
|---|---:|---:|
| > 50 | 6 377 | 61,83 % |
| > 100 | 2 829 | 54,28 % |
| > 200 | 1 288 | 47,26 % |
| > 500 | 560 | 39,76 % |
| > 1 000 | 249 | 33,16 % |

Cette classification repose sur le volume de contenus observés et ne constitue pas une preuve de l'activité réelle d'agrégation du dépôt.

Les agrégateurs potentiels sont conservés dans l'analyse principale de la RQ2. Leur exclusion fait l'objet d'analyses de sensibilité avec recalcul des indicateurs de réutilisation.

Les contenus qui ne sont plus observables après exclusion ne sont pas assimilés à des contenus non réutilisés.

### 5.3. Traitement des données manquantes

Les données manquantes ne font pas l'objet d'une imputation systématique. Les exclusions sont réalisées selon les variables nécessaires à chaque analyse.

**Concernant la composition des skills :**

- 1 624 152 compositions complètes ;
- 252 250 compositions tronquées ;
- 1 535 compositions non collectées.

Les analyses principales portant sur la composition utilisent uniquement les compositions complètes.

**Concernant l'ancienneté du dépôt de référence :**

Les dates manquantes et les incohérences chronologiques sont traitées comme des valeurs manquantes. Les exclusions correspondantes sont réalisées lors des analyses nécessitant cette variable.

**Concernant les forks :**

Les occurrences associées à des dépôts dont le statut de fork est inconnu sont conservées dans l'analyse principale de la RQ2. Une analyse de sensibilité est réalisée en conservant uniquement les occurrences associées à des dépôts identifiés comme non-forks.

### 5.4. Base commune

La base `cleaned_skills_full.db` contient trois tables :

| Table | Unité d'observation | Lignes |
|---|---|---:|
| `repositories` | Dépôt GitHub | 282 200 |
| `occurrences` | Occurrence d'un fichier SKILL.md | 3 797 068 |
| `skills` | Contenu distinct | 1 877 937 |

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

#### Phase 1 — Exploration de l'échantillon

Télécharger l'échantillon officiel GitSkills, extraire la base `agent_skills_sample.db` et la placer dans le répertoire `Data/`.

Depuis la racine du projet, exécuter :

```bash
python scripts/exploration.py
python scripts/qualite_donnees.py
python scripts/analyse_agregateurs.py
python scripts/preparation_donnees.py
```

Cette première phase génère :

- `Data/cleaned_skills.db`
- `scripts/resultats/bilan_preparation.csv`

#### Phase 2 — Préparation du corpus complet

Le corpus complet est accessible au format Parquet sur Hugging Face.

La préparation repose sur DuckDB afin de limiter la consommation de mémoire lors du traitement des données.

Depuis la racine du projet, exécuter :

```bash
python scripts/preparation_donnees_full.py
python scripts/verifier_base_full.py
python scripts/analyse_agregateurs_full.py
```

La base commune utilisée pour les analyses finales est :

- `Data/cleaned_skills_full.db`

Les résultats des vérifications sont enregistrés dans :

- `scripts/resultats/bilan_preparation_full.csv`
- `scripts/resultats/audit_full/`

Les fichiers de bases de données ne sont pas versionnés sur GitHub.

### 6.3. Analyse de la RQ2 : Caractéristiques du contenu et de la composition

L'analyse étudie les associations entre les caractéristiques des skills et leur réutilisation entre au moins deux propriétaires GitHub distincts.

#### Populations d'analyse

Deux populations sont construites à partir de la table `skills` de la base commune `cleaned_skills_full.db`, utilisée en lecture seule.

| Population | Effectif | Réutilisés | Non réutilisés |
|---|---:|---:|---:|
| Contenu | 1 877 937 | 230 351 | 1 647 586 |
| Composition complète | 1 624 152 | 196 527 | 1 427 625 |

Les 253 785 contenus dont la composition est incomplète sont exclus des analyses principales de composition, mais conservés dans les analyses du contenu.

Un diagnostic de sélection compare les populations de composition complète et incomplète.

#### Variables étudiées

| Variable | Description |
|---|---|
| `body_chars` | Taille du contenu en caractères |
| `frontmatter_valid` | Validité syntaxique du frontmatter YAML |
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
python scripts/RQ2/visualisations_multivariees.py
python scripts/RQ2/analyse_sensibilite.py
python scripts/RQ2/comparaison_sample_full.py
```

Les scripts utilisent des requêtes SQL, des agrégations et des traitements par blocs afin de limiter la consommation de mémoire.

Le dernier script nécessite également la présence de la base préparée de l'échantillon `cleaned_skills.db`.

#### Description des scripts

| Script | Fonction |
|---|---|
| `preparation.py` | Construction des populations et diagnostic de sélection |
| `analyse_descriptive.py` | Statistiques descriptives et comparaison des groupes |
| `visualisations.py` | Génération des graphiques descriptifs |
| `tests_statistiques.py` | Tests bivariés, tailles d'effet, correction de Holm et bootstrap par propriétaire |
| `analyse_multivariee.py` | Régressions logistiques et diagnostics statistiques |
| `visualisations_multivariees.py` | Visualisation des probabilités estimées par les modèles quadratiques |
| `analyse_sensibilite.py` | Évaluation de la robustesse des associations |
| `comparaison_sample_full.py` | Vérification de la concordance entre l'échantillon et le corpus complet |

#### Méthodes statistiques

- Test bilatéral de Mann-Whitney U et delta de Cliff pour les variables quantitatives.
- Test du Khi-deux ou test exact de Fisher selon les effectifs théoriques, avec V de Cramér pour les variables binaires.
- Correction de Holm pour les comparaisons multiples, avec un seuil de significativité de 5 %.
- Bootstrap par propriétaire de référence avec 5 000 réplications et une graine aléatoire fixée à 42.
- Régressions logistiques avec erreurs standards robustes groupées par propriétaire de référence.
- Estimation des odds ratios et de leurs intervalles de confiance individuels à 95 %.
- Diagnostic de multicolinéarité par corrélations de Spearman et VIF.
- Transformation logarithmique des variables quantitatives avec `log1p`.
- Diagnostic de linéarité du logit et estimation complémentaire de modèles quadratiques.
- Tests de Wald conjoints pour les variables quantitatives introduites sous forme quadratique.

Les logarithmes décimaux des p-values sont également calculés pour éviter les problèmes de représentation numérique des valeurs extrêmement faibles.

#### Modèles de régression

| Modèle | Variables explicatives | Effectif |
|---|---|---:|
| M1 contenu | Taille du contenu et validité YAML | 1 877 937 |
| M1 composition complète | Taille du contenu et validité YAML | 1 624 152 |
| M2 complet | Taille, validité YAML, scripts, références et fichiers annexes | 1 624 152 |

L'estimation de M1 sur les deux populations permet de distinguer les différences liées à la sélection des observations de celles liées à l'introduction des variables de composition.

Des modèles quadratiques complémentaires permettent d'étudier les associations non linéaires des variables quantitatives avec la réutilisation.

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

Les sept scénarios conduisent à l'estimation de 26 modèles : 13 modèles linéaires dans le logit et 13 modèles quadratiques.

La correction de Holm est appliquée séparément pour chaque combinaison de scénario et de modèle.

#### Comparaison entre l'échantillon et le corpus complet

Une vérification complémentaire compare les 13 000 contenus de l'échantillon avec les contenus correspondants du corpus complet.

Les caractéristiques étudiées dans la RQ2, les représentants et les indicateurs principaux de réutilisation sont concordants pour les contenus communs.

Des différences sont observées dans la classification des agrégateurs potentiels, car celle-ci dépend du nombre de contenus observés dans chaque corpus.

Cette comparaison constitue un contrôle de cohérence des données et non une validation sur un échantillon indépendant.

#### Fichiers générés

Les résultats statistiques sont enregistrés dans `scripts/resultats/RQ2/`.

Les principaux fichiers de résultats sont :

| Fichier | Contenu |
|---|---|
| `bilan_populations.csv` | Effectifs des populations d'analyse |
| `descriptif_quantitatif.csv` | Statistiques descriptives quantitatives |
| `descriptif_binaire.csv` | Statistiques descriptives binaires |
| `tests_quantitatifs.csv` | Tests de Mann-Whitney et delta de Cliff |
| `tests_binaires.csv` | Tests d'association et V de Cramér |
| `bootstrap_quantitatifs.csv` | Intervalles de confiance des tailles d'effet quantitatives |
| `bootstrap_binaires.csv` | Intervalles de confiance des associations binaires |
| `regression_m2_holm.csv` | Résultats ajustés du modèle multivarié principal |
| `regression_m2_quadratique_holm.csv` | Résultats des tests du modèle quadratique |
| `sensibilite_robustesse.csv` | Synthèse des analyses de sensibilité |

Les autres fichiers CSV contiennent les diagnostics statistiques, les résultats détaillés des modèles et les contrôles complémentaires.

Les graphiques sont enregistrés dans `figures/RQ2/`, aux formats PNG et PDF.

#### Précautions d'interprétation

Les analyses sont exploratoires et portent sur des associations statistiques, sans établir de causalité.

La réutilisation correspond à une duplication observable du contenu entre propriétaires distincts, et non à une utilisation effective du skill.

Les caractéristiques de composition décrivent uniquement l'occurrence représentative.

La validité syntaxique du frontmatter YAML ne constitue pas une mesure exhaustive de la qualité des métadonnées.

L'exclusion des compositions incomplètes peut introduire un biais de sélection, étudié à travers les diagnostics et les analyses de sensibilité.

#### Vérifications de reproductibilité

Les scripts ont été exécutés sur le corpus complet avec des contrôles de cohérence des effectifs et des résultats.

Les méthodes de calcul statistique adaptées au volume des données ont été vérifiées sur des données synthétiques par comparaison avec les méthodes statistiques de référence.

Les résultats du scénario de référence des analyses de sensibilité ont également été comparés aux résultats de l'analyse multivariée principale.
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
```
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

ChatGPT a été utilisé comme outil d'assistance à l'analyse des données, notamment pour le développement et le débogage des scripts Python et SQL, ainsi que pour la compréhension des méthodes statistiques.

