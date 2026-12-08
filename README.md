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

- Python 3
- pandas
- SQLite (module standard `sqlite3` de Python)

Installation de pandas :

```bash
pip install pandas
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

### 6.3. Analyse de la RQ3 — Facteurs contextuels et popularité

L'analyse étudie l'association entre la réutilisation des skills, la licence et la popularité du dépôt de référence, en contrôlant son ancienneté et son statut d'agrégateur potentiel.

#### Dépendances

```bash
pip install pandas numpy scipy statsmodels scikit-learn matplotlib
```

#### Exécution

Depuis la racine du projet :

```bash
python scripts/RQ3/01_descriptif_tests.py
python scripts/RQ3/02_regression.py
python scripts/RQ3/03_sensibilite.py
python scripts/RQ3/04_figures.py
```

Le module `rq3_commun.py` contient les fonctions communes de chargement des données et de construction des variables d'analyse. Il utilise directement la base source en lecture seule.

| Script | Fonction |
|---|---|
| `rq3_commun.py` | Construction de la table d'analyse |
| `01_descriptif_tests.py` | Statistiques descriptives et tests bivariés |
| `02_regression.py` | Régressions logistiques et contrôle de la multicolinéarité |
| `03_sensibilite.py` | Analyses de sensibilité |
| `04_figures.py` | Génération des graphiques |

#### Méthodes statistiques

- Test du Khi-deux et V de Cramér pour les variables catégorielles.
- Test de Mann-Whitney et delta de Cliff pour les variables quantitatives.
- Régression logistique avec erreurs standard groupées par dépôt de référence.
- Estimation des odds ratios et de leurs intervalles de confiance à 95 %.
- Analyses de sensibilité selon les seuils d'agrégation, la définition de la réutilisation, le choix du dépôt de référence et la mesure de popularité.

L'analyse descriptive porte sur 13 000 contenus distincts. La régression utilise 12 956 observations complètes.

#### Fichiers générés

Les résultats statistiques sont enregistrés dans `scripts/resultats/RQ3/` et les graphiques dans `figures/`, aux formats PNG et PDF.

La table détaillée `rq3_table_analyse.csv` est générée localement et n'est pas versionnée.

### 6.3. Analyse de la RQ3 — Facteurs contextuels et popularité

L'analyse étudie l'association entre la réutilisation des skills, la licence et la popularité du dépôt de référence, en contrôlant son ancienneté et son statut d'agrégateur potentiel.

#### Dépendances

```bash
pip install pandas numpy scipy statsmodels scikit-learn matplotlib
```

#### Exécution

Depuis la racine du projet :

```bash
python scripts/RQ3/01_descriptif_tests.py
python scripts/RQ3/02_regression.py
python scripts/RQ3/03_sensibilite.py
python scripts/RQ3/04_figures.py
```

Le module `rq3_commun.py` contient les fonctions communes de chargement des données et de construction des variables d'analyse. Il utilise directement la base source en lecture seule.

| Script | Fonction |
|---|---|
| `rq3_commun.py` | Construction de la table d'analyse |
| `01_descriptif_tests.py` | Statistiques descriptives et tests bivariés |
| `02_regression.py` | Régressions logistiques et contrôle de la multicolinéarité |
| `03_sensibilite.py` | Analyses de sensibilité |
| `04_figures.py` | Génération des graphiques |

#### Méthodes statistiques

- Test du Khi-deux et V de Cramér pour les variables catégorielles.
- Test de Mann-Whitney et delta de Cliff pour les variables quantitatives.
- Régression logistique avec erreurs standard groupées par dépôt de référence.
- Estimation des odds ratios et de leurs intervalles de confiance à 95 %.
- Analyses de sensibilité selon les seuils d'agrégation, la définition de la réutilisation, le choix du dépôt de référence et la mesure de popularité.

L'analyse descriptive porte sur 13 000 contenus distincts. La régression utilise 12 956 observations complètes.

#### Fichiers générés

Les résultats statistiques sont enregistrés dans `scripts/resultats/RQ3/` et les graphiques dans `figures/`, aux formats PNG et PDF.

La table détaillée `rq3_table_analyse.csv` est générée localement et n'est pas versionnée.


## 7. Utilisation de l'intelligence artificielle

ChatGPT a été utilisé comme outil d'assistance à l'analyse des données, à la définition du protocole expérimental, au développement et au débogage des scripts ainsi qu'à la documentation technique de la préparation des données.

Les résultats numériques proviennent de l'exécution des scripts sur l'échantillon GitSkills.
