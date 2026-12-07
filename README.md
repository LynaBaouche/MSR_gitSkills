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
├── data/                        # Bases SQLite/DuckDB (ignorées par Git via .gitignore)
│   ├── agent_skills_sample.db   # Échantillon brut officiel gitskills-sample
│   └── cleaned_skills.db        # Base nettoyée partagée entre RQ1, RQ2 et RQ3
├── scripts/
│   ├── config.py                # Chemins centralisés (lecture seule sur la base brute)
│   ├── exploration.py           # Inspection du schéma, des tables et des volumes
│   ├── qualite_donnees.py       # Audit des valeurs manquantes et distributions initiales
│   ├── preparation_donnees.py   # Filtrage justifié, déduplication et génération de cleaned_skills.db
│   ├── RQ1/                     # Scripts d'analyse, tests et graphiques pour RQ1
│   ├── RQ2/                     # Scripts d'analyse, tests et graphiques pour RQ2
│   ├── RQ3/                     # Scripts d'analyse, tests et graphiques pour RQ3
│   └── resultats/               # Tableaux récapitulatifs (CSV/LaTeX) générés par les scripts
├── figures/                     # Graphiques exportés (PDF/PNG) intégrés dans l'article
├── IEEE/                        # Sources LaTeX de l'article IEEE (4 pages + 1 page références)
└── README.md                    # Documentation du projet et protocole de reproductibilité
