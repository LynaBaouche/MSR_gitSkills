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
