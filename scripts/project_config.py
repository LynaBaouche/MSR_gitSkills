from pathlib import Path

# Répertoires principaux du projet
ROOT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT_DIR / "scripts"
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = SCRIPTS_DIR / "resultats"
FIGURES_DIR = ROOT_DIR / "figures"
FIG_DIR = FIGURES_DIR
# Bases de données (échantillon conservé en référence, dataset complet actif par défaut)
RAW_DB_PATH = DATA_DIR / "agent_skills_sample.db"
RAW_DB_URI = f"file:{RAW_DB_PATH.as_posix()}?mode=ro"

SAMPLE_CLEAN_DB_PATH = DATA_DIR / "cleaned_skills.db"
FULL_CLEAN_DB_PATH = DATA_DIR / "cleaned_skills_full.db"

# Base active utilisée par RQ1, RQ2 et RQ3
CLEAN_DB_PATH = FULL_CLEAN_DB_PATH
CLEAN_DB_URI = f"file:{CLEAN_DB_PATH.as_posix()}?mode=ro"