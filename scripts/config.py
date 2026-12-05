from pathlib import Path

# Pointe toujours vers MSR_gitSkills/, peu importe d'où le script est lancé
ROOT_DIR = Path(__file__).resolve().parent.parent

RAW_DB_PATH = ROOT_DIR / "data" / "agent_skills_sample.db"
RAW_DB_URI = f"file:{RAW_DB_PATH.as_posix()}?mode=ro"  # Lecture seule sécurisée
CLEAN_DB_PATH = ROOT_DIR / "data" / "cleaned_skills.db"
FIG_DIR = ROOT_DIR / "figures"
RESULTS_DIR = ROOT_DIR / "scripts" / "resultats"