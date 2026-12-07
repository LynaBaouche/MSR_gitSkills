from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

RAW_DB_PATH = ROOT_DIR / "data" / "agent_skills_sample.db"
RAW_DB_URI = f"{RAW_DB_PATH.as_uri()}?mode=ro"

CLEAN_DB_PATH = ROOT_DIR / "data" / "cleaned_skills.db"

FIG_DIR = ROOT_DIR / "figures"
RESULTS_DIR = ROOT_DIR / "scripts" / "resultats"