import sqlite3
import pandas as pd
from project_config import RAW_DB_URI

conn = sqlite3.connect(RAW_DB_URI, uri=True)

tables = ["artifacts", "repos", "artifact_siblings"]

for table in tables:
    print("\nTable :", table)

    colonnes = pd.read_sql_query(
        f"PRAGMA table_info({table})", conn
    )
    print(colonnes[["name", "type"]].to_string(index=False))

    nombre = pd.read_sql_query(
        f"SELECT COUNT(*) AS total FROM {table}", conn
    )
    print("Nombre de lignes :", nombre["total"][0])

conn.close()