"""1단계: AI4I 2020 원본을 받아 Postgres raw.ai4i에 적재한다.
두 번 돌려도 10,000행 그대로다(같은 트랜잭션 안에서 TRUNCATE 후 COPY)."""
import os
import re
from pathlib import Path

import pandas as pd
import psycopg

CSV = Path("data/ai4i2020.csv")
DSN = os.getenv("SF_DSN", "postgresql://postgres:pw@localhost:5434/postgres?connect_timeout=5")


def snake(col: str) -> str:
    # "Air temperature [K]" -> "air_temperature"
    col = re.sub(r"\[.*?\]", "", col).strip().lower()
    return re.sub(r"[^0-9a-z]+", "_", col).strip("_")


def get_data() -> pd.DataFrame:
    if not CSV.exists():
        from ucimlrepo import fetch_ucirepo
        CSV.parent.mkdir(exist_ok=True)
        fetch_ucirepo(id=601).data.original.to_csv(CSV, index=False)
    df = pd.read_csv(CSV)
    df.columns = [snake(c) for c in df.columns]
    return df


DDL = """
CREATE SCHEMA IF NOT EXISTS raw;
CREATE TABLE IF NOT EXISTS raw.ai4i (
    uid                 integer PRIMARY KEY,
    product_id          text    NOT NULL,
    type                text    NOT NULL,
    air_temperature     double precision NOT NULL,
    process_temperature double precision NOT NULL,
    rotational_speed    integer NOT NULL,
    torque              double precision NOT NULL,
    tool_wear           integer NOT NULL,
    machine_failure     smallint NOT NULL,
    twf smallint NOT NULL, hdf smallint NOT NULL, pwf smallint NOT NULL,
    osf smallint NOT NULL, rnf smallint NOT NULL
);
"""
COLS = ["uid", "product_id", "type", "air_temperature", "process_temperature",
        "rotational_speed", "torque", "tool_wear", "machine_failure",
        "twf", "hdf", "pwf", "osf", "rnf"]


def main():
    df = get_data()[COLS]
    with psycopg.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute(DDL)
        cur.execute("TRUNCATE raw.ai4i")
        with cur.copy(f"COPY raw.ai4i ({', '.join(COLS)}) FROM STDIN WITH (FORMAT csv)") as cp:
            cp.write(df.to_csv(index=False, header=False))
        cur.execute("SELECT count(*), sum(machine_failure) FROM raw.ai4i")
        n, fails = cur.fetchone()
    print(f"rows={n}, machine_failure={fails}")  # 기대값: rows=10000, machine_failure=339


if __name__ == "__main__":
    main()
