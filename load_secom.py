"""SECOM 1단계: UCI SECOM(반도체 공정 실측)을 받아 Postgres raw.secom에 적재한다.
두 번 돌려도 1,567행 그대로다(같은 트랜잭션 안에서 TRUNCATE 후 COPY)."""
import io
import os
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import psycopg

URL = "https://archive.ics.uci.edu/static/public/179/secom.zip"
DATA_DIR = Path("data/secom")
DSN = os.getenv("SF_DSN", "postgresql://postgres:pw@localhost:5434/postgres?connect_timeout=5")


def download():
    if list(DATA_DIR.rglob("secom.data")):
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(DATA_DIR)


def find(name: str) -> Path:
    return next(DATA_DIR.rglob(name))   # zip 안에 폴더가 있어도 찾는다


def read() -> pd.DataFrame:
    # secom.data: 한 줄 = 생산 1건, 공백으로 구분된 센서값 590개, 빈 값은 NaN
    X = pd.read_csv(find("secom.data"), sep=r"\s+", header=None, na_values=["NaN"])
    X.columns = [f"s{i:03d}" for i in range(X.shape[1])]          # 센서 이름이 없어서 s000~s589로 붙인다
    # secom_labels.data: -1 "19/07/2008 11:55:00"  (-1 = 합격, 1 = 불량)
    lab = pd.read_csv(find("secom_labels.data"), sep=" ", header=None, quotechar='"', names=["label", "ts"])
    df = pd.DataFrame({
        "id": range(1, len(X) + 1),
        "ts": pd.to_datetime(lab["ts"], format="%d/%m/%Y %H:%M:%S"),
        "fail": (lab["label"] == 1).astype(int),                    # 1 = 불량, 0 = 합격
    })
    return pd.concat([df, X], axis=1)


def main():
    download()
    df = read()
    sensors = [c for c in df.columns if c.startswith("s")]
    ddl = ("CREATE SCHEMA IF NOT EXISTS raw;\n"
           "CREATE TABLE IF NOT EXISTS raw.secom (\n"
           "    id integer PRIMARY KEY,\n"
           "    ts timestamp NOT NULL,\n"
           "    fail smallint NOT NULL,\n    "
           + ",\n    ".join(f"{c} double precision" for c in sensors)
           + "\n);")
    with psycopg.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute(ddl)
        cur.execute("TRUNCATE raw.secom")
        with cur.copy(f"COPY raw.secom ({', '.join(df.columns)}) FROM STDIN WITH (FORMAT csv)") as cp:
            cp.write(df.to_csv(index=False, header=False, date_format="%Y-%m-%d %H:%M:%S"))
        cur.execute("SELECT count(*), sum(fail), min(ts), max(ts) FROM raw.secom")
        n, fails, t0, t1 = cur.fetchone()
    nan_cells = int(df[sensors].isna().sum().sum())
    print(f"rows={n}, fail={fails}, sensors={len(sensors)}, 기간={t0} ~ {t1}, 빈 칸={nan_cells}")
    # 기대값: rows=1567, fail=104, sensors=590


if __name__ == "__main__":
    main()
