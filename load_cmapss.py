"""시계열 1단계: NASA C-MAPSS FD001(터보팬 엔진 열화 시뮬레이션)을 받아 Postgres raw에 적재한다.
한 줄 = 엔진 1대의 1사이클. 두 번 돌려도 행 수는 그대로다(같은 트랜잭션 안에서 TRUNCATE 후 COPY).

  raw.cmapss_train  엔진 100대, 고장 날 때까지의 기록 (마지막 사이클 = 고장)
  raw.cmapss_test   엔진 100대, 고장 전에 끊긴 기록
  raw.cmapss_rul    test 엔진별 정답: 끊긴 시점에서 고장까지 남은 사이클 수
"""
import io
import os
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import psycopg

URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
DATA_DIR = Path("data/cmapss")
DSN = os.getenv("SF_DSN", "postgresql://postgres:pw@localhost:5434/postgres?connect_timeout=5")

# 원본 파일에 머리글이 없다. readme.txt 기준: 엔진 번호, 사이클, 운전 조건 3개, 센서 21개
COLS = ["unit", "cycle", "setting1", "setting2", "setting3"] + [f"s{i:02d}" for i in range(1, 22)]


def download():
    if list(DATA_DIR.rglob("train_FD001.txt")):
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    buf = io.BytesIO()
    with urllib.request.urlopen(req, timeout=60) as r:
        total = int(r.headers.get("Content-Length") or 0)
        while chunk := r.read(256 * 1024):      # NASA 서버가 느려서 받은 만큼 보여 준다
            buf.write(chunk)
            print(f"\r받는 중 {buf.tell() / 1e6:.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    zipfile.ZipFile(buf).extractall(DATA_DIR)


def find(name: str) -> Path:
    return next(DATA_DIR.rglob(name))   # zip 안에 폴더가 있어도 찾는다


def read(name: str) -> pd.DataFrame:
    df = pd.read_csv(find(name), sep=r"\s+", header=None)   # 공백 구분, 줄 끝에도 공백이 있다
    df.columns = COLS
    return df.astype({"unit": int, "cycle": int})


def read_rul() -> pd.DataFrame:
    # RUL_FD001.txt: 한 줄에 숫자 하나, n번째 줄 = test의 n번 엔진
    rul = pd.read_csv(find("RUL_FD001.txt"), sep=r"\s+", header=None, names=["rul"])
    rul.insert(0, "unit", range(1, len(rul) + 1))
    return rul


def ddl(table: str) -> str:
    sensors = ",\n    ".join(f"{c} double precision" for c in COLS[2:])
    return (f"CREATE TABLE IF NOT EXISTS raw.{table} (\n"
            "    unit integer NOT NULL,\n"
            "    cycle integer NOT NULL,\n"
            f"    {sensors},\n"
            "    PRIMARY KEY (unit, cycle)\n);")


def copy(cur, table: str, df: pd.DataFrame):
    cur.execute(f"TRUNCATE raw.{table}")
    with cur.copy(f"COPY raw.{table} ({', '.join(df.columns)}) FROM STDIN WITH (FORMAT csv)") as cp:
        cp.write(df.to_csv(index=False, header=False))


def main():
    download()
    train, test, rul = read("train_FD001.txt"), read("test_FD001.txt"), read_rul()
    with psycopg.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute("CREATE SCHEMA IF NOT EXISTS raw")
        cur.execute(ddl("cmapss_train"))
        cur.execute(ddl("cmapss_test"))
        cur.execute("CREATE TABLE IF NOT EXISTS raw.cmapss_rul (unit integer PRIMARY KEY, rul integer NOT NULL)")
        copy(cur, "cmapss_train", train)
        copy(cur, "cmapss_test", test)
        copy(cur, "cmapss_rul", rul)
        for t in ("cmapss_train", "cmapss_test"):
            cur.execute(f"SELECT count(*), count(DISTINCT unit) FROM raw.{t}")
            n, units = cur.fetchone()
            cur.execute(f"SELECT min(m), max(m) FROM (SELECT max(cycle) m FROM raw.{t} GROUP BY unit) x")
            lo, hi = cur.fetchone()
            print(f"{t}: rows={n}, 엔진={units}, 엔진별 기록 길이={lo}~{hi} 사이클")
        cur.execute("SELECT count(*), min(rul), max(rul) FROM raw.cmapss_rul")
        print("cmapss_rul: rows={}, 남은 수명={}~{} 사이클".format(*cur.fetchone()))
    # 기대값: train rows=20631 엔진=100, test rows=13096 엔진=100, rul rows=100


if __name__ == "__main__":
    main()
