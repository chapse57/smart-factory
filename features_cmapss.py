"""시계열 2단계: raw.cmapss_train을 읽어서 정답 칸 rul(고장까지 남은 사이클 수)을 붙인다."""
import os

import pandas as pd
import psycopg

DSN = os.getenv("SF_DSN", "postgresql://postgres:pw@localhost:5434/postgres?connect_timeout=5")


def load_train() -> pd.DataFrame:
    with psycopg.connect(DSN) as conn:
        return pd.read_sql("SELECT * FROM raw.cmapss_train ORDER BY unit, cycle", conn)


def add_rul(df: pd.DataFrame) -> pd.DataFrame:
    """train의 엔진은 전부 고장 날 때까지 돌렸다 = 엔진별 마지막 사이클이 고장 시점.
    rul = 그 엔진의 마지막 사이클 - 지금 사이클  (엔진 1번은 192에서 고장 → 100사이클째 줄은 92)"""
    df = df.copy()
    last = df.groupby("unit")["cycle"].transform("max")   # 줄마다 자기 엔진의 마지막 사이클을 붙인다
    df["rul"] = last - df["cycle"]
    return df


def load_test_last() -> pd.DataFrame:
    """test 엔진 100대의 '끊긴 시점'(마지막 줄) 한 줄씩 + 정답 rul(raw.cmapss_rul).
    공장으로 치면 "지금 이 설비, 앞으로 얼마나 더 돌까?"를 묻는 순간이다."""
    sql = """
        SELECT t.*, r.rul
        FROM raw.cmapss_test t
        JOIN (SELECT unit, max(cycle) AS cycle FROM raw.cmapss_test GROUP BY unit) m USING (unit, cycle)
        JOIN raw.cmapss_rul r USING (unit)
        ORDER BY t.unit
    """
    with psycopg.connect(DSN) as conn:
        return pd.read_sql(sql, conn)


FEATURES = ["setting1", "setting2", "setting3"] + [f"s{i:02d}" for i in range(1, 22)]   # 모델이 볼 칸 24개


if __name__ == "__main__":
    df = add_rul(load_train())
    one = df[df.unit == 1]
    print(one[["unit", "cycle", "rul"]].head(3))
    print(one[["unit", "cycle", "rul"]].tail(3))
    test = load_test_last()
    print(test[["unit", "cycle", "rul"]].head(3))
    print("train", df.shape, "test", test.shape)
