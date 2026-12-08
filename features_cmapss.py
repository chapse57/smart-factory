"""시계열 2단계: raw.cmapss_train / cmapss_test를 읽어서 정답 칸 rul과 흐름 특징을 만든다."""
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


def load_test() -> pd.DataFrame:
    """test 엔진 100대의 기록 전체 (13,096줄). 흐름 특징을 만들려면 끊긴 시점 이전 줄도 필요하다."""
    with psycopg.connect(DSN) as conn:
        return pd.read_sql("SELECT * FROM raw.cmapss_test ORDER BY unit, cycle", conn)


def load_test_rul() -> pd.DataFrame:
    with psycopg.connect(DSN) as conn:
        return pd.read_sql("SELECT unit, rul FROM raw.cmapss_rul ORDER BY unit", conn)


def last_rows(df: pd.DataFrame, rul: pd.DataFrame) -> pd.DataFrame:
    """엔진별 마지막 줄(끊긴 시점)만 남기고 정답 rul을 붙인다."""
    last = df[df["cycle"] == df.groupby("unit")["cycle"].transform("max")]
    return last.merge(rul, on="unit").sort_values("unit").reset_index(drop=True)


# 값이 실제로 움직이는 센서 14개. 나머지 7개(s01, s05, s06, s10, s16, s18, s19)는 거의 한 값이라 흐름을 볼 게 없다.
FLOW_SENSORS = ["s02", "s03", "s04", "s07", "s08", "s09", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]


def add_flow(df: pd.DataFrame, window: int = 10, start: int = 10) -> pd.DataFrame:
    """한 줄만 보던 것을, 그 엔진의 지난 기록까지 보게 하는 칸을 붙인다. (엔진별로 따로 계산)

      s04_avg : 최근 window사이클 평균. 한 줄짜리 값은 잡음으로 흔들리니 평균으로 고른다.
      s04_dev : s04_avg - (그 엔진의 처음 start사이클 평균). "이 엔진이 자기 새것 상태에서 얼마나 움직였나".
                엔진마다 출발 값이 다르다(s04 기준 95번은 1394, 73번은 1410). 같은 1410이어도
                73번에겐 새것이고 95번에겐 한참 닳은 상태라서, 출발점 대비 변화량을 따로 준다.
    지금 줄과 그 이전 줄만 쓴다. 미래 줄은 보지 않는다.
    """
    df = df.sort_values(["unit", "cycle"]).copy()
    g = df.groupby("unit")[FLOW_SENSORS]
    avg = g.rolling(window, min_periods=1).mean().reset_index(level=0, drop=True)
    base = g.transform(lambda s: s.iloc[:start].mean())
    for c in FLOW_SENSORS:
        df[f"{c}_avg"] = avg[c]
        df[f"{c}_dev"] = avg[c] - base[c]
    return df


AVG_FEATURES = [f"{c}_avg" for c in FLOW_SENSORS]
DEV_FEATURES = [f"{c}_dev" for c in FLOW_SENSORS]

FEATURES = ["setting1", "setting2", "setting3"] + [f"s{i:02d}" for i in range(1, 22)]   # 모델이 볼 칸 24개


if __name__ == "__main__":
    df = add_rul(load_train())
    one = df[df.unit == 1]
    print(one[["unit", "cycle", "rul"]].head(3))
    print(one[["unit", "cycle", "rul"]].tail(3))
    test = load_test_last()
    print(test[["unit", "cycle", "rul"]].head(3))
    print("train", df.shape, "test", test.shape)
