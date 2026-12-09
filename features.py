"""2단계: raw.ai4i를 읽어서 모델에 넣을 X(입력)와 y(정답)를 만든다."""
import os

import pandas as pd
import psycopg

DSN = os.getenv("SF_DSN", "postgresql://postgres:pw@localhost:5434/postgres?connect_timeout=5")


def load_raw() -> pd.DataFrame:
    with psycopg.connect(DSN) as conn:
        return pd.read_sql("SELECT * FROM raw.ai4i ORDER BY uid", conn)


def make_features(df: pd.DataFrame):
    df = df.copy()

    # 온도 차이 (공정 온도 - 공기 온도): 열이 안 빠지면 방열 고장
    df["temp_diff"] = df.process_temperature - df.air_temperature

    # 동력 (토크 x 회전 속도): 너무 낮거나 높으면 동력 고장
    df["power"] = df.rotational_speed * df.torque

    # 공구 마모 x 토크: 과부하 고장 규칙이 이 곱으로 정해져 있어 직접 넣는다 (놓친 고장 분석 후 추가)
    df["wear_x_torque"] = df.tool_wear * df.torque

    # 품질 등급 L/M/H -> 0/1/2 (순서가 있어 순서 인코딩)
    df["type"] = df["type"].map({"L": 0, "M": 1, "H": 2})

    # X = 모델이 볼 컬럼 / y = machine_failure
    # 뺀 것: uid, product_id(식별자), twf~rnf(고장 유형 = 정답의 일부라 넣으면 정답 누출)
    X = df.drop(columns=["uid", "product_id", "twf", "hdf", "pwf", "osf", "rnf", "machine_failure"])
    y = df["machine_failure"]
    return X, y


if __name__ == "__main__":
    df = load_raw()
    X, y = make_features(df)
    print(X.shape, y.shape)
    print(list(X.columns))