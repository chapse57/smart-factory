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

    # TODO 1: 온도 차이 컬럼 만들기 (공정 온도 - 공기 온도)
    df["temp_diff"] = df.process_temperature - df.air_temperature


    # TODO 2: 동력 컬럼 만들기 (토크 x 회전 속도)
    df["power"] = df.rotational_speed * df.torque

    df["wear_x_torque"] = df.tool_wear * df.torque

    # TODO 3: type(L/M/H)을 숫자로 바꾸기

    df["type"] = df["type"].map({"L": 0, "M": 1, "H": 2})

    # TODO 4: X = 모델이 볼 컬럼만 / y = machine_failure
    #         빼야 할 것: uid, product_id, twf, hdf, pwf, osf, rnf (그리고 정답인 machine_failure)
    X = df.drop(columns=["uid", "product_id", "twf", "hdf", "pwf", "osf", "rnf", "machine_failure"])
    y = df["machine_failure"]
    return X, y


if __name__ == "__main__":
    df = load_raw()
    X, y = make_features(df)
    print(X.shape, y.shape)
    print(list(X.columns))