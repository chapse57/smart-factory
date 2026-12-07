"""SECOM 2단계: 정제. raw.secom을 읽어 학습/시험으로 나누고, 쓸모없는 센서를 버리고, 빈 칸을 채운다.

순서가 중요하다.
  1. 학습 / 시험 나누기 (시험 = 아직 안 들어온 미래 데이터인 척)
  2. 버릴 센서 고르기   : 학습 데이터만 보고 정한다
       - 빈 칸 50% 넘는 센서 (진우 결정 12/7)
       - 값이 1종류뿐인 센서 (항상 같은 값이라 불량/합격 구분에 아무 정보가 없다)
  3. 중간값 구하기      : 학습 데이터로만 구한다
  4. 그 중간값으로 학습·시험 둘 다 빈 칸 채우기
     공장에 새 데이터가 들어와도 중간값을 다시 구하지 않고 학습 때 값을 쓰는 것과 같다.

다른 파일에서:  from clean_secom import load_secom_split
               X_train, X_test, y_train, y_test = load_secom_split()
"""
import os

import pandas as pd
import psycopg
from sklearn.model_selection import train_test_split

DSN = os.getenv("SF_DSN", "postgresql://postgres:pw@localhost:5434/postgres?connect_timeout=5")
NAN_CUT = 0.5   # 빈 칸 비율이 이보다 크면 버린다


def load_raw() -> pd.DataFrame:
    with psycopg.connect(DSN) as conn:
        return pd.read_sql("SELECT * FROM raw.secom ORDER BY id", conn)


def clean_split(df: pd.DataFrame, verbose: bool = True):
    df = df.set_index("id")      # 행 번호 = raw.secom의 id. 나중에 예측을 원본과 이어 붙일 때 쓴다
    sensors = [c for c in df.columns if c.startswith("s")]
    X, y = df[sensors], df["fail"]

    # 1. 나누기: AI4I와 똑같이 2할 시험, 불량 비율 맞춤, 시드 42
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 2. 버릴 센서: 학습 데이터 기준
    nan_ratio = X_train.isna().mean()
    too_empty = nan_ratio[nan_ratio > NAN_CUT].index
    constant = X_train.nunique()[lambda u: u <= 1].index      # 빈 칸 빼고 서로 다른 값이 1개 이하
    drop = too_empty.union(constant)
    X_train, X_test = X_train.drop(columns=drop), X_test.drop(columns=drop)

    # 3~4. 중간값: 학습 데이터로만 구해서 양쪽에 채운다
    median = X_train.median()
    nan_before = int(X_train.isna().sum().sum()), int(X_test.isna().sum().sum())
    X_train, X_test = X_train.fillna(median), X_test.fillna(median)

    if verbose:
        print(f"학습/시험 행 수: {len(X_train)} / {len(X_test)}, 불량 수: {y_train.sum()} / {y_test.sum()}")
        print(f"버린 센서: 빈 칸 {int(NAN_CUT*100)}%↑ {len(too_empty)}개 + 값 1종류 {len(constant)}개 "
              f"- 겹침 {len(too_empty.intersection(constant))}개 = {len(drop)}개")
        print(f"남은 센서: {X_train.shape[1]}개 (원래 {len(sensors)}개)")
        print(f"중간값으로 채운 빈 칸: 학습 {nan_before[0]}개, 시험 {nan_before[1]}개")
        print(f"채운 뒤 남은 빈 칸: {int(X_train.isna().sum().sum()) + int(X_test.isna().sum().sum())}개 (0이어야 함)")

    return X_train, X_test, y_train, y_test


def load_secom_split(verbose: bool = True):
    return clean_split(load_raw(), verbose)


if __name__ == "__main__":
    load_secom_split()
