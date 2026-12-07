"""SECOM 2단계 준비: 고치기 전에 센서 상태를 숫자로 들여다본다. (아무것도 바꾸지 않고 출력만 한다)"""
import os

import pandas as pd
import psycopg

DSN = os.getenv("SF_DSN", "postgresql://postgres:pw@localhost:5434/postgres?connect_timeout=5")

with psycopg.connect(DSN) as conn:
    df = pd.read_sql("SELECT * FROM raw.secom ORDER BY id", conn)

sensors = [c for c in df.columns if c.startswith("s")]
S = df[sensors]

# 질문 1: 빈 칸이 센서마다 고르게 있나, 몇몇 센서에 몰려 있나?
nan_ratio = S.isna().mean()          # 센서별 빈 칸 비율 (0 = 빈 칸 없음, 1 = 전부 빈 칸)
print("[질문 1] 센서별 빈 칸 비율")
print(f"  빈 칸이 하나도 없는 센서: {(nan_ratio == 0).sum()}개")
for cut in [0.05, 0.2, 0.5]:
    print(f"  빈 칸이 {int(cut*100)}% 넘는 센서: {(nan_ratio > cut).sum()}개")
print("  빈 칸 많은 센서 TOP 10:")
print(nan_ratio.sort_values(ascending=False).head(10).round(3).to_string())

# 질문 2: 값이 전부 똑같은 센서가 있나?
uniq = S.nunique()                   # 센서별 서로 다른 값 개수 (빈 칸 제외)
print("\n[질문 2] 센서별 서로 다른 값 개수")
print(f"  값이 딱 1종류뿐인 센서(항상 같은 값): {(uniq <= 1).sum()}개")
