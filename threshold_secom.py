"""SECOM: D 랜덤 포레스트의 '불량 확률 기준'을 바꿔 가며 잡은 불량 / 헛알람을 비교한다.
train_secom.py가 mart.secom_predictions에 저장한 확률을 읽기만 한다(아무것도 안 바꿈)."""
import os

import pandas as pd
import psycopg

DSN = os.getenv("SF_DSN", "postgresql://postgres:pw@localhost:5434/postgres?connect_timeout=5")

with psycopg.connect(DSN) as conn, conn.cursor() as cur:
    cur.execute("SELECT max(run_id) FROM mart.secom_predictions")       # 가장 최근 실행
    run_id = cur.fetchone()[0]
    cur.execute("SELECT actual, prob_failure FROM mart.secom_predictions WHERE run_id = %s", (run_id,))
    df = pd.DataFrame(cur.fetchall(), columns=["actual", "prob"])

fails = int(df["actual"].sum())
print(f"run_id={run_id}, 시험 {len(df)}줄, 실제 불량 {fails}개")

print("\n[불량 확률 분포] 실제 불량 / 실제 정상 각각")
print(df.groupby("actual")["prob"].describe()[["min", "25%", "50%", "75%", "max"]]
      .rename(index={0: "정상", 1: "불량"}).round(2).to_string())

print("\n[기준별] 기준 이상이면 '불량'이라고 찍는다")
for cut in [0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.05]:
    flag = df["prob"] >= cut
    caught = int((flag & (df["actual"] == 1)).sum())
    false_alarm = int((flag & (df["actual"] == 0)).sum())
    print(f"  기준 {cut:>4}: 잡은 불량 {caught:>2} / {fails}, 헛알람 {false_alarm:>3}, 찍은 수 {int(flag.sum()):>3}")
