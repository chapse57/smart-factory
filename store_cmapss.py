"""시계열 결과 적재: 잔여수명 모델 비교 결과와 최종 모델의 예측을 Postgres mart 스키마에 저장한다.

- mart.rul_runs        : 실행할 때마다 모델별 성적 한 줄씩 쌓인다(실행 이력).
- mart.rul_predictions : 최종 모델이 test 엔진 100대에 낸 예측. (unit, cycle)로 raw.cmapss_test와 이어진다.
고장/정상 분류용 mart.model_runs와는 성적 칸이 달라서(재현율 대신 평균 오차) 표를 따로 둔다.
같은 트랜잭션 안에서 넣으므로, 중간에 실패하면 그 실행분은 하나도 안 남는다.
"""
import os

import pandas as pd
import psycopg

DSN = os.getenv("SF_DSN", "postgresql://postgres:pw@localhost:5434/postgres?connect_timeout=5")

DDL = """
CREATE SCHEMA IF NOT EXISTS mart;
CREATE TABLE IF NOT EXISTS mart.rul_runs (
    run_id     bigserial PRIMARY KEY,
    run_at     timestamptz NOT NULL DEFAULT now(),
    dataset    text    NOT NULL,
    model      text    NOT NULL,
    features   text[]  NOT NULL,
    rul_cap    integer,                      -- 학습 정답 상한. 없으면 NULL
    n_test     integer NOT NULL,             -- 평가한 엔진 수
    mae        double precision NOT NULL,    -- 평균 오차(사이클)
    bias       double precision NOT NULL,    -- 치우침. +면 수명을 길게 잡는 쪽
    mae_le30   double precision NOT NULL     -- 실제 남은 수명 30 이하(고장 임박) 엔진만의 평균 오차
);
CREATE TABLE IF NOT EXISTS mart.rul_predictions (
    run_id        bigint  NOT NULL REFERENCES mart.rul_runs (run_id),
    unit          integer NOT NULL,
    cycle         integer NOT NULL,          -- 예측한 시점(그 엔진 기록이 끊긴 사이클)
    actual_rul    integer NOT NULL,
    predicted_rul double precision NOT NULL,
    PRIMARY KEY (run_id, unit),
    FOREIGN KEY (unit, cycle) REFERENCES raw.cmapss_test (unit, cycle)
);
"""


def save_rul_results(results: list[dict], best_model: str, best_preds: pd.DataFrame,
                     dataset: str = "cmapss_fd001") -> int:
    """results: 모델별 dict(model, features, rul_cap, n_test, mae, bias, mae_le30)
    best_preds: 최종 모델 예측. 컬럼 unit, cycle, actual_rul, predicted_rul
    반환값: 최종 모델의 run_id"""
    best_run_id = None
    with psycopg.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute(DDL)
        for r in results:
            cur.execute(
                """INSERT INTO mart.rul_runs (dataset, model, features, rul_cap, n_test, mae, bias, mae_le30)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING run_id""",
                (dataset, r["model"], r["features"], r["rul_cap"], r["n_test"], r["mae"], r["bias"], r["mae_le30"]),
            )
            run_id = cur.fetchone()[0]
            if r["model"] == best_model:
                best_run_id = run_id
        if best_run_id is None:
            raise ValueError(f"최종 모델 이름이 results에 없다: {best_model}")
        with cur.copy("COPY mart.rul_predictions (run_id, unit, cycle, actual_rul, predicted_rul) FROM STDIN") as cp:
            for row in best_preds.itertuples(index=False):
                cp.write_row((best_run_id, int(row.unit), int(row.cycle), int(row.actual_rul), float(row.predicted_rul)))
    return best_run_id
