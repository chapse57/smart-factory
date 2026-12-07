"""결과 적재: 모델 비교 결과와 최종 모델의 예측을 Postgres mart 스키마에 저장한다.

- mart.model_runs  : 실행할 때마다 모델별 성적 한 줄씩 쌓인다(실행 이력).
- mart.predictions : 최종 모델이 평가용 2,000줄 각각에 낸 예측. raw.ai4i의 uid로 원본과 이어진다.
- mart.secom_predictions : SECOM용. raw.secom의 id로 원본과 이어진다.
- model_runs.dataset 으로 어느 데이터(ai4i / secom)의 실행인지 구분한다.
같은 트랜잭션 안에서 넣으므로, 중간에 실패하면 그 실행분은 하나도 안 남는다.
"""
import os

import pandas as pd
import psycopg

DSN = os.getenv("SF_DSN", "postgresql://postgres:pw@localhost:5434/postgres?connect_timeout=5")

DDL = """
CREATE SCHEMA IF NOT EXISTS mart;
CREATE TABLE IF NOT EXISTS mart.model_runs (
    run_id     bigserial PRIMARY KEY,
    run_at     timestamptz NOT NULL DEFAULT now(),
    model      text    NOT NULL,
    features   text[]  NOT NULL,
    n_test     integer NOT NULL,
    failures   integer NOT NULL,
    caught     integer NOT NULL,
    flagged    integer NOT NULL,
    recall     double precision NOT NULL,
    precision  double precision
);
CREATE TABLE IF NOT EXISTS mart.predictions (
    run_id       bigint   NOT NULL REFERENCES mart.model_runs (run_id),
    uid          integer  NOT NULL REFERENCES raw.ai4i (uid),
    actual       smallint NOT NULL,
    predicted    smallint NOT NULL,
    prob_failure double precision,
    PRIMARY KEY (run_id, uid)
);
ALTER TABLE mart.model_runs ADD COLUMN IF NOT EXISTS dataset text NOT NULL DEFAULT 'ai4i';
"""

SECOM_DDL = """
CREATE TABLE IF NOT EXISTS mart.secom_predictions (
    run_id       bigint   NOT NULL REFERENCES mart.model_runs (run_id),
    id           integer  NOT NULL REFERENCES raw.secom (id),
    actual       smallint NOT NULL,
    predicted    smallint NOT NULL,
    prob_failure double precision,
    PRIMARY KEY (run_id, id)
);
"""


def save_results(results: list[dict], features: list[str], best_model: str, best_preds: pd.DataFrame,
                 dataset: str = "ai4i") -> int:
    """results: 모델별 dict(model, n_test, failures, caught, flagged)
    best_preds: 최종 모델 예측. 컬럼 uid(ai4i) 또는 id(secom), actual, predicted, prob_failure
    반환값: 최종 모델의 run_id"""
    best_run_id = None
    with psycopg.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute(DDL)
        if dataset == "secom":
            cur.execute(SECOM_DDL)
        for r in results:
            recall = r["caught"] / r["failures"]
            precision = r["caught"] / r["flagged"] if r["flagged"] else None
            cur.execute(
                """INSERT INTO mart.model_runs
                   (dataset, model, features, n_test, failures, caught, flagged, recall, precision)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING run_id""",
                (dataset, r["model"], features, r["n_test"], r["failures"], r["caught"], r["flagged"], recall, precision),
            )
            run_id = cur.fetchone()[0]
            if r["model"] == best_model:
                best_run_id = run_id

        table, key = ("mart.secom_predictions", "id") if dataset == "secom" else ("mart.predictions", "uid")
        with cur.copy(f"COPY {table} (run_id, {key}, actual, predicted, prob_failure) FROM STDIN") as cp:
            for row in best_preds.itertuples(index=False):
                cp.write_row((best_run_id, int(getattr(row, key)), int(row.actual), int(row.predicted),
                              float(row.prob_failure)))
    return best_run_id
