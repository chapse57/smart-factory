"""시계열 3단계: 센서값으로 남은 수명(rul)을 맞히는 모델을 학습하고 평가한다.

  학습: train 엔진 100대의 모든 줄 (20,631줄). 정답 = rul
  평가: test 엔진 100대가 끊긴 시점의 한 줄씩 (100줄). 정답 = raw.cmapss_rul
  저장: 모델별 성적 → mart.rul_runs, 최종 모델(D)의 예측 → mart.rul_predictions
"""
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

from features_cmapss import (AVG_FEATURES, DEV_FEATURES, FEATURES, add_flow, add_rul, last_rows,
                             load_test, load_test_last, load_test_rul, load_train)
from store_cmapss import save_rul_results

train = add_rul(load_train())
test = load_test_last()

X_train, y_train = train[FEATURES], train["rul"]
X_test, y_test = test[FEATURES], test["rul"]
print("학습", X_train.shape, "평가", X_test.shape)

results = []     # 모델별 성적. 끝에서 mart.rul_runs에 저장한다


def report(name, pred, features=(), cap=None):
    """예측 100개를 정답과 비교해서 평균 오차와 구간별 표를 찍고, 성적을 results에 담는다."""
    res = pd.DataFrame({"unit": test["unit"], "정답": y_test, "예측": pred})
    res["오차"] = res["예측"] - res["정답"]          # +면 실제보다 수명을 길게 잡은 것
    res["구간"] = pd.cut(res["정답"], [0, 30, 60, 100, 200], labels=["0~30", "31~60", "61~100", "101~"])
    mae = mean_absolute_error(y_test, pred)
    print(f"\n[{name}] 평균 오차 = {mae:.1f} 사이클")
    print(res.groupby("구간", observed=True)["오차"]
             .agg(엔진수="size", 평균오차=lambda e: e.abs().mean(), 치우침="mean").round(1))
    results.append({
        "model": name, "features": list(features), "rul_cap": cap, "n_test": len(res),
        "mae": float(mae), "bias": float(res["오차"].mean()),
        "mae_le30": float(res.loc[res["정답"] <= 30, "오차"].abs().mean()),
    })


# 찍기 기준: 100대 전부 같은 숫자(학습 데이터 평균)로 답하기
report(f"찍기: 전부 {y_train.mean():.0f}사이클", [y_train.mean()] * len(y_test))

# A. 랜덤 포레스트, 정답 그대로
model = RandomForestRegressor(random_state=42)   # 빈 모델 꺼내기 (아직 아무것도 모름)
model.fit(X_train, y_train)                      # 학습: 20,631줄의 센서값과 정답 rul을 보여 줌
report("A. 랜덤 포레스트", model.predict(X_test), FEATURES)   # 예측: test 엔진 100대의 남은 수명

# B. 정답에 상한 두기: 남은 수명이 상한보다 크면 "그냥 멀쩡함"으로 치고 같은 숫자로 가르친다.
#    새것일 때와 중간일 때는 센서값이 거의 같아서, 191과 96을 구분하라고 시키면 모델이 헤맨다.
#    학습 정답에만 상한을 건다. 평가(y_test)는 원래 정답 그대로.
for cap in (150, 125, 100):
    model_b = RandomForestRegressor(random_state=42)
    model_b.fit(X_train, y_train.clip(upper=cap))
    report(f"B. 상한 {cap}", model_b.predict(X_test), FEATURES, cap)

# ---- 여기부터 시계열: 한 줄이 아니라 그 엔진의 지난 기록을 본다 ----
CAP = 125        # 정답 상한. 상한 100·125·150 비교(B)에서 고른 값
WINDOW = 10      # 최근 몇 사이클을 평균 낼지

train_f = add_flow(train, WINDOW)                                    # 학습 20,631줄에 흐름 칸 붙이기
test_f = last_rows(add_flow(load_test(), WINDOW), load_test_rul())   # test는 전체 기록으로 흐름을 만든 뒤 끊긴 시점 한 줄만

# C. 최근 평균만 추가
cols_c = FEATURES + AVG_FEATURES
model_c = RandomForestRegressor(random_state=42)
model_c.fit(train_f[cols_c], train_f["rul"].clip(upper=CAP))
report(f"C. 상한 {CAP} + 최근 {WINDOW}사이클 평균", model_c.predict(test_f[cols_c]), cols_c, CAP)

# D. 최근 평균 + 출발점 대비 변화량 (최종)
cols_d = FEATURES + AVG_FEATURES + DEV_FEATURES
model_d = RandomForestRegressor(random_state=42)
model_d.fit(train_f[cols_d], train_f["rul"].clip(upper=CAP))
pred_d = model_d.predict(test_f[cols_d])
BEST = f"D. 상한 {CAP} + 최근 평균 + 출발점 대비 변화량"
report(BEST, pred_d, cols_d, CAP)

# ---- 결과 저장 ----
best_preds = pd.DataFrame({
    "unit": test_f["unit"], "cycle": test_f["cycle"],
    "actual_rul": test_f["rul"], "predicted_rul": pred_d,
})
run_id = save_rul_results(results, BEST, best_preds)
print(f"\n저장 완료: mart.rul_runs {len(results)}줄, mart.rul_predictions {len(best_preds)}줄 (run_id={run_id})")
