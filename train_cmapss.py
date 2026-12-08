"""시계열 3단계: 센서값으로 남은 수명(rul)을 맞히는 모델을 학습하고 평가한다.

  학습: train 엔진 100대의 모든 줄 (20,631줄). 정답 = rul
  평가: test 엔진 100대가 끊긴 시점의 한 줄씩 (100줄). 정답 = raw.cmapss_rul
"""
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

from features_cmapss import FEATURES, add_rul, load_test_last, load_train

train = add_rul(load_train())
test = load_test_last()

X_train, y_train = train[FEATURES], train["rul"]
X_test, y_test = test[FEATURES], test["rul"]
print("학습", X_train.shape, "평가", X_test.shape)


def report(name, pred):
    """예측 100개를 정답과 비교해서 평균 오차와 구간별 표를 찍는다."""
    res = pd.DataFrame({"unit": test["unit"], "정답": y_test, "예측": pred})
    res["오차"] = res["예측"] - res["정답"]          # +면 실제보다 수명을 길게 잡은 것
    res["구간"] = pd.cut(res["정답"], [0, 30, 60, 100, 200], labels=["0~30", "31~60", "61~100", "101~"])
    print(f"\n[{name}] 평균 오차 = {mean_absolute_error(y_test, pred):.1f} 사이클")
    print(res.groupby("구간", observed=True)["오차"]
             .agg(엔진수="size", 평균오차=lambda e: e.abs().mean(), 치우침="mean").round(1))


# 찍기 기준: 100대 전부 같은 숫자(학습 데이터 평균)로 답하기
report(f"찍기: 전부 {y_train.mean():.0f}사이클", [y_train.mean()] * len(y_test))

# A. 랜덤 포레스트, 정답 그대로
model = RandomForestRegressor(random_state=42)   # 빈 모델 꺼내기 (아직 아무것도 모름)
model.fit(X_train, y_train)                      # 학습: 20,631줄의 센서값과 정답 rul을 보여 줌
report("A. 랜덤 포레스트", model.predict(X_test)) # 예측: test 엔진 100대의 남은 수명

# ---- 여기부터 진우 실험 ----

# B. 정답에 상한 두기: 남은 수명이 상한보다 크면 "그냥 멀쩡함"으로 치고 같은 숫자로 가르친다.
#    새것일 때와 중간일 때는 센서값이 거의 같아서, 191과 96을 구분하라고 시키면 모델이 헤맨다.
#    학습 정답에만 상한을 건다. 평가(y_test)는 원래 정답 그대로.
for CAP in (150, 125, 100):
    model_b = RandomForestRegressor(random_state=42)
    model_b.fit(X_train, y_train.clip(upper=CAP))
    report(f"B. 상한 {CAP}", model_b.predict(X_test))
