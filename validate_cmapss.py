"""시계열 4단계: 정답 상한을 test가 아니라 '검증용 엔진'으로 고른다.

train_cmapss.py에서는 상한 125를 test 엔진 100대의 점수를 보고 골랐다. 그러면 test가 시험지이자 채점표가 돼서
11.0이 실제보다 좋게 나왔을 수 있다. (SECOM에서 "버릴 센서는 학습 데이터만 보고 정한다"와 같은 이유)

순서
  1. train 엔진 100대 중 20대를 검증용으로 떼어 둔다 (줄 단위가 아니라 엔진 단위)
  2. 나머지 80대로 학습하고, 검증용 엔진으로 상한 100/125/150을 비교한다
  3. 고른 상한으로 train 100대 전체를 다시 학습하고 test는 딱 한 번만 본다
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

from features_cmapss import (AVG_FEATURES, DEV_FEATURES, FEATURES, add_flow, add_rul, last_rows,
                             load_test, load_test_rul, load_train)

COLS = FEATURES + AVG_FEATURES + DEV_FEATURES      # 최종 모델 D와 같은 칸 52개
train = add_flow(add_rul(load_train()), 10)         # 20,631줄, 엔진 100대, 흐름 칸까지 붙인 상태


def val_score(model, val):
    """검증용 엔진으로 채점. 실제 남은 수명 150 이하인 줄만 본다.
    test 정답이 7~145라서, 검증도 비슷한 범위에서 봐야 test와 같은 시험이 된다."""
    v = val[val["rul"] <= 150]
    pred = model.predict(v[COLS])
    near = v["rul"] <= 30
    return mean_absolute_error(v["rul"], pred), mean_absolute_error(v.loc[near, "rul"], pred[near.values])


# 1. train을 학습용(fit)과 검증용(val)으로 나누기 (엔진 단위)
units = train["unit"].unique()                                  # 엔진 번호 100개
val_units = np.random.RandomState(42).choice(units, 20, replace=False)   # 그중 20개를 무작위로 (42 = 매번 같은 20개)

val = train[train["unit"].isin(val_units)]       # 검증용: 그 20대의 모든 줄
fit = train[~train["unit"].isin(val_units)]      # 학습용: 나머지 80대의 모든 줄 (~ = 반대)
print("학습", fit["unit"].nunique(), "대", len(fit), "줄 / 검증", val["unit"].nunique(), "대", len(val), "줄")

# 2. 상한 100, 125, 150 각각: 80대로 학습하고 검증 20대로 채점 (전체, 고장 임박 0~30 구간)
for j in [100,125,150]:
    m = RandomForestRegressor(random_state=42)
    m.fit(fit[COLS], fit["rul"].clip(upper=j))
    a, b = val_score(m, val)
    print("상한", j, "전체", round(a, 1), "고장임박", round(b, 1))


# 3. 검증에서 고른 상한 125로 train 전체(100대)를 다시 학습하고, test는 이때 한 번만 채점
#    (고장 임박 구간은 셋 다 4.0~4.1로 같아서, 전체 오차가 가장 낮은 125를 골랐다)
m = RandomForestRegressor(random_state=42)
m.fit(train[COLS], train["rul"].clip(upper=125))
test = last_rows(add_flow(load_test(), 10), load_test_rul())
score = mean_absolute_error(test["rul"], m.predict(test[COLS]))
print("test 평균 오차", round(score, 1))
