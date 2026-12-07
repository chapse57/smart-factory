"""3~5단계: 학습용/평가용으로 나누고, 모델을 학습하고, 평가한다."""
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest, RandomForestClassifier


from features import load_raw, make_features

df = load_raw()
X, y = make_features(df)

# ── 3단계: 학습용 / 평가용 나누기 ──────────────────────────
# 왜: 학습에 쓴 데이터로 점수를 재면 외운 문제로 시험 보는 셈이라, 2할(2,000줄)을 떼어 놓는다.
# test_size=0.2   : 8,000줄 학습 / 2,000줄 평가. 평가용에 고장이 68개쯤 들어가서 점수가 덜 출렁인다.
# stratify=y      : 고장이 3.4%뿐이라 그냥 나누면 평가용 고장 수가 운에 따라 바뀐다. 양쪽 비율을 똑같이 맞춘다.
# random_state=42 : 매번 같은 줄이 평가용으로 가게 고정한다. 그래야 모델끼리 같은 시험지로 비교된다.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("학습/평가 줄 수:", X_train.shape, X_test.shape)
print("고장 수 (학습, 평가):", y_train.sum(), y_test.sum())
print("고장 비율 (학습, 평가):", round(y_train.mean(), 4), round(y_test.mean(), 4))

# 참고 실험: stratify 없이 나누면 평가용 고장 수가 얼마나 흔들리는지
print("\n[stratify 없이 random_state만 바꿔 본 평가용 고장 수]")
for seed in [1, 2, 3, 4, 5]:
    _, _, _, yt = train_test_split(X, y, test_size=0.2, random_state=seed)
    print(f"  random_state={seed}: {yt.sum()}개")


# ── 4단계: 모델 학습 (로지스틱 회귀 vs 랜덤 포레스트) ──────────────────────────
# 같은 모델을 세 가지로 돌려서, 뭘 바꿨을 때 잡은 고장 수가 어떻게 변하는지 비교한다.
#   A. 그대로          : 컬럼 크기가 제각각(temp_diff ~10, power ~60,000)이라 가중치를 제대로 못 찾음
#   B. 표준화          : 모든 컬럼을 평균 0, 표준편차 1로 맞춤
#   C. 표준화 + 불균형 : 고장(3.4%)을 놓치면 더 크게 벌줌 (class_weight="balanced")
#   D. 랜덤 포레스트   : "온도차 < 8.6 그리고 회전수 < 1380" 같은 조건 조합 나무를 여러 개 만들어 다수결.
#                        나무는 크기 비교만 하니까 표준화가 필요 없다. random_state로 나무 만드는 무작위를 고정.
models = {
    "A. 그대로": LogisticRegression(),
    "B. 표준화": make_pipeline(StandardScaler(), LogisticRegression()),
    "C. 표준화 + 불균형 처리": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced")),
    "D. 랜덤 포레스트": RandomForestClassifier(random_state=42),
}

print("\n[모델 비교] 평가용 고장 68개 중 잡은 수 / 고장이라고 찍은 총 수")
for name, model in models.items():
    model.fit(X_train, y_train)            # 학습: 8000줄로 가중치 찾기
    pred = model.predict(X_test)           # 예측: 평가용 2000줄에 0/1 찍기
    caught = pred[y_test == 1].sum()       # 실제 고장 중 고장이라고 맞힌 수
    flagged = pred.sum()                   # 고장이라고 찍은 총 수 (헛알람 포함)
    print(f"  {name}: 잡은 고장 {caught} / 68, 고장이라고 찍은 수 {flagged}")


# ── 4단계 E: 이상 탐지 (Isolation Forest) ──────────────────────────
# 정답(y)을 아예 안 보고, "다른 줄들과 유독 다른 줄"을 이상으로 찍는다.
# 고장 기록(라벨)이 없는 공장이라면 이 방식밖에 못 쓴다. 그때 얼마나 잡을 수 있는지 본다.
# A~D와 다른 점 세 가지:
#   1. fit에 y_train을 안 넣는다 (X만 보고 학습)
#   2. predict 결과가 -1(이상) / 1(정상)이라, 1(고장) / 0(정상)으로 바꿔야 A~D와 비교된다
#   3. contamination = 전체 중 몇 %를 이상으로 찍을지 미리 정해야 한다.
#      여기선 고장 비율 3.4%를 넣었는데, 라벨 없는 공장이면 사실 이 숫자도 모른다.
iso = IsolationForest(contamination=0.034, random_state=42)
iso.fit(X_train)                                    # y 없이 학습
pred = (iso.predict(X_test) == -1).astype(int)      # -1(이상) -> 1, 1(정상) -> 0
caught = pred[y_test == 1].sum()
flagged = pred.sum()
print(f"  E. 이상 탐지 (정답 안 봄): 잡은 고장 {caught} / 68, 고장이라고 찍은 수 {flagged}")
