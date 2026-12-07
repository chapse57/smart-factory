"""SECOM 3~5단계: AI4I(train.py)와 같은 모델 A~E를 실측 반도체 데이터에 돌려 비교한다.
정제·나누기는 clean_secom.py에서 이미 했다(학습 1,253 / 시험 314, 센서 약 450개)."""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

from clean_secom import load_secom_split
from store import save_results

# ── 2~3단계: 정제 + 학습/시험 나누기 (clean_secom.py) ──────────────────────────
X_train, X_test, y_train, y_test = load_secom_split()
n_fail = int(y_test.sum())                 # 시험 불량 수 (AI4I는 68, 여기는 약 21)
fail_rate = y_train.mean()                 # 학습 불량 비율 (약 6.6%)
print(f"학습 불량 비율: {fail_rate:.4f}")


# ── 4단계: 모델 학습 A~D (AI4I와 똑같은 설정) ──────────────────────────
models = {
    "A. 그대로": LogisticRegression(),
    "B. 표준화": make_pipeline(StandardScaler(), LogisticRegression()),
    "C. 표준화 + 불균형 처리": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced")),
    "D. 랜덤 포레스트": RandomForestClassifier(random_state=42),
}

results = []

print(f"\n[모델 비교] 시험 불량 {n_fail}개 중 잡은 수 / 불량이라고 찍은 총 수")
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    caught = pred[y_test == 1].sum()
    flagged = pred.sum()
    print(f"  {name}: 잡은 불량 {caught} / {n_fail}, 불량이라고 찍은 수 {flagged}")
    results.append({"model": name, "n_test": len(y_test), "failures": n_fail,
                    "caught": int(caught), "flagged": int(flagged)})


# ── 4단계 E: 이상 탐지 (정답 안 봄) ──────────────────────────
# contamination은 SECOM 학습 불량 비율을 넣는다 (AI4I 때는 0.034였다)
iso = IsolationForest(contamination=fail_rate, random_state=42)
iso.fit(X_train)
pred = (iso.predict(X_test) == -1).astype(int)
caught = pred[y_test == 1].sum()
flagged = pred.sum()
print(f"  E. 이상 탐지 (정답 안 봄): 잡은 불량 {caught} / {n_fail}, 불량이라고 찍은 수 {flagged}")
results.append({"model": "E. 이상 탐지 (정답 안 봄)", "n_test": len(y_test), "failures": n_fail,
                "caught": int(caught), "flagged": int(flagged)})


# ── 5단계: 평가 (D 랜덤 포레스트를 자세히) ──────────────────────────
best = models["D. 랜덤 포레스트"]
pred = best.predict(X_test)

tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
print("\n[5단계] D 랜덤 포레스트 혼동 행렬")
print(f"  실제 정상 {tn + fp}줄 -> 정상이라고 함 {tn} / 불량이라고 잘못 찍음(헛알람) {fp}")
print(f"  실제 불량 {fn + tp}줄 -> 놓침 {fn} / 잡음 {tp}")
print(classification_report(y_test, pred, target_names=["정상", "불량"], digits=3, zero_division=0))

# AI4I의 "놓친 고장 유형" 대신: SECOM은 불량 유형 컬럼이 없어서, 어떤 센서를 많이 봤는지 본다
imp = pd.Series(best.feature_importances_, index=X_train.columns).sort_values(ascending=False)
print("[D가 많이 본 센서 TOP 10]")
print(imp.head(10).round(4).to_string())


# ── 결과 적재: mart.model_runs(dataset='secom') + mart.secom_predictions ──────────────────────────
best_preds = pd.DataFrame({
    "id": X_test.index.values,                          # raw.secom의 id
    "actual": y_test.values,
    "predicted": pred,
    "prob_failure": best.predict_proba(X_test)[:, 1],
})
run_id = save_results(results, list(X_train.columns), "D. 랜덤 포레스트", best_preds, dataset="secom")
print(f"\n[DB 저장] mart.model_runs {len(results)}줄, mart.secom_predictions {len(best_preds)}줄 (D의 run_id={run_id})")
