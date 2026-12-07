"""train.py - 정제 데이터로 기준선과 모델 세 개를 비교하고, 앱에 넣을 모델을 저장한다.

[입력]  data/clean.csv (clean.py 가 만든 파일)
        입력 열 6개: 요일, 대여소유형, 거치대수, 기온, 강수량, 풍속 / 정답 열: 대여수준(많음·적음)
[출력]  1. 모델별 훈련·테스트 정확도 표, 앱 모델의 혼동행렬 (화면)
        2. results/train_log.txt       화면 출력 전부
        3. results/wrong_examples.csv  테스트에서 틀린 사례
        4. results/model.joblib        앱이 읽는 모델(파이프라인)과 훈련 데이터 범위
[하면 안 되는 일]
        - 대여건수·날짜·대여소번호를 입력으로 쓰지 않는다(대여건수는 정답 누수, 나머지는 앱에서 받지 않는 값)
        - 훈련·테스트를 나누기 전에 결측 채우기·표준화를 하지 않는다. 전처리는 make_pipeline 안에서
          훈련 데이터로만 맞춘다
        - 테스트 정확도를 보고 모델을 고르지 않는다. 앱 모델은 훈련 데이터 5겹 교차검증으로 고른다
[실패 시 동작]
        - data/clean.csv 가 없거나 필요한 열이 없으면 이유를 출력하고 종료 코드 1로 멈춘다
"""

from __future__ import annotations

import sys
import unicodedata
import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "clean.csv"
RESULTS = ROOT / "results"

RANDOM_STATE = 42
TEST_SIZE = 0.25
NUMERIC = ["거치대수", "기온", "강수량", "풍속"]
CATEGORICAL = ["요일", "대여소유형"]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "대여수준"
LABELS = ["많음", "적음"]

lines: list[str] = []


def say(text: str = "") -> None:
    print(text)
    lines.append(text)


def pad(text: str, width: int, right: bool = False) -> str:
    """한글은 두 칸으로 세어 칸을 맞춘다."""
    gap = width - sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)
    return " " * gap + text if right else text + " " * gap


def preprocess():
    """숫자 열: 훈련 중앙값으로 결측 채우기 + 표준화 / 범주 열: 원-핫 인코딩."""
    return make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        (OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    )


def build_models() -> dict:
    return {
        "기준선(최빈값)": make_pipeline(preprocess(), DummyClassifier(strategy="most_frequent")),
        "로지스틱 회귀": make_pipeline(preprocess(), LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        "결정 트리(깊이 제한 없음)": make_pipeline(preprocess(), DecisionTreeClassifier(random_state=RANDOM_STATE)),
        "신경망(은닉층 16)": make_pipeline(
            preprocess(),
            MLPClassifier(hidden_layer_sizes=(16,), alpha=1.0, max_iter=2000, random_state=RANDOM_STATE),
        ),
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    if not DATA.exists():
        print(f"[오류] {DATA} 가 없습니다. 먼저 python clean.py 를 실행하세요.")
        return 1
    df = pd.read_csv(DATA, encoding="utf-8-sig")
    lost = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if lost:
        print(f"[오류] clean.csv 에 열이 없습니다: {lost}")
        return 1

    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    say(f"데이터: {DATA.relative_to(ROOT).as_posix()}  {len(df)}줄")
    say(f"입력 열: {', '.join(FEATURES)}  (대여건수·날짜·대여소번호는 쓰지 않음)")
    say(f"훈련 {len(X_tr)}줄 / 테스트 {len(X_te)}줄 (층화 분할, random_state={RANDOM_STATE})")
    say("테스트 정답 비율: " + ", ".join(f"{k} {v}줄({v / len(y_te):.1%})" for k, v in y_te.value_counts().items()))
    say("")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows, fitted = [], {}
    for name, model in build_models().items():
        cv_acc = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="accuracy").mean()
        model.fit(X_tr, y_tr)
        tr = accuracy_score(y_tr, model.predict(X_tr))
        te = accuracy_score(y_te, model.predict(X_te))
        rows.append((name, tr, cv_acc, te, tr - te))
        fitted[name] = model

    say("표 1. 기준선과 모델의 정확도")
    say(pad("모델", 28) + pad("훈련", 8, True) + pad("교차검증(훈련5겹)", 20, True)
        + pad("테스트", 9, True) + pad("훈련-테스트", 13, True))
    for name, tr, cv_acc, te, gap in rows:
        say(pad(name, 28) + f"{tr:>8.3f}{cv_acc:>20.3f}{te:>9.3f}{gap:>+13.3f}")
    say("")

    best_name, _, best_cv, best_te, _ = max(rows[1:], key=lambda r: r[2])
    best = fitted[best_name]
    say(f"앱에 넣을 모델: {best_name} (기준선을 뺀 모델 중 교차검증 정확도 {best_cv:.3f}로 가장 높음. "
        f"테스트 {best_te:.3f}는 고른 뒤 한 번만 확인)")
    say("")

    pred = best.predict(X_te)
    cm = confusion_matrix(y_te, pred, labels=LABELS)
    say(f"표 2. 혼동행렬 ({best_name}, 테스트 {len(y_te)}줄)")
    say(pad("", 12) + pad("예측 많음", 11, True) + pad("예측 적음", 11, True))
    for lab, row in zip(LABELS, cm):
        say(pad("정답 " + lab, 12) + f"{row[0]:>11d}{row[1]:>11d}")
    say("")
    say(classification_report(y_te, pred, labels=LABELS, digits=3, zero_division=0))

    # 틀린 사례 저장 --------------------------------------------------------------
    proba = best.predict_proba(X_te)[:, list(best.classes_).index("많음")]
    test = df.loc[X_te.index].copy()
    test["예측"] = pred
    test["많음_확률"] = proba.round(3)
    wrong = test[test["예측"] != test[TARGET]]
    wrong = wrong.assign(확신도=(wrong["많음_확률"] - 0.5).abs()).sort_values("확신도", ascending=False)
    cols = ["날짜", "대여소번호"] + FEATURES + ["대여건수", TARGET, "예측", "많음_확률"]
    RESULTS.mkdir(exist_ok=True)
    wrong[cols].to_csv(RESULTS / "wrong_examples.csv", index=False, encoding="utf-8-sig")
    say(f"틀린 사례 {len(wrong)}줄 -> results/wrong_examples.csv (모델이 확신한 순서, 위 5줄):")
    say(wrong[cols].head(5).to_string(index=False))
    say("")

    # 앱이 쓸 모델과 범위 저장 ------------------------------------------------------
    bundle = {
        "model": best,
        "model_name": best_name,
        "features": FEATURES,
        "numeric_range": {c: (float(X_tr[c].min()), float(X_tr[c].max())) for c in NUMERIC},
        "categories": {c: sorted(X_tr[c].dropna().unique().tolist()) for c in CATEGORICAL},
        "type_counts": X_tr["대여소유형"].value_counts().to_dict(),
        "test_accuracy": round(best_te, 3),
    }
    joblib.dump(bundle, RESULTS / "model.joblib")
    say("훈련 데이터 숫자 범위(앱의 범위 밖 경고 기준): "
        + ", ".join(f"{c} {lo:g}~{hi:g}" for c, (lo, hi) in bundle["numeric_range"].items()))
    say("저장: results/model.joblib, results/wrong_examples.csv, results/train_log.txt")

    (RESULTS / "train_log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
