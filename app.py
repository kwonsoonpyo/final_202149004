"""app.py - 대여소의 하루 조건을 넣으면 그날 대여가 「많음」인지 「적음」인지 보여 주는 Streamlit 앱.

실행:  streamlit run app.py
[입력]  화면에서 받는 값 6개: 요일, 대여소유형, 거치대수, 기온, 강수량, 풍속
[출력]  예측(많음·적음), 「많음」일 확률, 입력값 표, 한계 안내문
[하면 안 되는 일]
        - raw/ 원본이나 data/ 를 읽지 않는다. results/model.joblib 하나만 읽는다(배포 서버에는 raw/ 가 없다)
        - 입력값을 저장하거나 밖으로 보내지 않는다
[실패 시 동작]
        - 모델 파일이 없으면 안내를 띄우고 멈춘다
        - 있을 수 없는 값(거치대 0 이하, 강수량·풍속 음수, 기온 -40 미만·50 초과)은 예측하지 않고 거절한다
        - 훈련 데이터 범위 밖의 값은 예측은 하되 믿기 어렵다고 경고한다
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "results" / "model.joblib"
APP_TITLE = "따릉이 대여소 하루 대여 「많음·적음」 예측"

# README 6절과 같은 내용이다. 한쪽을 고치면 다른 쪽도 고친다.
APP_LIMITS = [
    "서울시 실제 기록이 아니라 규칙으로 만든 가상 데이터 552줄로 배웠다. 실제 대여소에 그대로 쓰면 안 된다.",
    "테스트 정확도는 0.826이다. 100번 중 17번꼴로 틀리며, 실제로 적은 날을 많다고 잘못 말하는 경우(16건)가 반대(8건)보다 많다.",
    "대여 건수를 맞히지 않는다. 「35건 이상이면 많음」이라는 두 칸 중 하나만 고르므로 34건과 36건의 차이를 구별하지 못한다.",
    "대학가 대여소는 한 곳(15줄)뿐이라 대학가 예측은 그 한 곳의 사정을 따라간다. 날짜·계절·행사·공휴일은 입력에 없어 반영하지 못한다.",
    "훈련 데이터 범위 밖의 값(예: 기온 35.4도 초과, 거치대 30개 초과)을 넣으면 근거 없는 추측이 된다.",
]
# 물리적으로 있을 수 없는 값의 기준 (이 범위를 벗어나면 예측을 거절한다)
POSSIBLE = {"거치대수": (1, 200), "기온": (-40.0, 50.0), "강수량": (0.0, 500.0), "풍속": (0.0, 60.0)}
UNITS = {"거치대수": "개", "기온": "도", "강수량": "mm", "풍속": "m/s"}

st.set_page_config(page_title=APP_TITLE, page_icon="🚲")
st.title(APP_TITLE)
st.caption("대여소의 하루 조건 6가지를 넣으면 그날 대여가 「많음」(35건 이상)인지 「적음」인지 분류한다.")


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error("results/model.joblib 이 없습니다. python clean.py, python train.py 를 먼저 실행하세요.")
    st.stop()
bundle = load_bundle()
ranges, cats = bundle["numeric_range"], bundle["categories"]

st.warning("**이 앱의 한계**\n\n" + "\n".join(f"- {line}" for line in APP_LIMITS))

st.subheader("1. 조건 넣기")
c1, c2 = st.columns(2)
day = c1.selectbox("요일", cats["요일"], index=cats["요일"].index("월") if "월" in cats["요일"] else 0)
kind = c2.selectbox("대여소유형", cats["대여소유형"], key="kind")
racks = c1.number_input("거치대 수 (개)", value=20, step=1, key="racks",
                        help=f"배운 범위 {ranges['거치대수'][0]:g}~{ranges['거치대수'][1]:g}개")
temp = c2.number_input("기온 (도)", value=20.0, step=0.5, format="%.1f", key="temp",
                       help=f"배운 범위 {ranges['기온'][0]:g}~{ranges['기온'][1]:g}도")
rain = c1.number_input("강수량 (mm)", value=0.0, step=0.5, format="%.1f", key="rain",
                       help=f"배운 범위 {ranges['강수량'][0]:g}~{ranges['강수량'][1]:g}mm")
wind = c2.number_input("풍속 (m/s)", value=2.5, step=0.1, format="%.1f", key="wind",
                       help=f"배운 범위 {ranges['풍속'][0]:g}~{ranges['풍속'][1]:g}m/s")

values = {"거치대수": racks, "기온": temp, "강수량": rain, "풍속": wind}

# 있을 수 없는 값은 거절한다
impossible = [f"{k} {v:g}{UNITS[k]} (가능한 값 {lo:g}~{hi:g})"
              for k, v in values.items() for lo, hi in [POSSIBLE[k]] if not lo <= v <= hi]
if racks != int(racks):
    impossible.append("거치대 수는 정수여야 한다")
if impossible:
    st.error("있을 수 없는 값이라 예측하지 않는다: " + ", ".join(impossible))
    st.stop()

# 배운 범위 밖의 값은 경고한다
outside = [f"{k} {v:g}{UNITS[k]} (배운 범위 {lo:g}~{hi:g})"
           for k, v in values.items() for lo, hi in [ranges[k]] if not lo <= v <= hi]
if outside:
    st.warning("훈련 데이터에 없던 범위라 아래 예측은 믿기 어렵다: " + ", ".join(outside))
n_kind = bundle["type_counts"].get(kind, 0)
if n_kind < 30:
    st.warning(f"「{kind}」 대여소는 훈련 데이터에 {n_kind}줄뿐이라 예측이 불안정하다.")

row = pd.DataFrame([{"요일": day, "대여소유형": kind, **values}])[bundle["features"]]
model = bundle["model"]
p_many = float(model.predict_proba(row)[0][list(model.classes_).index("많음")])
label = "많음" if p_many >= 0.5 else "적음"

st.subheader("2. 예측 결과")
m1, m2 = st.columns(2)
m1.metric("예측", f"대여 {label}")
m2.metric("「많음」일 확률", f"{p_many:.0%}")
if 0.35 <= p_many <= 0.65:
    st.info("확률이 50% 근처라 모델도 헷갈리는 조건이다. 결과를 그대로 믿지 말 것.")
st.write("넣은 값")
st.dataframe(row, hide_index=True)
st.caption(f"모델: {bundle['model_name']} · 테스트 정확도 {bundle['test_accuracy']:.3f} · 가상 데이터로 배운 수업용 모델")
