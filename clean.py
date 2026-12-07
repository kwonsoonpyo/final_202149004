"""clean.py - 따릉이_C.csv 원본을 읽어 고친 데이터를 data/clean.csv 로 저장한다.

[입력]  raw/따릉이_C.csv (22학번 이하 그룹 파일). 열: 날짜, 요일, 대여소번호, 대여소유형,
        거치대수, 기온, 강수량, 풍속, 담당자연락처, 대여건수, 대여수준
[출력]  1. data/clean.csv  (UTF-8 BOM, 엑셀에서 한글이 깨지지 않게)
        2. 단계마다 몇 줄을 어떻게 고쳤는지 화면에 출력하고 results/clean_log.txt 에도 저장한다
[하면 안 되는 일]
        - raw/ 의 원본을 고치거나 지우지 않는다(읽기만 한다)
        - 결측값을 평균·중앙값으로 채우지 않는다. 채우는 값은 훈련 데이터로만 정해야 하므로
          train.py 의 파이프라인(SimpleImputer)이 맡는다
        - 인터넷에 접속하지 않는다
[실패 시 동작]
        - 원본 파일이 없거나 필요한 열이 빠져 있으면 이유를 출력하고 종료 코드 1로 멈춘다
        - 요일 표기를 알 수 없는 값이 나오면 멈추지 않고 날짜로 다시 계산한다
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw" / "따릉이_C.csv"
OUT = ROOT / "data" / "clean.csv"
LOG = ROOT / "results" / "clean_log.txt"

REQUIRED = ["날짜", "요일", "대여소번호", "대여소유형", "거치대수", "기온",
            "강수량", "풍속", "담당자연락처", "대여건수", "대여수준"]
WEEKDAYS = ["월", "화", "수", "목", "금", "토", "일"]
ENGLISH = {"Mon": "월", "Tue": "화", "Wed": "수", "Thu": "목", "Fri": "금", "Sat": "토", "Sun": "일"}
MISSING_CODE = -99.0      # 기온 열에서 "측정 못 함"을 뜻하는 값
LABEL_THRESHOLD = 35      # 대여건수 >= 35 이면 "많음". 아래 7단계에서 데이터로 확인한다

lines: list[str] = []


def say(text: str = "") -> None:
    """화면과 로그 파일에 같은 내용을 남긴다."""
    print(text)
    lines.append(text)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if not RAW.exists():
        print(f"[오류] 원본이 없습니다: {RAW}\n강의 저장소에서 따릉이_C.csv 를 받아 raw/ 에 넣으세요.")
        return 1

    df = pd.read_csv(RAW, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    missing_cols = [c for c in REQUIRED if c not in df.columns]
    if missing_cols:
        print(f"[오류] 필요한 열이 없습니다: {missing_cols}")
        return 1
    df = df.apply(lambda s: s.str.strip())
    n_raw = len(df)
    say(f"원본: {RAW.relative_to(ROOT).as_posix()}  {n_raw}줄 x {df.shape[1]}열")
    say("")

    # 1. 개인정보 열 삭제 ------------------------------------------------------------
    n = (df["담당자연락처"] != "").sum()
    df = df.drop(columns=["담당자연락처"])
    say(f"[1] 담당자연락처: 휴대폰 번호 형태의 개인정보 {n}줄 -> 열 삭제 (예측에 쓸 이유가 없음)")

    # 2. 요일 표기 통일 ------------------------------------------------------------
    date = pd.to_datetime(df["날짜"], format="%Y-%m-%d", errors="coerce")
    if date.isna().any():
        say(f"    날짜를 읽을 수 없는 {date.isna().sum()}줄 삭제")
        df, date = df[date.notna()], date[date.notna()]
    day = df["요일"].replace(ENGLISH).str.replace("요일", "", regex=False)
    changed = (day != df["요일"]).sum()
    from_date = date.dt.weekday.map(dict(enumerate(WEEKDAYS)))
    wrong = (day != from_date).sum()      # 알 수 없는 표기이거나 날짜와 안 맞는 요일
    df["요일"] = from_date
    say(f"[2] 요일: 'Mon'·'월요일' 같은 다른 표기 {changed}줄 -> '월'~'일' 한 글자로 통일. "
        f"통일 후 날짜와 안 맞는 요일 {wrong}줄(날짜로 다시 계산)")

    # 3. 기온 단위 문자 제거 --------------------------------------------------------
    has_unit = df["기온"].str.endswith("도")
    df["기온"] = df["기온"].str.replace("도", "", regex=False)
    say(f"[3] 기온: 숫자 뒤에 '도'가 붙어 문자로 읽히는 값 {has_unit.sum()}줄 -> '도' 제거 후 숫자로 변환")
    for col in ["거치대수", "기온", "강수량", "풍속", "대여건수"]:
        df[col] = pd.to_numeric(df[col].replace("", np.nan), errors="coerce")

    # 4. 기온 결측 코드 -99 ---------------------------------------------------------
    n = (df["기온"] == MISSING_CODE).sum()
    df.loc[df["기온"] == MISSING_CODE, "기온"] = np.nan
    say(f"[4] 기온: 있을 수 없는 값 -99.0 {n}줄 -> 결측(NaN)으로 바꿈. 값은 train.py 에서 훈련 데이터 중앙값으로 채움")

    # 5. 강수량 빈칸 ---------------------------------------------------------------
    say(f"[5] 강수량: 빈칸 {df['강수량'].isna().sum()}줄 -> 결측(NaN)으로 둠. 값은 train.py 에서 훈련 데이터 중앙값으로 채움")

    # 6. 거치대수 음수 --------------------------------------------------------------
    neg = df["거치대수"] < 0
    df.loc[neg, "거치대수"] = df.loc[neg, "거치대수"].abs()
    per_station = df.groupby("대여소번호")["거치대수"].nunique()
    say(f"[6] 거치대수: 음수 {neg.sum()}줄 -> 절댓값으로 바꿈. "
        f"바꾼 뒤 대여소마다 거치대수가 하나뿐인지 확인: 값이 둘 이상인 대여소 {(per_station > 1).sum()}곳")

    # 7. 완전히 같은 중복 줄 ---------------------------------------------------------
    n = df.duplicated().sum()
    df = df.drop_duplicates()
    say(f"[7] 중복: 모든 열이 같은 줄 {n}줄 -> 하나만 남기고 삭제 (1~6단계로 표기를 맞춘 뒤 비교)")

    # 8. 같은 대여소·같은 날짜인데 값이 다른 줄 ------------------------------------------
    key = ["날짜", "대여소번호"]
    conflict = df.duplicated(key, keep=False)
    groups = df[conflict].groupby(key).ngroups
    df = df[~conflict]
    say(f"[8] 충돌: 같은 대여소·같은 날짜인데 기온·대여건수 등이 다른 줄 {conflict.sum()}줄({groups}쌍) "
        f"-> 어느 쪽이 맞는지 알 수 없어 모두 삭제")

    # 9. 대여건수와 맞지 않는 정답 ------------------------------------------------------
    is_many = df["대여수준"] == "많음"
    scan = {t: int(((df["대여건수"] >= t) != is_many).sum()) for t in range(30, 41)}
    say("[9] 정답 모순: 대여건수 기준값별로 '많음/적음'과 어긋나는 줄 수 = "
        + ", ".join(f"{t}건:{v}" for t, v in scan.items()))
    bad = (df["대여건수"] >= LABEL_THRESHOLD) != is_many
    say(f"    어긋남이 가장 적은 기준 {LABEL_THRESHOLD}건으로 보면 {bad.sum()}줄이 모순 "
        f"(예: 대여 0건인데 '많음', 71건인데 '적음') -> 정답이 틀렸다고 보고 삭제")
    df = df[~bad]

    # 10. 대여건수 열 (정답 누수) -------------------------------------------------------
    say("[10] 대여건수: 정답(대여수준)을 만든 원래 숫자라 입력에 넣으면 정답을 보고 푸는 셈(누수) "
        "-> clean.csv 에는 틀린 사례 해석용으로 남기되 train.py 의 입력 열에서 뺌")

    # 범위 점검 ------------------------------------------------------------------
    say("")
    say("정제 후 숫자 열 범위 (결측 제외):")
    for col in ["거치대수", "기온", "강수량", "풍속", "대여건수"]:
        s = df[col]
        say(f"  {col:5s} 최소 {s.min():6.1f}  최대 {s.max():6.1f}  결측 {s.isna().sum()}줄")
    say("대여소유형별 줄 수: " + ", ".join(f"{k} {v}" for k, v in df["대여소유형"].value_counts().items()))
    say("대여수준 비율: " + ", ".join(f"{k} {v}줄({v / len(df):.1%})"
                                    for k, v in df["대여수준"].value_counts().items()))

    df = df.sort_values(["날짜", "대여소번호"]).reset_index(drop=True)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    say("")
    say(f"저장: {OUT.relative_to(ROOT).as_posix()}  {len(df)}줄 x {df.shape[1]}열 (원본 대비 {len(df) - n_raw:+d}줄)")

    LOG.parent.mkdir(exist_ok=True)
    LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
