"""check.py - 제출 전 점검 (14장 표 14.2의 검사 여덟 개).

실행:  python check.py               화면에만 출력
       python check.py check_final.txt   같은 내용을 파일에도 저장
[입력]  이 폴더의 README.md, AI_LOG.md, data/clean.csv, results/, 모든 .py 파일
[출력]  검사마다 한 줄에 PASS 또는 FAIL과 이유, 마지막 줄에 「FAIL n개」
[하면 안 되는 일]
        - 파일을 고치거나 지우지 않는다(읽기만 한다. 결과 파일 저장만 예외)
        - 파이썬 파일을 실행하지 않는다(ast.parse 로 문법만 본다)
        - 인터넷에 접속하지 않는다
[실패 시 동작]
        - 검사할 파일이 없거나 읽다가 오류가 나면 그 검사를 FAIL로 적고 다음 검사를 계속한다
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
SKIP_DIRS = {".venv", "venv", "raw", "__pycache__", ".git"}
# 채우지 않은 칸을 뜻하는 표시
BLANKS = ["(아직 쓰지 않음)", "TODO", "[입력]", "[출력]", "____", "(작성)", "(빈칸)"]
SECRET = re.compile(r"(api[_-]?key|secret|token|password)\s*[=:]\s*['\"][^'\"\s]{8,}['\"]", re.IGNORECASE)
PHONE = re.compile(r"01[016789]-?\d{3,4}-?\d{4}")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PRIVATE_COLS = ["이름", "성명", "학번", "연락처", "전화", "휴대폰", "주소", "이메일", "email", "phone", "name"]


def project_files(*suffixes: str) -> list[Path]:
    return sorted(p for p in ROOT.rglob("*")
                  if p.is_file() and p.suffix in suffixes
                  and not SKIP_DIRS.intersection(p.relative_to(ROOT).parts))


def blanks_in(text: str) -> list[str]:
    return [b for b in BLANKS if b in text]


def check_readme() -> tuple[bool, str]:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    has_problem = any("넣으면" in line for line in text.splitlines())
    left = blanks_in(text)
    return has_problem and not left, f"「넣으면」 문장 {'있음' if has_problem else '없음'}, 빈칸 표시 {left or '없음'}"


def check_data() -> tuple[bool, str]:
    n = len(pd.read_csv(ROOT / "data" / "clean.csv", encoding="utf-8-sig"))
    return n >= 100, f"data/clean.csv {n}줄"


def check_syntax() -> tuple[bool, str]:
    bad = []
    files = project_files(".py")
    for p in files:
        try:
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        except SyntaxError as e:
            bad.append(f"{p.name}:{e.lineno}")
    return not bad, f".py {len(files)}개 검사, 문법 오류 {bad or '없음'}"


def check_evidence() -> tuple[bool, str]:
    log = (ROOT / "results" / "train_log.txt").stat().st_mtime
    older = [n for n in ["train.py", "clean.py", "data/clean.csv"] if (ROOT / n).stat().st_mtime > log]
    return not older, f"train_log.txt 보다 나중에 바뀐 파일 {older or '없음'}"


def check_wrong() -> tuple[bool, str]:
    p = ROOT / "results" / "wrong_examples.csv"
    n = len(pd.read_csv(p, encoding="utf-8-sig")) if p.exists() else 0
    return p.exists(), f"results/wrong_examples.csv {'있음, ' + str(n) + '줄' if p.exists() else '없음'}"


def check_secret() -> tuple[bool, str]:
    hits = []
    for p in project_files(".py", ".md", ".txt", ".toml", ".env", ".json", ".yaml", ".yml"):
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if SECRET.search(line):
                hits.append(f"{p.relative_to(ROOT).as_posix()}:{i}")
    return not hits, f"비밀키 형태의 줄 {hits or '없음'}"


def check_privacy() -> tuple[bool, str]:
    df = pd.read_csv(ROOT / "data" / "clean.csv", encoding="utf-8-sig", dtype=str)
    cols = [c for c in df.columns if any(w in c.lower() for w in PRIVATE_COLS)]
    text = df.fillna("").astype(str)
    phone = int(text.apply(lambda s: s.str.contains(PHONE)).to_numpy().sum())
    email = int(text.apply(lambda s: s.str.contains(EMAIL)).to_numpy().sum())
    return not cols and phone == 0 and email == 0, \
        f"개인정보 열 {cols or '없음'}, 휴대폰 번호 형태 {phone}칸, 이메일 형태 {email}칸"


def check_ai_log() -> tuple[bool, str]:
    left = blanks_in((ROOT / "AI_LOG.md").read_text(encoding="utf-8"))
    return not left, f"AI_LOG.md 빈칸 표시 {left or '없음'}"


CHECKS = [
    ("1 README", check_readme),
    ("2 데이터", check_data),
    ("3 코드 문법", check_syntax),
    ("4 실행 증거", check_evidence),
    ("5 틀린 사례", check_wrong),
    ("6 비밀키", check_secret),
    ("7 개인정보", check_privacy),
    ("8 AI 기록", check_ai_log),
]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    out, fails = [], 0
    for name, func in CHECKS:
        try:
            ok, detail = func()
        except Exception as e:          # 파일이 없거나 읽기 오류 -> FAIL 로 적고 계속
            ok, detail = False, f"{type(e).__name__}: {e}"
        fails += not ok
        out.append(f"{'PASS' if ok else 'FAIL'}  검사 {name}: {detail}")
    out.append(f"FAIL {fails}개")
    print("\n".join(out))
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text("\n".join(out) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
