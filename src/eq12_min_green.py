"""EQ12 최소 녹색 정하기 — 규칙 값(보행·차량 정의)이 실제 운영보다 길면 실제 운영에 맞춰 줄인다(계산만, 시뮬레이션 없음).

왜: 사전 등록 6절 2번. 12곳 같은 정의(eq12_rules: max(15, 7 + ceil(횡단 길이 ÷ 1.0 m/s)))로 계산하면
201305·204920 g2·g3(46초, 실제 99%가 더 짧음) 등 몇 곳은 실제 운영보다 길다. 11/19 사용자 결정 "실제 운영에 맞춰 줄이기"(341절 뒤).

정의(12곳 같음, 석천 포함):
  최소 녹색 = min(규칙 값, 실제 운영 19일 그 녹색 길이의 1% 값을 초 단위로 내림)
- 실제 운영 녹색 길이는 eq12_rules.actual_green_runs와 같다(날마다 처음·끝 녹색은 잘렸을 수 있어 뺌).
- 1% 값을 쓰는 이유: 가장 짧은 값(1~14초)은 기록 끊김 같은 예외가 섞여 있다. 다른 규칙(보행 최대 대기·차량 최대 누적 대기)도 99% 값이다.
- 줄이기만 한다(실제가 더 길면 규칙 값 그대로).
- 규칙 파일 rules.json(2단계 결과, EQ12FIXC 설정의 지문)은 바꾸지 않고, 결과를 config/eq12_min_green_v1.json에 따로 쓴다.
  신호 실행(eq12_common.Layout)은 이 파일의 최소 녹색을 쓴다.

사용: .venv/bin/python src/eq12_min_green.py
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import eq12_rules as er  # noqa: E402

RULES = PROJECT / "results/explore/eq12_20261118/safety/rules.json"
OUT = PROJECT / "config/eq12_min_green_v1.json"
QUANTILE_PCT = 1.0


def build(out: Path = OUT) -> dict:
    raw = RULES.read_bytes()
    rules = json.loads(raw)
    dates = rules["dates"]
    rep = {"experiment": "EQ12", "decision": "사전 등록 6절 2번, 11/19 사용자 '실제 운영에 맞춰 줄이기'",
           "rule": f"최소 녹색 = min(규칙 값, 실제 운영 녹색 길이 {QUANTILE_PCT:g}% 값을 초 단위로 내림)",
           "rules_sha256": hashlib.sha256(raw).hexdigest(), "dates": dates, "tls": {}}
    for tls in er.TLS:
        r = rules["tls"][tls]
        greens, per_day = er.greens_and_states(tls, dates)
        if greens != r["greens"]:
            raise ValueError(f"{tls}: 녹색이 rules.json과 다릅니다")
        runs = er.actual_green_runs(per_day, greens)
        rows = []
        for k, run in enumerate(runs):
            d = np.asarray(run["durations"])
            rule = int(r["phase_min_s"][k])
            p = float(np.percentile(d, QUANTILE_PCT))
            final = min(rule, int(math.floor(p)))
            rows.append({"rule_s": rule, "real_p01_s": p, "real_min_s": int(d.min()), "real_n": int(len(d)),
                         "real_below_rule": round(float((d < rule).mean()), 4), "final_s": final})
        rep["tls"][tls] = {"greens": greens, "phase_min_rule_s": [x["rule_s"] for x in rows],
                           "phase_min_s": [x["final_s"] for x in rows], "phases": rows}
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")
    return rep


def main() -> int:
    rep = build()
    for tls, v in rep["tls"].items():
        ch = [f"g{k} {a}→{b}" for k, (a, b) in enumerate(zip(v["phase_min_rule_s"], v["phase_min_s"])) if a != b]
        print(tls, v["phase_min_s"], "줄임:", ", ".join(ch) or "없음")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
