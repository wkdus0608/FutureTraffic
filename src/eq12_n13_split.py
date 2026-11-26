"""EQ12N13 V2 사후 나눔(373절): 고정신호끼리 막혔던 조각과 아닌 조각을 나눠 C·H·고정을 짝 비교한다.

사전 등록 판정이 아니다(결과를 본 뒤 정한 나눔). 나눔 규칙 두 가지를 함께 본다.
- gap10: 15곳 고정 도로망 − 12곳 고정 도로망 ≤ 10초인 조각 = '안 막힘'.
- noins0: 15곳 고정 판에서 지도에 못 들어온 차가 0대인 조각 = '안 막힘'.
신경망 판(H·C)은 나눔에 쓰지 않는다.

    .venv/bin/python src/eq12_n13_split.py --n13 <eq12_n13v2/runs> --fixc <eq12_fixc/runs> --out <json>
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import statistics as st
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eq12_imit as im  # noqa: E402

NEW = ["204817", "203037", "cluster_634204_634264"]
SEEDS = ("42", "43", "44")


def load(n13: Path, fixc: Path) -> dict:
    files = [(n, n13 / n) for n in os.listdir(n13) if n.endswith(".json.gz")]
    files += [(n, fixc / n) for n in os.listdir(fixc) if n.endswith(".json.gz") and n[:-8].split("_")[3] in SEEDS]
    with ThreadPoolExecutor(32) as ex:
        loaded = list(ex.map(lambda f: json.load(gzip.open(f[1])), files))
    runs: dict = defaultdict(lambda: defaultdict(list))
    for (n, _), r in zip(files, loaded):
        d, h, p, _s = n[:-8].split("_")
        g = {"fixed": "F15", "fixc": "F12"}.get(p, p[-1].upper())     # 신경망 판은 끝 글자 h·c로 묶음
        runs[g][(d, int(h))].append(r)
    return runs


def split(runs: dict) -> dict:
    W = sorted(runs["F15"])
    net = lambda g, w: st.fmean(r["network"]["mean_delay_s"] for r in runs[g][w])  # noqa: E731
    rules = {"gap10": lambda w: net("F15", w) - net("F12", w) <= 10,
             "noins0": lambda w: st.fmean(r["network"]["not_inserted"] for r in runs["F15"][w]) == 0}
    out = {}
    for rn, rule in rules.items():
        for part, keep in (("quiet", True), ("jam", False)):
            ws = [w for w in W if rule(w) == keep]
            sub = {g: {w: runs[g][w] for w in ws} for g in ("F15", "H", "C", "F12")}
            row: dict = {"windows": len(ws), "hours": sorted(f"{d[-4:]}_{h:02d}" for d, h in ws)}
            for key, get in [("network", im._net)] + [(x, im._place(x)) for x in [*NEW, "204820"]]:
                c_h, h_f, c_f = im._paired(sub["C"], sub["H"], get), im._paired(sub["H"], sub["F15"], get), im._paired(sub["C"], sub["F15"], get)
                pr = lambda p: [round(p["gain_s"], 2), [round(v, 2) for v in p["t95"]], p["a_shorter"]]  # noqa: E731
                row[key] = {"F15": round(h_f["b_s"], 2), "H": round(c_h["b_s"], 2), "C": round(c_h["a_s"], 2), "C_H": pr(c_h), "H_F15": pr(h_f), "C_F15": pr(c_f)}
                if key == "network":
                    f = im._paired(sub["F15"], sub["F12"], get)
                    row[key].update(F12=round(f["b_s"], 2), F15_F12=[round(f["gain_s"], 2), [round(v, 2) for v in f["t95"]]])
            out[f"{rn}:{part}"] = row
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n13", type=Path, required=True)
    ap.add_argument("--fixc", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rep = split(load(a.n13, a.fixc))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    for k, v in rep.items():
        print("==", k, v["windows"], "조각")
        for key in ("network", *NEW, "204820"):
            x = v[key]
            print(f"  {key:>22}: 고정 {x['F15']} H {x['H']} C {x['C']} | C−H {x['C_H']} | H−고정 {x['H_F15']} | C−고정 {x['C_F15']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
