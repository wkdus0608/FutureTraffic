"""Generate the 3 zero-edit Step 3 Colab Pro+ notebooks (fits 3-runtime cap cleanly).

All evaluations use the exact EQ12S15V3 benchmark: Bucheon 15-TLS V3 map (`v3_15`), dev_eval 46 windows x seeds [42, 43, 44] = 138 runs.
1: Zero-Shot 12->15 transfer of all 3 Step 2-D stabilized 12-TLS champions (`s42 e250`, `s43 e200`, `s44 e250`)
   + `s44` pedestrian-safe shield + 15-TLS `Queue-First` baseline (~4.0-4.5h).
2: Short 12->15 fine-tuning (120ep, 2 seeds: `s42`, `s44`) with plasticity-preserving recipe (`actor_lr=1.5e-4`, `ent_coef=0.008`)
   + `s44` pedestrian-safe shield (~6.2-6.8h).
3: Fair Ablation Control — 15-TLS V3 stabilized from-scratch GNN (250ep, `s42`) + unshielded & shielded evals (~6.0-6.5h).
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

from ft2.make_step1_notebooks import COMMON_CELL_1, COMMON_CELL_2, _code, _md, _wrap  # noqa: E402

NB_DIR = PROJECT / "notebooks"

STEP3_CELL_2 = COMMON_CELL_2[:-1] + [
    "",
    "# 15곳 V3 지도(net15.net.xml)만 Drive 패치 묶음에서 안전하게 추출 (git 코드/설정 덮어쓰기 금지)",
    "V3_ZIP = DRIVE / 'FutureTraffic_EQ12S15V3_patch.zip'",
    "assert V3_ZIP.exists(), f'Drive 15곳 V3 묶음 누락: {V3_ZIP}'",
    "NET15_REL = 'results/explore/eq12_20261118/n13/net15.net.xml'",
    "net15_dst = REPO / NET15_REL",
    "if not net15_dst.exists():",
    "    with zipfile.ZipFile(V3_ZIP) as z:",
    "        net15_dst.parent.mkdir(parents=True, exist_ok=True)",
    "        net15_dst.write_bytes(z.read(NET15_REL))",
    "print(f'Verified 15-TLS V3 map: {net15_dst} ({net15_dst.stat().st_size} bytes)')",
    "",
    COMMON_CELL_2[-1],
]


def make_zero15_notebook(filename: str) -> Path:
    cells = [
        _md([
            "# FT2 Step 3 (1/3) — 12곳 챔피언 3-Seed → 15곳 V3 0판 투입 + 쉴드 + Queue-First",
            "",
            "- **실험 목적**: Step 2-D에서 확정된 **12곳 안정화 챔피언 GNN 3-Seed(`s42 e250`, `s43 e200`, `s44 e250`)**를 **추가 학습 0시간**으로 부천 15곳 V3 지도(`204817 · 203037 · cluster_634204_634264` 3곳 신설)에 바로 투입함.",
            "- **포함 항목**: ① 3-Seed 0판 각 138판(`dev_eval`, seeds `42·43·44`, `EQ12S15V3` 동일 잣대) + ② `s44` 보행-안전 쉴드(+3초) 138판 + ③ 15곳 V3 비학습 기준선 `Queue-First` 138판 + ④ Step 3 비교표 갱신.",
            "- **실행 방법**: 코드 수정 전혀 필요 없음. 런타임 유형 **[CPU + 높은 RAM]** → **런타임 → 모두 실행**.",
            "- **예상 소요**: 약 **4.0~4.5시간** (끊겨도 재실행 시 완료 판 자동 건너뜀).",
        ]),
        _code(COMMON_CELL_1),
        _code(STEP3_CELL_2),
        _code([
            "# 3. 12곳 챔피언 3-Seed 저장판 확인 + 15곳 V3 실SUMO 스모크 점검 (~30초)",
            "STEP3_ROOT = DRIVE / 'ft2_step3'",
            "STEP3_ROOT.mkdir(parents=True, exist_ok=True)",
            "MARKS = {",
            "    42: DRIVE / 'ft2_step2c/gnn_scratch12_stab_250_s42/marks/e250',",
            "    43: DRIVE / 'ft2_step2c/gnn_scratch12_stab_250_s43/marks/e200',",
            "    44: DRIVE / 'ft2_step2c/gnn_scratch12_stab_250_s44/marks/e250',",
            "}",
            "for s, p in MARKS.items():",
            "    assert (p / 'actor.pt').exists() and (p / 'manifest.json').exists(), f'저장판 누락 s{s}: {p}'",
            "print('Verified all 3 champion marks for 15-TLS V3 zero-shot!')",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'eval-mark',",
            "    '--mark-dir', str(MARKS[44]), '--regime', 'v3_15', '--split', 'dev_eval',",
            "    '--seeds', '42', '--limit', '1', '--until', '2400', '--workers', '1',",
            "    '--shield', '3', '--record-pet',",
            "    '--work', '/content/ft2_smoke_z15', '--out', '/tmp/ft2_smoke_z15',",
            "])",
            "print('=== 15곳 V3 실SUMO 스모크 통과! 0판 평가 본 실행을 시작합니다 ===')",
        ]),
        _code([
            "# 4. 12곳 챔피언 3-Seed → 15곳 V3 0판 투입 (각 138판 + PET, 총 ~2.3시간)",
            "for seed in (42, 43, 44):",
            "    out_dir = STEP3_ROOT / f'gnn_zero15_s{seed}_dev_eval'",
            "    out_dir.mkdir(parents=True, exist_ok=True)",
            "    print(f'=== Evaluating Zero-Shot 15-TLS V3: champion s{seed} (138 runs) ===', flush=True)",
            "    run_cmd([",
            "        sys.executable, 'src/ft2/ppo.py', 'eval-mark',",
            "        '--mark-dir', str(MARKS[seed]), '--regime', 'v3_15', '--split', 'dev_eval',",
            "        '--seeds', '42', '43', '44', '--workers', str(WORKERS), '--record-pet',",
            "        '--work', f'/content/ft2_eval_z15_s{seed}', '--out', str(out_dir),",
            "    ])",
        ]),
        _code([
            "# 5. 최강 시드 s44 0판 + 보행-안전 동적 쉴드(+3초) 138판 + 15곳 Queue-First 138판 (~1.5시간)",
            "out_sh = STEP3_ROOT / 'gnn_zero15_s44_shield_dev_eval'",
            "out_sh.mkdir(parents=True, exist_ok=True)",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'eval-mark',",
            "    '--mark-dir', str(MARKS[44]), '--regime', 'v3_15', '--split', 'dev_eval',",
            "    '--seeds', '42', '43', '44', '--workers', str(WORKERS),",
            "    '--shield', '3', '--record-pet',",
            "    '--work', '/content/ft2_eval_z15_s44_sh', '--out', str(out_sh),",
            "])",
            "",
            "out_qf = STEP3_ROOT / 'baseline_queue_first_dev_eval'",
            "out_qf.mkdir(parents=True, exist_ok=True)",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'eval-baseline',",
            "    '--policy', 'queue_first', '--regime', 'v3_15', '--split', 'dev_eval',",
            "    '--seeds', '42', '43', '44', '--workers', str(WORKERS),",
            "    '--work', '/content/ft2_eval_qf15', '--out', str(out_qf),",
            "])",
        ]),
        _code([
            "# 6. Step 3 종합 비교표 자동 갱신",
            "run_cmd([",
            "    sys.executable, 'src/ft2/step3_compare.py',",
            "    '--step3-root', str(STEP3_ROOT), '--split', 'dev_eval',",
            "])",
        ]),
    ]
    out_path = NB_DIR / filename
    nb = _wrap(cells)
    for i, c in enumerate(cells):
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]), filename=f"{filename}:cell{i}")
    out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
    return out_path


def make_ft15_notebook(filename: str) -> Path:
    cells = [
        _md([
            "# FT2 Step 3 (2/3) — 12→15 짧은 이어 학습 GNN (120판, 2-Seed: s42 · s44 + 쉴드)",
            "",
            "- **실험 목적**: 12곳 안정화 챔피언(`s42 e250`, `s44 e250`)에서 출발해 부천 15곳 V3(`train_peak` 11일)에서 **짧은 이어 학습 120판**(각 ~2시간)으로 새 3곳(`204817 · 203037 · cluster_634204_634264`)에 적응시킴.",
            "- **Step 2-C 교훈 반영**: 가소성 보존을 위해 `warmup=2(16판)`, `actor_lr=1.5e-4 → 2.25e-5` Cosine 감쇠, `ent_coef=0.008`, `batch_size=256`, `target_kl=0.02`, `tail_weight=0.25` 복합 선정 적용.",
            "- **실행 방법**: 코드 수정 전혀 필요 없음. 런타임 유형 **[CPU + 높은 RAM]** → **런타임 → 모두 실행**.",
            "- **예상 소요**: 약 **6.2~6.8시간** (2시드 순차 실행, 끊겨도 마지막 체크포인트·완료 판부터 자동 이어받기).",
        ]),
        _code(COMMON_CELL_1),
        _code(STEP3_CELL_2),
        _code([
            "# 3. 사전학습 12곳 챔피언 확인 + 15곳 V3 이어 학습 스모크 점검 (~45초)",
            "STEP3_ROOT = DRIVE / 'ft2_step3'",
            "STEP3_ROOT.mkdir(parents=True, exist_ok=True)",
            "INIT_MARKS = {",
            "    42: DRIVE / 'ft2_step2c/gnn_scratch12_stab_250_s42/marks/e250',",
            "    44: DRIVE / 'ft2_step2c/gnn_scratch12_stab_250_s44/marks/e250',",
            "}",
            "for s, p in INIT_MARKS.items():",
            "    assert (p / 'actor.pt').exists() and (p / 'manifest.json').exists(), f'저장판 누락 s{s}: {p}'",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'train',",
            "    '--arch', 'gnn', '--regime', 'v3_15', '--seed', '42',",
            "    '--train-split', 'train_peak', '--init-mark', str(INIT_MARKS[42]),",
            "    '--episodes', '2', '--per-update', '2', '--warmup', '1', '--marks', '2',",
            "    '--actor-lr', '1.5e-4', '--critic-lr', '3e-4', '--lr-schedule', 'cosine', '--min-lr-ratio', '0.15',",
            "    '--batch-size', '256', '--target-kl', '0.02', '--n-epochs', '6', '--ent-coef', '0.008',",
            "    '--until-s', '300', '--workers', '2',",
            "    '--work', '/content/ft2_smoke_ft15', '--out', '/tmp/ft2_smoke_ft15',",
            "])",
            "print('=== 15곳 V3 이어 학습 스모크 통과! 본 실행 시작 ===')",
        ]),
        _code([
            "# 4. 12→15 짧은 이어 학습 120판 (s42, s44 순차: 각 ~2.1h 학습 + ~15m 선정 + ~45m 평가)",
            "for seed in (42, 44):",
            "    out_run = STEP3_ROOT / f'gnn_ft15_120_s{seed}'",
            "    out_run.mkdir(parents=True, exist_ok=True)",
            "    print(f'=== [12->15 FT 120ep] seed={seed} ===', flush=True)",
            "    run_cmd([",
            "        sys.executable, 'src/ft2/ppo.py', 'train',",
            "        '--arch', 'gnn', '--regime', 'v3_15', '--seed', str(seed),",
            "        '--train-split', 'train_peak', '--init-mark', str(INIT_MARKS[seed]),",
            "        '--episodes', '120', '--per-update', '8', '--warmup', '2', '--marks', '48', '88', '120',",
            "        '--actor-lr', '1.5e-4', '--critic-lr', '3e-4', '--lr-schedule', 'cosine', '--min-lr-ratio', '0.15',",
            "        '--batch-size', '256', '--target-kl', '0.02', '--n-epochs', '6', '--ent-coef', '0.008',",
            "        '--workers', str(WORKERS), '--work', f'/content/ft2_work_ft15_s{seed}', '--out', str(out_run),",
            "    ])",
            "    run_cmd([",
            "        sys.executable, 'src/ft2/ppo.py', 'select-eval',",
            "        '--train-dir', str(out_run), '--regime', 'v3_15', '--split', 'poc_screen',",
            "        '--marks', '48', '88', '120', '--seeds', '42', '--tail-weight', '0.25',",
            "        '--workers', str(WORKERS), '--work', f'/content/ft2_sel_ft15_s{seed}',",
            "    ])",
            "    sel = json.loads((out_run / 'eval_poc_screen' / 'selection.json').read_text())",
            "    best_m = int(sel['best_mark'])",
            "    best_dir = out_run / 'marks' / f'e{best_m}'",
            "    out_eval = out_run / 'eval15_dev_eval'",
            "    out_eval.mkdir(parents=True, exist_ok=True)",
            "    run_cmd([",
            "        sys.executable, 'src/ft2/ppo.py', 'eval-mark',",
            "        '--mark-dir', str(best_dir), '--regime', 'v3_15', '--split', 'dev_eval',",
            "        '--seeds', '42', '43', '44', '--workers', str(WORKERS), '--record-pet',",
            "        '--work', f'/content/ft2_eval_ft15_s{seed}', '--out', str(out_eval),",
            "    ])",
            "    if seed == 44:",
            "        out_sh = out_run / 'eval15_shield_dev_eval'",
            "        out_sh.mkdir(parents=True, exist_ok=True)",
            "        run_cmd([",
            "            sys.executable, 'src/ft2/ppo.py', 'eval-mark',",
            "            '--mark-dir', str(best_dir), '--regime', 'v3_15', '--split', 'dev_eval',",
            "            '--seeds', '42', '43', '44', '--workers', str(WORKERS),",
            "            '--shield', '3', '--record-pet',",
            "            '--work', '/content/ft2_eval_ft15_s44_sh', '--out', str(out_sh),",
            "        ])",
        ]),
        _code([
            "# 5. Step 3 종합 비교표 자동 갱신",
            "run_cmd([",
            "    sys.executable, 'src/ft2/step3_compare.py',",
            "    '--step3-root', str(STEP3_ROOT), '--split', 'dev_eval',",
            "])",
        ]),
    ]
    out_path = NB_DIR / filename
    nb = _wrap(cells)
    for i, c in enumerate(cells):
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]), filename=f"{filename}:cell{i}")
    out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
    return out_path


def make_scratch15_notebook(filename: str) -> Path:
    cells = [
        _md([
            "# FT2 Step 3 (3/3) — 15곳 V3 안정화 처음부터 GNN 학습 (250판, seed 42 + 쉴드)",
            "",
            "- **실험 목적 (공정 대조군 & 1단계 600판 MLP 붕괴 정면 대조)**: Step 2-D에서 `71.36초`를 달성한 동일 안정화 레시피로 **15곳 V3 백지에서 250판(~4.3h)** 학습함.",
            "- **답하는 질문**: ① 기존 1단계 15곳 600판 MLP(8.5시간, `204817` `1,070초` 붕괴) 대비 절반 이하 비용으로 붕괴 없이 압도하는지, ② 12→15 짧은 이어 학습(120판, ~2h) vs 15곳 처음부터(250판, ~4.3h) 정면 비교.",
            "- **실행 방법**: 코드 수정 전혀 필요 없음. 런타임 유형 **[CPU + 높은 RAM]** → **런타임 → 모두 실행**.",
            "- **예상 소요**: 약 **6.0~6.5시간** (끊겨도 재실행 시 마지막 체크포인트·완료 판부터 자동 이어받기).",
        ]),
        _code(COMMON_CELL_1),
        _code(STEP3_CELL_2),
        _code([
            "# 3. 빠른 15곳 V3 처음부터 학습 스모크 점검 (~45초)",
            "STEP3_ROOT = DRIVE / 'ft2_step3'",
            "STEP3_ROOT.mkdir(parents=True, exist_ok=True)",
            "OUT_RUN = STEP3_ROOT / 'gnn_scratch15_stab_250_s42'",
            "OUT_RUN.mkdir(parents=True, exist_ok=True)",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'train',",
            "    '--arch', 'gnn', '--regime', 'v3_15', '--seed', '42',",
            "    '--train-split', 'train_peak',",
            "    '--episodes', '2', '--per-update', '2', '--warmup', '1', '--marks', '2',",
            "    '--actor-lr', '3e-4', '--critic-lr', '3e-4', '--lr-schedule', 'cosine', '--min-lr-ratio', '0.10',",
            "    '--batch-size', '256', '--target-kl', '0.02', '--n-epochs', '6', '--ent-coef', '0.005',",
            "    '--until-s', '300', '--workers', '2',",
            "    '--work', '/content/ft2_smoke_scr15', '--out', '/tmp/ft2_smoke_scr15',",
            "])",
            "print('=== 스모크 통과! 15곳 V3 안정화 처음부터 250판 본 학습을 시작합니다 ===')",
        ]),
        _code([
            "# 4. 15곳 V3 안정화 GNN 250판 학습 (~4.3시간) + 최악 10% 복합 기준 최적판 선정 (~25분)",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'train',",
            "    '--arch', 'gnn', '--regime', 'v3_15', '--seed', '42',",
            "    '--train-split', 'train_peak',",
            "    '--episodes', '250', '--per-update', '8', '--warmup', '2', '--marks', '100', '150', '200', '250',",
            "    '--actor-lr', '3e-4', '--critic-lr', '3e-4', '--lr-schedule', 'cosine', '--min-lr-ratio', '0.10',",
            "    '--batch-size', '256', '--target-kl', '0.02', '--n-epochs', '6', '--ent-coef', '0.005',",
            "    '--workers', str(WORKERS), '--work', '/content/ft2_work_scr15_s42', '--out', str(OUT_RUN),",
            "])",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'select-eval',",
            "    '--train-dir', str(OUT_RUN), '--regime', 'v3_15', '--split', 'poc_screen',",
            "    '--marks', '100', '150', '200', '250', '--seeds', '42', '--tail-weight', '0.25',",
            "    '--workers', str(WORKERS), '--work', '/content/ft2_sel_scr15_s42',",
            "])",
        ]),
        _code([
            "# 5. 선정된 최적판 dev_eval 138판 평가 (① 무쉴드 + ② 보행-안전 쉴드, 각 ~45분)",
            "sel = json.loads((OUT_RUN / 'eval_poc_screen' / 'selection.json').read_text())",
            "best_m = int(sel['best_mark'])",
            "BEST_MARK = OUT_RUN / 'marks' / f'e{best_m}'",
            "print(f'Selected best 15-TLS scratch mark: e{best_m} -> Evaluating 138 runs unshielded & shielded')",
            "",
            "out_ev = OUT_RUN / 'eval15_dev_eval'",
            "out_ev.mkdir(parents=True, exist_ok=True)",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'eval-mark',",
            "    '--mark-dir', str(BEST_MARK), '--regime', 'v3_15', '--split', 'dev_eval',",
            "    '--seeds', '42', '43', '44', '--workers', str(WORKERS), '--record-pet',",
            "    '--work', '/content/ft2_eval_scr15_s42', '--out', str(out_ev),",
            "])",
            "",
            "out_sh = OUT_RUN / 'eval15_shield_dev_eval'",
            "out_sh.mkdir(parents=True, exist_ok=True)",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'eval-mark',",
            "    '--mark-dir', str(BEST_MARK), '--regime', 'v3_15', '--split', 'dev_eval',",
            "    '--seeds', '42', '43', '44', '--workers', str(WORKERS),",
            "    '--shield', '3', '--record-pet',",
            "    '--work', '/content/ft2_eval_scr15_s42_sh', '--out', str(out_sh),",
            "])",
        ]),
        _code([
            "# 6. Step 3 최종 종합 비교표 생성",
            "run_cmd([",
            "    sys.executable, 'src/ft2/step3_compare.py',",
            "    '--step3-root', str(STEP3_ROOT), '--split', 'dev_eval',",
            "])",
        ]),
    ]
    out_path = NB_DIR / filename
    nb = _wrap(cells)
    for i, c in enumerate(cells):
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]), filename=f"{filename}:cell{i}")
    out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
    return out_path


def main() -> int:
    paths = [
        make_zero15_notebook("FT2_Step3_1_Zero15_All3Seeds.ipynb"),
        make_ft15_notebook("FT2_Step3_2_FT15_s42_s44.ipynb"),
        make_scratch15_notebook("FT2_Step3_3_Scratch15_Stab_s42.ipynb"),
    ]
    for p in paths:
        print(f"Generated & AST-verified {p.relative_to(PROJECT)} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
