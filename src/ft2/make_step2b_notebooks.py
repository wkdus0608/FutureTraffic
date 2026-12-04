"""Generate the 5 zero-edit Step 2-B Colab Pro+ notebooks.

1-4: Multi-seed PoC4 (Attention & GNN, seeds 43 & 44) -> select on poc_screen -> zero-shot eval on 12-TLS dev_eval (230 runs).
5:   Same-budget 250-ep 12-TLS simultaneous GNN training (seed 42) + dev_eval + fixed pedestrian-safe shield re-eval.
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


def make_poc4_multiseed_notebook(
    filename: str,
    title: str,
    arch: str,
    seed: int,
    est_hours: str,
) -> Path:
    run_name = f"{arch}_poc4_all_s{seed}"
    cells = [
        _md([
            f"# {title}",
            "",
            f"- **실험 목적**: 4곳 PoC (`{arch}`, **seed {seed}**) 추가 학습(250판) 후 `poc_screen` 최적판 자동 선정 → **부천 12곳 전체 `dev_eval` 230판 0판 투입**으로 다중 시드(42·43·44) 재현성 확정.",
            "- **실행 방법**: 코드 수정 전혀 필요 없음. 런타임 유형 **[CPU + 높은 RAM]** → **런타임 → 모두 실행**.",
            f"- **예상 소요**: 약 {est_hours} (끊겨도 재실행 시 자동 이어받기).",
        ]),
        _code(COMMON_CELL_1),
        _code(COMMON_CELL_2),
        _code([
            "# 3. 빠른 실SUMO 스모크 점검 (~30초) + Step 2-B 폴더 준비",
            f"ARCH = '{arch}'",
            f"SEED = {int(seed)}",
            "STEP2B_ROOT = DRIVE / 'ft2_step2b'",
            "STEP2A_ROOT = DRIVE / 'ft2_step2a'",
            "STEP1_ROOT = DRIVE / 'ft2_step1'",
            "STEP2B_ROOT.mkdir(parents=True, exist_ok=True)",
            f"OUT_TRAIN = STEP2B_ROOT / '{run_name}'",
            "OUT_TRAIN.mkdir(parents=True, exist_ok=True)",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'train',",
            "    '--arch', ARCH, '--regime', 'poc4_all', '--seed', str(SEED),",
            "    '--episodes', '2', '--per-update', '2', '--warmup', '1', '--marks', '2',",
            "    '--until-s', '300', '--workers', '2',",
            "    '--work', f'/content/ft2_smoke_{ARCH}_{SEED}', '--out', f'/tmp/ft2_smoke_{ARCH}_{SEED}',",
            "])",
            "print('=== 스모크 점검 통과! 본 학습(250판)을 시작합니다 ===')",
        ]),
        _code([
            "# 4. 4곳 PoC 본 학습 250판 + poc_screen(08-20·08-23) 최적판 선정",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'train',",
            "    '--arch', ARCH, '--regime', 'poc4_all', '--seed', str(SEED),",
            "    '--train-split', 'poc_train', '--episodes', '250',",
            "    '--marks', '50', '100', '150', '200', '250',",
            "    '--workers', str(WORKERS), '--work', f'/content/ft2_work_{ARCH}_{SEED}', '--out', str(OUT_TRAIN),",
            "])",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'select-eval',",
            "    '--train-dir', str(OUT_TRAIN), '--regime', 'poc4_all', '--split', 'poc_screen',",
            "    '--marks', '100', '150', '200', '250', '--seeds', '42',",
            "    '--workers', str(WORKERS), '--work', f'/content/ft2_sel_{ARCH}_{SEED}',",
            "])",
        ]),
        _code([
            "# 5. 선정된 최적판을 부천 12곳 전체(미학습 8곳 포함) dev_eval 230판 0판 바로 투입 (+PET 기록)",
            "sel = json.loads((OUT_TRAIN / 'eval_poc_screen' / 'selection.json').read_text())",
            "best_m = int(sel['best_mark'])",
            "BEST_MARK_DIR = OUT_TRAIN / 'marks' / f'e{best_m}'",
            "OUT_EVAL12 = OUT_TRAIN / 'eval12_dev_eval'",
            "OUT_EVAL12.mkdir(parents=True, exist_ok=True)",
            "print(f'Selected best mark: e{best_m} -> Evaluating zero-shot on all 12 TLS (dev_eval 230 runs)')",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'eval-mark',",
            "    '--mark-dir', str(BEST_MARK_DIR), '--regime', 'all12', '--split', 'dev_eval',",
            "    '--seeds', '42', '43', '44', '45', '46', '--workers', str(WORKERS), '--record-pet',",
            "    '--work', f'/content/ft2_eval12_{ARCH}_{SEED}', '--out', str(OUT_EVAL12),",
            "])",
        ]),
        _code([
            "# 6. Step 2-B 다중 시드 비교표 자동 갱신",
            "run_cmd([",
            "    sys.executable, 'src/ft2/step2b_compare.py',",
            "    '--step2b-root', str(STEP2B_ROOT), '--step2a-root', str(STEP2A_ROOT), '--step1-root', str(STEP1_ROOT),",
            "    '--split', 'dev_eval',",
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


def make_all12_and_shield_notebook(filename: str) -> Path:
    cells = [
        _md([
            "# FT2 Step 2-B (5/5) — 12곳 동시 GNN 학습(250판) + 보행-안전 쉴드 재검증",
            "",
            "- **목적 1 (동일 예산 판정)**: 4곳 모델(250판, 4.4h) 0판 투입(`73.53초`) vs **같은 250판 예산으로 12곳 전체를 동시에 학습한 GNN** 정면 비교.",
            "- **목적 2 (쉴드 버그 수정 검증)**: Step 2-A에서 발견된 보행 기한 초과(`ped_infeasible=41`) 버그를 수정한 **보행-안전 동적 쉴드(+3초)**를 12곳 `dev_eval` 230판에서 재검증 (`ped_infeasible == 0` 확인).",
            "- **실행 방법**: 런타임 유형 **[CPU + 높은 RAM]** → **런타임 → 모두 실행** (총 약 6.5~7시간, 자동 재개).",
        ]),
        _code(COMMON_CELL_1),
        _code(COMMON_CELL_2),
        _code([
            "# 3. 빠른 실SUMO 스모크 점검 (~45초: 12곳 동시 학습 + 수정된 안전 쉴드 경로 검증)",
            "STEP2B_ROOT = DRIVE / 'ft2_step2b'",
            "STEP2A_ROOT = DRIVE / 'ft2_step2a'",
            "STEP1_ROOT = DRIVE / 'ft2_step1'",
            "STEP2B_ROOT.mkdir(parents=True, exist_ok=True)",
            "OUT_12 = STEP2B_ROOT / 'gnn_all12_250_s42'",
            "OUT_12.mkdir(parents=True, exist_ok=True)",
            "MARK_S42 = STEP1_ROOT / 'gnn_poc4_all_s42' / 'marks' / 'e200'",
            "assert (MARK_S42 / 'actor.pt').exists(), f'Step 1 s42 GNN 저장판 누락: {MARK_S42}'",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'train',",
            "    '--arch', 'gnn', '--regime', 'all12', '--seed', '42',",
            "    '--episodes', '2', '--per-update', '2', '--warmup', '1', '--marks', '2',",
            "    '--until-s', '300', '--workers', '2',",
            "    '--work', '/content/ft2_smoke_all12', '--out', '/tmp/ft2_smoke_all12',",
            "])",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'eval-mark',",
            "    '--mark-dir', str(MARK_S42), '--regime', 'all12', '--split', 'dev_eval',",
            "    '--seeds', '42', '--limit', '1', '--until', '2400', '--workers', '1',",
            "    '--shield', '3', '--record-pet',",
            "    '--work', '/content/ft2_smoke_shfix', '--out', '/tmp/ft2_smoke_shfix',",
            "])",
            "print('=== 12곳 동시 학습 & 보행-안전 쉴드 스모크 통과! 본 실행 시작 ===')",
        ]),
        _code([
            "# 4. 12곳 동시 GNN 250판 학습 (~4~4.5시간) + poc_screen(12곳) 최적판 선정 (~20분)",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'train',",
            "    '--arch', 'gnn', '--regime', 'all12', '--seed', '42',",
            "    '--train-split', 'poc_train', '--episodes', '250',",
            "    '--marks', '50', '100', '150', '200', '250',",
            "    '--workers', str(WORKERS), '--work', '/content/ft2_work_gnn_all12', '--out', str(OUT_12),",
            "])",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'select-eval',",
            "    '--train-dir', str(OUT_12), '--regime', 'all12', '--split', 'poc_screen',",
            "    '--marks', '100', '150', '200', '250', '--seeds', '42',",
            "    '--workers', str(WORKERS), '--work', '/content/ft2_sel_gnn_all12',",
            "])",
        ]),
        _code([
            "# 5. 12곳 동시 GNN 최적판 dev_eval 230판 평가 (~75분)",
            "sel12 = json.loads((OUT_12 / 'eval_poc_screen' / 'selection.json').read_text())",
            "best12 = int(sel12['best_mark'])",
            "OUT_EVAL12 = OUT_12 / 'eval12_dev_eval'",
            "OUT_EVAL12.mkdir(parents=True, exist_ok=True)",
            "print(f'12-TLS best mark: e{best12} -> Evaluating on dev_eval (230 runs)')",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'eval-mark',",
            "    '--mark-dir', str(OUT_12 / 'marks' / f'e{best12}'), '--regime', 'all12', '--split', 'dev_eval',",
            "    '--seeds', '42', '43', '44', '45', '46', '--workers', str(WORKERS), '--record-pet',",
            "    '--work', '/content/ft2_eval_gnn_all12', '--out', str(OUT_EVAL12),",
            "])",
        ]),
        _code([
            "# 6. 수정된 보행-안전 동적 쉴드(+3초) 재검증 (gnn_poc4_all_s42 e200, dev_eval 230판, ped_infeasible==0 확인)",
            "OUT_SH = STEP2B_ROOT / 'gnn_fixed_shield_zero12_dev_eval'",
            "OUT_SH.mkdir(parents=True, exist_ok=True)",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'eval-mark',",
            "    '--mark-dir', str(MARK_S42), '--regime', 'all12', '--split', 'dev_eval',",
            "    '--seeds', '42', '43', '44', '45', '46', '--workers', str(WORKERS),",
            "    '--shield', '3', '--record-pet',",
            "    '--work', '/content/ft2_eval_fixed_shield', '--out', str(OUT_SH),",
            "])",
        ]),
        _code([
            "# 7. Step 2-B 전체 최종 비교표 생성",
            "run_cmd([",
            "    sys.executable, 'src/ft2/step2b_compare.py',",
            "    '--step2b-root', str(STEP2B_ROOT), '--step2a-root', str(STEP2A_ROOT), '--step1-root', str(STEP1_ROOT),",
            "    '--split', 'dev_eval',",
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
        make_poc4_multiseed_notebook(
            "FT2_Step2B_1_Attn_PoC_s43.ipynb",
            "FT2 Step 2-B (1/5) — 4곳 Attention seed 43 → 12곳 0판 평가",
            arch="attn",
            seed=43,
            est_hours="4.5~5시간",
        ),
        make_poc4_multiseed_notebook(
            "FT2_Step2B_2_Attn_PoC_s44.ipynb",
            "FT2 Step 2-B (2/5) — 4곳 Attention seed 44 → 12곳 0판 평가",
            arch="attn",
            seed=44,
            est_hours="4.5~5시간",
        ),
        make_poc4_multiseed_notebook(
            "FT2_Step2B_3_GNN_PoC_s43.ipynb",
            "FT2 Step 2-B (3/5) — 4곳 GNN seed 43 → 12곳 0판 평가",
            arch="gnn",
            seed=43,
            est_hours="5~5.5시간",
        ),
        make_poc4_multiseed_notebook(
            "FT2_Step2B_4_GNN_PoC_s44.ipynb",
            "FT2 Step 2-B (4/5) — 4곳 GNN seed 44 → 12곳 0판 평가",
            arch="gnn",
            seed=44,
            est_hours="5~5.5시간",
        ),
        make_all12_and_shield_notebook("FT2_Step2B_5_GNN_All12_250ep.ipynb"),
    ]
    for p in paths:
        print(f"Generated & AST-verified {p.relative_to(PROJECT)} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
