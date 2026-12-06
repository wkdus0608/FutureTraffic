"""Generate the 3 zero-edit Step 2-D Colab Pro+ notebooks (12-TLS Stabilized Champion 3-Seed + 3-Seed Shield).

1: Evaluate already-trained `gnn_scratch12_stab_250_s42/marks/e250` with the fixed pedestrian-safe shield (+3s, +PET, 230 runs, ~75m).
2: Train `gnn_scratch12_stab_250_s43` (identical stabilized 250ep recipe) + dev_eval 230 runs (unshielded & shielded) (~6.5h).
3: Train `gnn_scratch12_stab_250_s44` (identical stabilized 250ep recipe) + dev_eval 230 runs (unshielded & shielded) (~6.5h).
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


def make_s42_shield_notebook(filename: str) -> Path:
    cells = [
        _md([
            "# FT2 Step 2-D (1/3) — 12곳 안정화 챔피언 GNN s42 + 보행-안전 쉴드 검증 (230판)",
            "",
            "- **실험 목적**: Step 2-C에서 이미 학습 완료된 **`gnn_scratch12_stab_250_s42` (`e250`, 무쉴드 `71.38초`, 최악 10% `81.28초`)**를 추가 학습 0시간으로 불러와 **보행-안전 동적 쉴드(+3초) + PET**를 `dev_eval` 230판에서 검증함.",
            "- **실행 방법**: 코드 수정 전혀 필요 없음. 런타임 유형 **[CPU + 높은 RAM]** → **런타임 → 모두 실행**.",
            "- **예상 소요**: 약 **1.2~1.5시간** (끊겨도 재실행 시 완료 판 자동 건너뜀).",
        ]),
        _code(COMMON_CELL_1),
        _code(COMMON_CELL_2),
        _code([
            "# 3. 기존 s42 챔피언 저장판(e250) 확인 + 1판 짧은 스모크 점검 (~25초)",
            "STEP2C_ROOT = DRIVE / 'ft2_step2c'",
            "STEP2B_ROOT = DRIVE / 'ft2_step2b'",
            "STEP2A_ROOT = DRIVE / 'ft2_step2a'",
            "STEP1_ROOT = DRIVE / 'ft2_step1'",
            "RUN_DIR = STEP2C_ROOT / 'gnn_scratch12_stab_250_s42'",
            "MARK_DIR = RUN_DIR / 'marks' / 'e250'",
            "assert (MARK_DIR / 'actor.pt').exists() and (MARK_DIR / 'manifest.json').exists(), f'저장판 누락: {MARK_DIR}'",
            "print('Verified s42 champion mark:', MARK_DIR)",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'eval-mark',",
            "    '--mark-dir', str(MARK_DIR), '--regime', 'all12', '--split', 'dev_eval',",
            "    '--seeds', '42', '--limit', '1', '--until', '2400', '--workers', '1',",
            "    '--shield', '3', '--record-pet',",
            "    '--work', '/content/ft2_smoke_stab_s42_sh', '--out', '/tmp/ft2_smoke_stab_s42_sh',",
            "])",
            "print('=== 스모크 통과! s42 보행-안전 쉴드 230판 본 평가를 시작합니다 ===')",
        ]),
        _code([
            "# 4. s42 챔피언 + 보행-안전 동적 쉴드(+3초) dev_eval 230판 평가 (+PET, ~75분)",
            "OUT_SH = RUN_DIR / 'eval12_shield_dev_eval'",
            "OUT_SH.mkdir(parents=True, exist_ok=True)",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'eval-mark',",
            "    '--mark-dir', str(MARK_DIR), '--regime', 'all12', '--split', 'dev_eval',",
            "    '--seeds', '42', '43', '44', '45', '46', '--workers', str(WORKERS),",
            "    '--shield', '3', '--record-pet',",
            "    '--work', '/content/ft2_eval_stab_s42_sh', '--out', str(OUT_SH),",
            "])",
        ]),
        _code([
            "# 5. Step 2-C/2-D 3-Seed 종합 비교표 자동 갱신",
            "run_cmd([",
            "    sys.executable, 'src/ft2/step2c_compare.py',",
            "    '--step2c-root', str(STEP2C_ROOT), '--step2b-root', str(STEP2B_ROOT),",
            "    '--step2a-root', str(STEP2A_ROOT), '--step1-root', str(STEP1_ROOT),",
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


def make_stab12_seed_notebook(filename: str, title: str, seed: int) -> Path:
    run_name = f"gnn_scratch12_stab_250_s{seed}"
    cells = [
        _md([
            f"# {title}",
            "",
            f"- **실험 목적**: Step 2-C에서 `71.38초 (−28.2%, 최악 10% 81.28초)`를 달성한 **12곳 안정화 GNN 250판** 레시피(`11일 평일 피크 강화 train_peak` + `Cosine LR 3e-4→3e-5` + `batch 256` + `n_epochs=6` + `target_kl=0.02` + `최악 10% 복합 선정`)를 독립 시드 **`seed={seed}`**로 재현함.",
            "- **평가 범위**: 선정된 최적판을 부천 12곳 `dev_eval` 230판에서 **① 무쉴드(+PET)** 및 **② 보행-안전 동적 쉴드(+3초, +PET)** 양쪽 모두 평가하여 3-Seed(`42·43·44`) 챔피언 최종 확정.",
            "- **실행 방법**: 코드 수정 전혀 필요 없음. 런타임 유형 **[CPU + 높은 RAM]** → **런타임 → 모두 실행**.",
            "- **예상 소요**: 약 **6.2~6.8시간** (끊겨도 재실행 시 마지막 체크포인트·완료 판부터 자동 이어받기).",
        ]),
        _code(COMMON_CELL_1),
        _code(COMMON_CELL_2),
        _code([
            "# 3. 빠른 실SUMO 스모크 점검 (~40초)",
            f"SEED = {int(seed)}",
            "STEP2C_ROOT = DRIVE / 'ft2_step2c'",
            "STEP2B_ROOT = DRIVE / 'ft2_step2b'",
            "STEP2A_ROOT = DRIVE / 'ft2_step2a'",
            "STEP1_ROOT = DRIVE / 'ft2_step1'",
            "STEP2C_ROOT.mkdir(parents=True, exist_ok=True)",
            f"OUT_RUN = STEP2C_ROOT / '{run_name}'",
            "OUT_RUN.mkdir(parents=True, exist_ok=True)",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'train',",
            "    '--arch', 'gnn', '--regime', 'all12', '--seed', str(SEED),",
            "    '--train-split', 'train_peak',",
            "    '--episodes', '2', '--per-update', '2', '--warmup', '1', '--marks', '2',",
            "    '--actor-lr', '3e-4', '--critic-lr', '3e-4', '--lr-schedule', 'cosine', '--min-lr-ratio', '0.10',",
            "    '--batch-size', '256', '--target-kl', '0.02', '--n-epochs', '6', '--ent-coef', '0.005',",
            "    '--until-s', '300', '--workers', '2',",
            "    '--work', f'/content/ft2_smoke_stab12_{SEED}', '--out', f'/tmp/ft2_smoke_stab12_{SEED}',",
            "])",
            "print('=== 스모크 통과! 12곳 안정화 GNN 250판 본 학습을 시작합니다 ===')",
        ]),
        _code([
            "# 4. 12곳 안정화 GNN 250판 학습 (~3.6~4.0시간) + 최악 10% 복합 기준 최적판 선정 (~25분)",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'train',",
            "    '--arch', 'gnn', '--regime', 'all12', '--seed', str(SEED),",
            "    '--train-split', 'train_peak',",
            "    '--episodes', '250', '--per-update', '8', '--warmup', '2', '--marks', '100', '150', '200', '250',",
            "    '--actor-lr', '3e-4', '--critic-lr', '3e-4', '--lr-schedule', 'cosine', '--min-lr-ratio', '0.10',",
            "    '--batch-size', '256', '--target-kl', '0.02', '--n-epochs', '6', '--ent-coef', '0.005',",
            "    '--workers', str(WORKERS), '--work', f'/content/ft2_work_stab12_{SEED}', '--out', str(OUT_RUN),",
            "])",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'select-eval',",
            "    '--train-dir', str(OUT_RUN), '--regime', 'all12', '--split', 'poc_screen',",
            "    '--marks', '100', '150', '200', '250', '--seeds', '42', '--tail-weight', '0.25',",
            "    '--workers', str(WORKERS), '--work', f'/content/ft2_sel_stab12_{SEED}',",
            "])",
        ]),
        _code([
            "# 5. 선정된 최적판 dev_eval 230판 평가 (① 무쉴드 +PET, ~75분)",
            "sel = json.loads((OUT_RUN / 'eval_poc_screen' / 'selection.json').read_text())",
            "best_m = int(sel['best_mark'])",
            "BEST_MARK_DIR = OUT_RUN / 'marks' / f'e{best_m}'",
            "OUT_EVAL = OUT_RUN / 'eval12_dev_eval'",
            "OUT_EVAL.mkdir(parents=True, exist_ok=True)",
            "print(f'Selected best mark: e{best_m} (tail_weight=0.25) -> dev_eval 230 runs (unshielded + PET)')",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'eval-mark',",
            "    '--mark-dir', str(BEST_MARK_DIR), '--regime', 'all12', '--split', 'dev_eval',",
            "    '--seeds', '42', '43', '44', '45', '46', '--workers', str(WORKERS), '--record-pet',",
            "    '--work', f'/content/ft2_eval_stab12_{SEED}', '--out', str(OUT_EVAL),",
            "])",
        ]),
        _code([
            "# 6. 동일 최적판 + 보행-안전 동적 쉴드(+3초) dev_eval 230판 평가 (② 쉴드 +PET, ~75분)",
            "OUT_SH = OUT_RUN / 'eval12_shield_dev_eval'",
            "OUT_SH.mkdir(parents=True, exist_ok=True)",
            "print(f'Evaluating e{best_m} + pedestrian-safe shield (+3s) on dev_eval 230 runs (+ PET)')",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'eval-mark',",
            "    '--mark-dir', str(BEST_MARK_DIR), '--regime', 'all12', '--split', 'dev_eval',",
            "    '--seeds', '42', '43', '44', '45', '46', '--workers', str(WORKERS),",
            "    '--shield', '3', '--record-pet',",
            "    '--work', f'/content/ft2_eval_stab12_sh_{SEED}', '--out', str(OUT_SH),",
            "])",
        ]),
        _code([
            "# 7. Step 2-C/2-D 3-Seed 종합 비교표 자동 갱신",
            "run_cmd([",
            "    sys.executable, 'src/ft2/step2c_compare.py',",
            "    '--step2c-root', str(STEP2C_ROOT), '--step2b-root', str(STEP2B_ROOT),",
            "    '--step2a-root', str(STEP2A_ROOT), '--step1-root', str(STEP1_ROOT),",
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
        make_s42_shield_notebook("FT2_Step2D_1_Stab12_s42_Shield.ipynb"),
        make_stab12_seed_notebook(
            "FT2_Step2D_2_Stab12_s43.ipynb",
            "FT2 Step 2-D (2/3) — 12곳 안정화 챔피언 GNN (250판, seed 43 + 쉴드)",
            seed=43,
        ),
        make_stab12_seed_notebook(
            "FT2_Step2D_3_Stab12_s44.ipynb",
            "FT2 Step 2-D (3/3) — 12곳 안정화 챔피언 GNN (250판, seed 44 + 쉴드)",
            seed=44,
        ),
    ]
    for p in paths:
        print(f"Generated & AST-verified {p.relative_to(PROJECT)} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
