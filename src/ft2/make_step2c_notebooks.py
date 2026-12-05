"""Generate the 4 zero-edit Step 2-C Colab Pro+ notebooks.

1-3: Curriculum Warm-Start Fine-Tuning (4-TLS GNN s42/s43/s44 -> 12-TLS stabilized 120ep on 11-day `train_peak`)
     + tail-weighted checkpoint selection (`tail_weight=0.25`)
     + dev_eval 230 runs (unshielded + PET) AND dev_eval 230 runs (fixed pedestrian-safe shield +3s + PET).
4:   Fair Ablation Control — Same stabilized recipe (`train_peak` + Cosine LR + batch 256 + tail selection)
     trained from SCRATCH on all 12 TLS for 250 episodes (`seed=42`) + dev_eval 230 runs + Step 2-C report.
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


def make_ft12_notebook(
    filename: str,
    title: str,
    seed: int,
    init_rel_drive: str,
    est_hours: str,
) -> Path:
    run_name = f"gnn_ft12_120_s{seed}"
    cells = [
        _md([
            f"# {title}",
            "",
            f"- **실험 목적**: 핵심 4곳에서 첨두 방어를 다진 `GNN` 사전학습 가중치(`{init_rel_drive}`)를 출발점으로, **12곳 전체에서 안정화 이어 학습 120판**(`11일 평일 피크 강화 train_peak` + `Critic 24판 워밍업` + `Actor LR 1e-4→1.5e-5 Cosine 감쇠` + `batch 256` + `target_kl=0.015` + `최악 10% 복합 선정`)을 수행함.",
            "- **평가 범위**: 선정된 최적판을 부천 12곳 `dev_eval` 230판에서 **① 무쉴드(+PET)** 및 **② 수정된 보행-안전 쉴드(+3초, +PET)** 양쪽 모두 검증 (3-seed 다중 시드 쉴드 재현성 동시 확보).",
            "- **실행 방법**: 코드 수정 전혀 필요 없음. 런타임 유형 **[CPU + 높은 RAM]** → **런타임 → 모두 실행**.",
            f"- **예상 소요**: 약 {est_hours} (끊겨도 재실행 시 자동 이어받기).",
        ]),
        _code(COMMON_CELL_1),
        _code(COMMON_CELL_2),
        _code([
            "# 3. 사전학습 4곳 GNN 가중치 확인 + 빠른 실SUMO 스모크 점검 (~45초)",
            f"SEED = {int(seed)}",
            "STEP2C_ROOT = DRIVE / 'ft2_step2c'",
            "STEP2B_ROOT = DRIVE / 'ft2_step2b'",
            "STEP2A_ROOT = DRIVE / 'ft2_step2a'",
            "STEP1_ROOT = DRIVE / 'ft2_step1'",
            "STEP2C_ROOT.mkdir(parents=True, exist_ok=True)",
            f"INIT_MARK = DRIVE / '{init_rel_drive}'",
            "assert (INIT_MARK / 'actor.pt').exists() and (INIT_MARK / 'manifest.json').exists(), f'사전학습 저장판 누락: {INIT_MARK}'",
            f"OUT_RUN = STEP2C_ROOT / '{run_name}'",
            "OUT_RUN.mkdir(parents=True, exist_ok=True)",
            "print('Warm-start init mark verified:', INIT_MARK)",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'train',",
            "    '--arch', 'gnn', '--regime', 'all12', '--seed', str(SEED),",
            "    '--train-split', 'train_peak', '--init-mark', str(INIT_MARK),",
            "    '--episodes', '2', '--per-update', '2', '--warmup', '1', '--marks', '2',",
            "    '--actor-lr', '1e-4', '--critic-lr', '3e-4', '--lr-schedule', 'cosine', '--min-lr-ratio', '0.15',",
            "    '--batch-size', '256', '--target-kl', '0.015', '--n-epochs', '6', '--ent-coef', '0.005',",
            "    '--until-s', '300', '--workers', '2',",
            "    '--work', f'/content/ft2_smoke_ft12_{SEED}', '--out', f'/tmp/ft2_smoke_ft12_{SEED}',",
            "])",
            "print('=== 스모크 점검 통과! 4→12 안정화 이어 학습(120판)을 시작합니다 ===')",
        ]),
        _code([
            "# 4. 4→12 커리큘럼 안정화 이어 학습 120판 (~2.1시간) + 최악 10% 복합 기준 최적판 선정 (~20분)",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'train',",
            "    '--arch', 'gnn', '--regime', 'all12', '--seed', str(SEED),",
            "    '--train-split', 'train_peak', '--init-mark', str(INIT_MARK),",
            "    '--episodes', '120', '--per-update', '8', '--warmup', '3', '--marks', '48', '88', '120',",
            "    '--actor-lr', '1e-4', '--critic-lr', '3e-4', '--lr-schedule', 'cosine', '--min-lr-ratio', '0.15',",
            "    '--batch-size', '256', '--target-kl', '0.015', '--n-epochs', '6', '--ent-coef', '0.005',",
            "    '--workers', str(WORKERS), '--work', f'/content/ft2_work_ft12_{SEED}', '--out', str(OUT_RUN),",
            "])",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'select-eval',",
            "    '--train-dir', str(OUT_RUN), '--regime', 'all12', '--split', 'poc_screen',",
            "    '--marks', '48', '88', '120', '--seeds', '42', '--tail-weight', '0.25',",
            "    '--workers', str(WORKERS), '--work', f'/content/ft2_sel_ft12_{SEED}',",
            "])",
        ]),
        _code([
            "# 5. 선정된 최적판 dev_eval 230판 평가 (① 무쉴드 +PET, ~75분)",
            "sel = json.loads((OUT_RUN / 'eval_poc_screen' / 'selection.json').read_text())",
            "best_m = int(sel['best_mark'])",
            "BEST_MARK_DIR = OUT_RUN / 'marks' / f'e{best_m}'",
            "OUT_EVAL = OUT_RUN / 'eval12_dev_eval'",
            "OUT_EVAL.mkdir(parents=True, exist_ok=True)",
            "print(f'Selected best mark: e{best_m} (tail_weight=0.25) -> Evaluating dev_eval 230 runs (unshielded + PET)')",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'eval-mark',",
            "    '--mark-dir', str(BEST_MARK_DIR), '--regime', 'all12', '--split', 'dev_eval',",
            "    '--seeds', '42', '43', '44', '45', '46', '--workers', str(WORKERS), '--record-pet',",
            "    '--work', f'/content/ft2_eval_ft12_{SEED}', '--out', str(OUT_EVAL),",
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
            "    '--work', f'/content/ft2_eval_ft12_sh_{SEED}', '--out', str(OUT_SH),",
            "])",
        ]),
        _code([
            "# 7. Step 2-C 종합 비교표 자동 갱신",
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


def make_scratch12_stab_notebook(filename: str) -> Path:
    cells = [
        _md([
            "# FT2 Step 2-C (4/4) — 공정 대조군: 12곳 처음부터 안정화 GNN 학습 (250판, seed 42)",
            "",
            "- **실험 목적 (공정 절제 대조군)**: 1~3번 노트북과 **완전히 동일한 안정화 레시피**(`11일 평일 피크 강화 train_peak` + `Cosine LR 감쇠` + `batch 256` + `n_epochs=6` + `최악 10% 복합 선정`)를 적용하되, 사전학습 없이 **백지(Scratch)에서 12곳 250판**을 학습함.",
            "- **답하는 질문 2가지**: ① 안정화 레시피만으로 Step 2-B의 `09-28 08시` 폭주가 잡히는지, ② 동일 안정화 레시피에서도 **4→12 이어 학습(120판)**이 **12곳 처음부터 학습(250판)**과 동등 이상인지(`EQ12FT` 설욕 확정).",
            "- **실행 방법**: 런타임 유형 **[CPU + 높은 RAM]** → **런타임 → 모두 실행** (총 약 5.8~6.2시간, 자동 이어받기).",
        ]),
        _code(COMMON_CELL_1),
        _code(COMMON_CELL_2),
        _code([
            "# 3. 빠른 실SUMO 스모크 점검 (~40초)",
            "STEP2C_ROOT = DRIVE / 'ft2_step2c'",
            "STEP2B_ROOT = DRIVE / 'ft2_step2b'",
            "STEP2A_ROOT = DRIVE / 'ft2_step2a'",
            "STEP1_ROOT = DRIVE / 'ft2_step1'",
            "STEP2C_ROOT.mkdir(parents=True, exist_ok=True)",
            "OUT_RUN = STEP2C_ROOT / 'gnn_scratch12_stab_250_s42'",
            "OUT_RUN.mkdir(parents=True, exist_ok=True)",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'train',",
            "    '--arch', 'gnn', '--regime', 'all12', '--seed', '42',",
            "    '--train-split', 'train_peak',",
            "    '--episodes', '2', '--per-update', '2', '--warmup', '1', '--marks', '2',",
            "    '--actor-lr', '3e-4', '--critic-lr', '3e-4', '--lr-schedule', 'cosine', '--min-lr-ratio', '0.10',",
            "    '--batch-size', '256', '--target-kl', '0.02', '--n-epochs', '6', '--ent-coef', '0.005',",
            "    '--until-s', '300', '--workers', '2',",
            "    '--work', '/content/ft2_smoke_scr12', '--out', '/tmp/ft2_smoke_scr12',",
            "])",
            "print('=== 스모크 통과! 12곳 안정화 처음부터 학습(250판) 시작 ===')",
        ]),
        _code([
            "# 4. 12곳 안정화 처음부터 GNN 250판 학습 (~4.3시간) + 최악 10% 복합 기준 최적판 선정 (~25분)",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'train',",
            "    '--arch', 'gnn', '--regime', 'all12', '--seed', '42',",
            "    '--train-split', 'train_peak',",
            "    '--episodes', '250', '--per-update', '8', '--warmup', '2', '--marks', '100', '150', '200', '250',",
            "    '--actor-lr', '3e-4', '--critic-lr', '3e-4', '--lr-schedule', 'cosine', '--min-lr-ratio', '0.10',",
            "    '--batch-size', '256', '--target-kl', '0.02', '--n-epochs', '6', '--ent-coef', '0.005',",
            "    '--workers', str(WORKERS), '--work', '/content/ft2_work_scr12_stab', '--out', str(OUT_RUN),",
            "])",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'select-eval',",
            "    '--train-dir', str(OUT_RUN), '--regime', 'all12', '--split', 'poc_screen',",
            "    '--marks', '100', '150', '200', '250', '--seeds', '42', '--tail-weight', '0.25',",
            "    '--workers', str(WORKERS), '--work', '/content/ft2_sel_scr12_stab',",
            "])",
        ]),
        _code([
            "# 5. 최적판 dev_eval 230판 평가 (+PET, ~75분)",
            "sel = json.loads((OUT_RUN / 'eval_poc_screen' / 'selection.json').read_text())",
            "best_m = int(sel['best_mark'])",
            "OUT_EVAL = OUT_RUN / 'eval12_dev_eval'",
            "OUT_EVAL.mkdir(parents=True, exist_ok=True)",
            "print(f'Selected best scratch-stabilized mark: e{best_m} -> dev_eval 230 runs')",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'eval-mark',",
            "    '--mark-dir', str(OUT_RUN / 'marks' / f'e{best_m}'), '--regime', 'all12', '--split', 'dev_eval',",
            "    '--seeds', '42', '43', '44', '45', '46', '--workers', str(WORKERS), '--record-pet',",
            "    '--work', '/content/ft2_eval_scr12_stab', '--out', str(OUT_EVAL),",
            "])",
        ]),
        _code([
            "# 6. Step 2-C 전체 최종 비교표 생성",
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
        make_ft12_notebook(
            "FT2_Step2C_1_FT12_s42.ipynb",
            "FT2 Step 2-C (1/4) — 4→12 커리큘럼 이어 학습 GNN (120판, seed 42 + 쉴드)",
            seed=42,
            init_rel_drive="ft2_step1/gnn_poc4_all_s42/marks/e200",
            est_hours="4.8~5.2시간",
        ),
        make_ft12_notebook(
            "FT2_Step2C_2_FT12_s43.ipynb",
            "FT2 Step 2-C (2/4) — 4→12 커리큘럼 이어 학습 GNN (120판, seed 43 + 쉴드)",
            seed=43,
            init_rel_drive="ft2_step2b/gnn_poc4_all_s43/marks/e250",
            est_hours="4.8~5.2시간",
        ),
        make_ft12_notebook(
            "FT2_Step2C_3_FT12_s44.ipynb",
            "FT2 Step 2-C (3/4) — 4→12 커리큘럼 이어 학습 GNN (120판, seed 44 + 쉴드)",
            seed=44,
            init_rel_drive="ft2_step2b/gnn_poc4_all_s44/marks/e200",
            est_hours="4.8~5.2시간",
        ),
        make_scratch12_stab_notebook("FT2_Step2C_4_Scratch12_Stab_s42.ipynb"),
    ]
    for p in paths:
        print(f"Generated & AST-verified {p.relative_to(PROJECT)} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
