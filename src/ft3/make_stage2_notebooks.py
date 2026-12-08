"""Generate 3 zero-edit FT3 Stage 2-A Colab Pro+ notebooks for the 12-TLS 1-Factor Ablation Ladder.

Designed for 3 parallel Colab Pro+ [CPU + High-RAM] runtimes (`libsumo==1.27.1` + shared local handover snapshot cache):
1. `FT3_Stage2A_1_MLP_Attn.ipynb`:
   - A0 (`mlp`), A1 (`attn --no-downstream`), A2 (`attn` + downstream 100m) — 250ep each, `seed=42`.
2. `FT3_Stage2A_2_GNN_Ladder.ipynb`:
   - A3 (`gnn_legacy`), A4 (`dir_gnn` local), A5 (`dir_gnn --coop-alpha 0.25 --collision-penalty 0.5 --ctde-critic`) — 250ep each, `seed=42`.
3. `FT3_Stage2A_3_CoLight_Alpha.ipynb`:
   - B_ext (`colight` Wei et al. CIKM 2019), A5+ (`dir_gnn --coop-alpha 0.50 --collision-penalty 0.5 --ctde-critic`) — 250ep each, `seed=42`.

All 3 notebooks share identical FT3 stabilized PPO settings, complete 13-day rules v2, PopArt value normalization,
tail-weighted `poc_screen` selection (`tail_weight=0.25`), and auto-update `stage2a_ablation_{screen,dev_eval}.md`.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

from ft2.make_step1_notebooks import _code, _md, _wrap  # noqa: E402
from ft3.make_stage0_notebook import FT3_COMMON_CELL_1, FT3_COMMON_CELL_2  # noqa: E402

NB_DIR = PROJECT / "notebooks"

STAGE2_CELL_2 = FT3_COMMON_CELL_2[:-1] + [
    "",
    "# FT3 Stage 0 & Stage 1 전체 단위 + 실SUMO(libsumo) 테스트 통과 확인",
    "run_cmd([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_ft3_*.py', '-v'])",
]


def _make_ladder_notebook(
    filename: str,
    title: str,
    subtitle: str,
    runs: list[tuple[str, str, list[str]]],
    est_hours: str,
) -> Path:
    run_list_lines = ["RUNS = ["]
    for run_key, arch, extra_flags in runs:
        run_list_lines.append(f"    ({run_key!r}, {arch!r}, {extra_flags!r}),")
    run_list_lines.append("]")

    cells = [
        _md([
            f"# {title}",
            "",
            f"- **담당 실험**: {subtitle}",
            "- **공통 조건 (1-Factor-at-a-Time 공정 통제)**: `libsumo==1.27.1` · 완전 13일 규칙(`ft3_rules_13d_v2.json`) · 12곳 `train_peak` 98조각 × 250판 · `seed=42` · PopArt · Cosine LR(`3e-4→3e-5`) · `batch=256` · `target_kl=0.02` · `tail_weight=0.25` 선정.",
            "- **컴퓨팅 절약**: 같은 런타임 안의 모델들이 `/content/ft3_snap_cache` 예열 스냅샷을 공유해 2·3번째 모델은 30분 예열을 100% 생략함.",
            "- **실행 방법**: 코드 수정 불필요. 런타임 유형 **[CPU + 높은 RAM]** → **런타임 → 모두 실행**.",
            f"- **예상 소요**: `libsumo` + 스냅샷 8워커 기준 약 **{est_hours}** (끊겨도 체크포인트·완료 판 자동 재개).",
        ]),
        _code(FT3_COMMON_CELL_1),
        _code(STAGE2_CELL_2),
        _code([
            "# 3. FT3 Stage 2-A 폴더 준비 + 모델별 250판 학습 → 최적판 선정 → screen(92판) & dev_eval(92판) 평가",
            "import json",
            "",
            "STAGE2_ROOT = DRIVE / 'ft3_stage2a'",
            "STAGE0_ROOT = DRIVE / 'ft3_stage0'",
            "STAGE2_ROOT.mkdir(parents=True, exist_ok=True)",
            "SNAP_CACHE = Path('/content/ft3_snap_cache')",
            "SNAP_CACHE.mkdir(parents=True, exist_ok=True)",
            "",
            *run_list_lines,
            "",
            "for run_key, arch, extra_flags in RUNS:",
            "    out_run = STAGE2_ROOT / run_key",
            "    out_run.mkdir(parents=True, exist_ok=True)",
            "    print(f'\\n================ [Stage 2-A] {run_key} (arch={arch}) ================', flush=True)",
            "    run_cmd([",
            "        sys.executable, 'src/ft3/ppo.py', 'train',",
            "        '--arch', arch, '--regime', 'all12', '--seed', '42',",
            "        '--train-split', 'train_peak', '--episodes', '250',",
            "        '--marks', '100', '150', '200', '250',",
            "        '--workers', str(WORKERS), '--backend', 'libsumo',",
            "        '--snap-cache', str(SNAP_CACHE),",
            "        '--work', f'/content/ft3_work_{run_key}',",
            "        '--out', str(out_run),",
            "        *extra_flags,",
            "    ])",
            "    run_cmd([",
            "        sys.executable, 'src/ft3/ppo.py', 'select',",
            "        '--train-dir', str(out_run), '--regime', 'all12', '--split', 'poc_screen',",
            "        '--marks', '100', '150', '200', '250', '--seed', '42', '--tail-weight', '0.25',",
            "        '--workers', str(WORKERS), '--backend', 'libsumo',",
            "        '--work', f'/content/ft3_sel_{run_key}',",
            "    ])",
            "    sel = json.loads((out_run / 'select_poc_screen' / 'selection.json').read_text())",
            "    best_m = int(sel['best_mark'])",
            "    best_dir = out_run / 'marks' / f'e{best_m}'",
            "    for sp in ('screen', 'dev_eval'):",
            "        eval_out = out_run / f'eval_{sp}'",
            "        eval_out.mkdir(parents=True, exist_ok=True)",
            "        print(f'--- Evaluating {run_key} e{best_m} on {sp} (92 runs, full warmup, 13d v2 rules) ---', flush=True)",
            "        run_cmd([",
            "            sys.executable, 'src/ft3/ppo.py', 'eval-mark',",
            "            '--mark-dir', str(best_dir), '--regime', 'all12', '--split', sp,",
            "            '--seeds', '42', '43', '--workers', str(WORKERS), '--backend', 'libsumo',",
            "            '--work', f'/content/ft3_eval_{run_key}_{sp}',",
            "            '--out', str(eval_out),",
            "        ])",
        ]),
        _code([
            "# 4. Stage 2-A 1-Factor 절제 비교표 자동 갱신",
            "cmd = [sys.executable, 'src/ft3/stage2_compare.py', '--stage2-root', str(STAGE2_ROOT)]",
            "if STAGE0_ROOT.exists():",
            "    cmd += ['--stage0-root', str(STAGE0_ROOT)]",
            "run_cmd(cmd)",
        ]),
    ]
    out_path = NB_DIR / filename
    nb = _wrap(cells)
    for i, c in enumerate(cells):
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]), filename=f"{filename}:cell{i}")
    out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return out_path


def main() -> int:
    paths = [
        _make_ladder_notebook(
            "FT3_Stage2A_1_MLP_Attn.ipynb",
            "FT3 Stage 2-A (1/3) — 12곳 1-Factor 사다리: A0(MLP) · A1(Attn 무하류) · A2(Attn+하류)",
            "A0(안정화 MLP) → A1(순수 Attention, 하류 제거) → A2(Attention + 하류 100m)",
            [
                ("A0_mlp_s42", "mlp", []),
                ("A1_attn_nods_s42", "attn", ["--no-downstream"]),
                ("A2_attn_ds_s42", "attn", []),
            ],
            "2.0~3.0시간",
        ),
        _make_ladder_notebook(
            "FT3_Stage2A_2_GNN_Ladder.ipynb",
            "FT3 Stage 2-A (2/3) — 12곳 1-Factor 사다리: A3(기존 GNN) · A4(Directional-GNN) · A5(+MARL/CTDE)",
            "A3(무방향 FT2-GNN) → A4(방향성 Phase-to-Phase GNN) → A5(Directional-GNN + 협조 0.25 + 안전페널티 + CTDE)",
            [
                ("A3_gnn_legacy_s42", "gnn_legacy", []),
                ("A4_dir_gnn_s42", "dir_gnn", []),
                ("A5_dir_gnn_marl25_s42", "dir_gnn", ["--coop-alpha", "0.25", "--collision-penalty", "0.5", "--ctde-critic"]),
            ],
            "2.5~3.5시간",
        ),
        _make_ladder_notebook(
            "FT3_Stage2A_3_CoLight_Alpha.ipynb",
            "FT3 Stage 2-A (3/3) — 외부 표준 RL(CoLight) & 협조 계수(α=0.50) 대조",
            "B_ext(CoLight CIKM 2019 외부 기준선) & A5+(Directional-GNN + 협조 0.50 + 안전페널티 + CTDE)",
            [
                ("B_colight_s42", "colight", []),
                ("A5_dir_gnn_marl50_s42", "dir_gnn", ["--coop-alpha", "0.50", "--collision-penalty", "0.5", "--ctde-critic"]),
            ],
            "1.8~2.5시간",
        ),
    ]
    for p in paths:
        print(f"Generated & AST-verified {p.relative_to(PROJECT)} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
