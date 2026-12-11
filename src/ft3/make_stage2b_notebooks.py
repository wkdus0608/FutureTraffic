"""Generate 3 zero-edit FT3 Stage 2-B Colab Pro+ notebooks for the 3-Seed Finalists & 2x2 Stress Showdown.

Designed for 3 parallel Colab Pro+ [CPU + High-RAM] (8 vCPU) runtimes (`libsumo==1.27.1` + shared snap cache):
1. `FT3_Stage2B_1_A1_3Seed.ipynb`:
   - Reuses `ft3_stage2a/A1_attn_nods_s42` for `dev_stress` (3 stress scenarios)
   - Trains & evaluates `A1_attn_nods_s43`, `A1_attn_nods_s44` (`arch=attn --no-downstream`)
2. `FT3_Stage2B_2_A4_3Seed.ipynb`:
   - Reuses `ft3_stage2a/A4_dir_gnn_s42` for `dev_stress` (3 stress scenarios)
   - Trains & evaluates `A4_dir_gnn_s43`, `A4_dir_gnn_s44` (`arch=dir_gnn`)
3. `FT3_Stage2B_3_A4nods_3Seed.ipynb`:
   - Trains & evaluates `A4_dir_gnn_nods_s42`, `s43`, `s44` (`arch=dir_gnn --no-downstream`)

All 3 notebooks share identical FT3 stabilized PPO settings, complete 13-day rules v2, PopArt,
`coop_alpha=0.0` (validated by Stage 2-A), `tail_weight=0.25` selection on `poc_screen`,
full `screen`/`dev_eval` (92 runs each), and 3 `dev_stress` suites (`sensor_drop20`,
`detector_blackout`, `demand_plus25`, 28 runs each), then auto-update `stage2b_3seed_summary.md`.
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
from ft3.make_stage0_notebook import FT3_COMMON_CELL_1  # noqa: E402
from ft3.make_stage2_notebooks import STAGE2_CELL_2  # noqa: E402

NB_DIR = PROJECT / "notebooks"
STRESS_LIST = ["sensor_drop20", "detector_blackout", "demand_plus25"]


def _make_stage2b_notebook(
    filename: str,
    title: str,
    subtitle: str,
    family: str,
    arch: str,
    extra_flags: list[str],
    train_seeds: list[int],
    reuse_s42_from_stage2a: bool,
    est_hours: str,
) -> Path:
    cells = [
        _md([
            f"# {title}",
            "",
            f"- **담당 실험**: {subtitle}",
            "- **공통 조건 (공정 3-Seed 통제)**: `libsumo==1.27.1` · 완전 13일 규칙 v2(`ft3_rules_13d_v2.json`) · `train_peak` 98조각 × 250판 · PopArt · `coop_alpha=0.0` · Cosine LR(`3e-4→3e-5`) · `tail_weight=0.25` 선정.",
            "- **평가 범위**: 정상 `screen`(92판) · `dev_eval`(92판) + 현실 스트레스 3종(`sensor_drop20`, `detector_blackout`, `demand_plus25`, 각 `dev_stress` 28판).",
            "- **실행 방법**: 코드 수정 불필요. 반드시 **[런타임 유형 변경 → CPU + 높은 RAM]** (`CPU: 8 | WORKERS: 8` 확인!) → **런타임 → 모두 실행**.",
            f"- **예상 소요**: CPU-8 + 공유 예열 스냅샷 기준 약 **{est_hours}** (끊겨도 체크포인트·완료 판 자동 재개).",
        ]),
        _code(FT3_COMMON_CELL_1),
        _code(STAGE2_CELL_2),
        _code([
            "# 3. FT3 Stage 2-B 폴더 준비 + 학습(해당 시드) → 최적판 선정 → 정상(screen/dev_eval) & 스트레스 3종 평가",
            "import json",
            "",
            "STAGE0_ROOT = DRIVE / 'ft3_stage0'",
            "STAGE2A_ROOT = DRIVE / 'ft3_stage2a'",
            "STAGE2B_ROOT = DRIVE / 'ft3_stage2b'",
            "STAGE2B_ROOT.mkdir(parents=True, exist_ok=True)",
            "SNAP_CACHE = Path('/content/ft3_snap_cache')",
            "SNAP_CACHE.mkdir(parents=True, exist_ok=True)",
            "",
            f"FAMILY = {family!r}",
            f"ARCH = {arch!r}",
            f"EXTRA_FLAGS = {extra_flags!r}",
            f"TRAIN_SEEDS = {train_seeds!r}",
            f"REUSE_S42 = {reuse_s42_from_stage2a!r}",
            f"STRESS_LIST = {STRESS_LIST!r}",
            "",
            "def run_stress_suite(run_key: str, best_dir: Path, out_run: Path):",
            "    for st in STRESS_LIST:",
            "        st_out = out_run / f'eval_dev_stress_{st}'",
            "        st_out.mkdir(parents=True, exist_ok=True)",
            "        print(f'--- Stress [{st}] {run_key} ({best_dir.name}, 28 runs) ---', flush=True)",
            "        run_cmd([",
            "            sys.executable, 'src/ft3/ppo.py', 'eval-mark',",
            "            '--mark-dir', str(best_dir), '--regime', 'all12', '--split', 'dev_stress',",
            "            '--stress', st, '--seeds', '42', '43',",
            "            '--workers', str(WORKERS), '--backend', 'libsumo',",
            "            '--work', f'/content/ft3_stress_{run_key}_{st}',",
            "            '--out', str(st_out),",
            "        ])",
            "",
            "# (A) 기존 Stage 2-A의 s42 모델이 있으면 학습/정상평가를 건너뛰고 스트레스 3종만 평가",
            "if REUSE_S42:",
            "    rk42 = f'{FAMILY}_s42'",
            "    src42 = STAGE2A_ROOT / rk42",
            "    assert (src42 / 'select_poc_screen' / 'selection.json').exists(), f'Stage 2-A s42 결과 누락: {src42}'",
            "    best_m42 = int(json.loads((src42 / 'select_poc_screen' / 'selection.json').read_text())['best_mark'])",
            "    best_dir42 = src42 / 'marks' / f'e{best_m42}'",
            "    out42 = STAGE2B_ROOT / rk42",
            "    out42.mkdir(parents=True, exist_ok=True)",
            "    print(f'\\n================ [Stage 2-B Reuse s42] {rk42} (e{best_m42}) ================', flush=True)",
            "    run_stress_suite(rk42, best_dir42, out42)",
            "",
            "# (B) 신규 시드 학습 → poc_screen 선정 → screen(92) / dev_eval(92) / stress 3종(28x3)",
            "for seed in TRAIN_SEEDS:",
            "    run_key = f'{FAMILY}_s{seed}'",
            "    out_run = STAGE2B_ROOT / run_key",
            "    out_run.mkdir(parents=True, exist_ok=True)",
            "    print(f'\\n================ [Stage 2-B Train] {run_key} (arch={ARCH}, seed={seed}) ================', flush=True)",
            "    run_cmd([",
            "        sys.executable, 'src/ft3/ppo.py', 'train',",
            "        '--arch', ARCH, '--regime', 'all12', '--seed', str(seed),",
            "        '--train-split', 'train_peak', '--episodes', '250',",
            "        '--marks', '100', '150', '200', '250',",
            "        '--workers', str(WORKERS), '--backend', 'libsumo',",
            "        '--snap-cache', str(SNAP_CACHE),",
            "        '--work', f'/content/ft3_work_{run_key}',",
            "        '--out', str(out_run),",
            "        *EXTRA_FLAGS,",
            "    ])",
            "    run_cmd([",
            "        sys.executable, 'src/ft3/ppo.py', 'select',",
            "        '--train-dir', str(out_run), '--regime', 'all12', '--split', 'poc_screen',",
            "        '--marks', '100', '150', '200', '250', '--seed', '42', '--tail-weight', '0.25',",
            "        '--workers', str(WORKERS), '--backend', 'libsumo',",
            "        '--work', f'/content/ft3_sel_{run_key}',",
            "    ])",
            "    best_m = int(json.loads((out_run / 'select_poc_screen' / 'selection.json').read_text())['best_mark'])",
            "    best_dir = out_run / 'marks' / f'e{best_m}'",
            "    for sp in ('screen', 'dev_eval'):",
            "        eval_out = out_run / f'eval_{sp}'",
            "        eval_out.mkdir(parents=True, exist_ok=True)",
            "        print(f'--- Eval [{sp}] {run_key} e{best_m} (92 runs, full warmup, 13d v2 rules) ---', flush=True)",
            "        run_cmd([",
            "            sys.executable, 'src/ft3/ppo.py', 'eval-mark',",
            "            '--mark-dir', str(best_dir), '--regime', 'all12', '--split', sp,",
            "            '--seeds', '42', '43', '--workers', str(WORKERS), '--backend', 'libsumo',",
            "            '--work', f'/content/ft3_eval_{run_key}_{sp}',",
            "            '--out', str(eval_out),",
            "        ])",
            "    run_stress_suite(run_key, best_dir, out_run)",
        ]),
        _code([
            "# 4. Stage 2-B 3-Seed 종합 비교표 및 95% 신뢰구간 자동 갱신",
            "cmd = [",
            "    sys.executable, 'src/ft3/stage2b_compare.py',",
            "    '--stage2b-root', str(STAGE2B_ROOT),",
            "    '--stage2a-root', str(STAGE2A_ROOT),",
            "]",
            "if STAGE0_ROOT.exists():",
            "    cmd += ['--stage0-root', str(STAGE0_ROOT)]",
            "run_cmd(cmd)",
            "print('=== FT3 Stage 2-B 완료! Drive ft3_stage2b/stage2b_3seed_summary.md 확인 ===')",
        ]),
    ]

    out_path = NB_DIR / filename
    nb = _wrap(cells)
    for i, c in enumerate(cells):
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]), filename=f"{filename}:cell{i}")
    out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return out_path


def build_stage2b_notebooks() -> list[Path]:
    specs = [
        (
            "FT3_Stage2B_1_A1_3Seed.ipynb",
            "FT3 Stage 2-B (런타임 1/3) — A1 안정화 Attention (하류 없음) 3-Seed + 스트레스 대조군",
            "`A1_attn_nods` `s43, s44` 학습·평가 + `s42~44` 3-Seed 스트레스 3종 (공정한 12곳 안정화 Attention 대조군 확정)",
            "A1_attn_nods",
            "attn",
            ["--no-downstream"],
            [43, 44],
            True,
            "5.0~5.5시간",
        ),
        (
            "FT3_Stage2B_2_A4_3Seed.ipynb",
            "FT3 Stage 2-B (런타임 2/3) — A4 Directional-GNN (+하류 100m) 3-Seed + 스트레스",
            "`A4_dir_gnn` `s43, s44` 학습·평가 + `s42~44` 3-Seed 스트레스 3종",
            "A4_dir_gnn",
            "dir_gnn",
            [],
            [43, 44],
            True,
            "5.5~6.3시간",
        ),
        (
            "FT3_Stage2B_3_A4nods_3Seed.ipynb",
            "FT3 Stage 2-B (런타임 3/3) — A4_nods Directional-GNN (하류 없음) 3-Seed + 스트레스",
            "`A4_dir_gnn_nods` `s42, s43, s44` 3-Seed 전체 학습·평가 + 스트레스 3종 (순수 방향성 GNN 통신 2×2 절제 완성)",
            "A4_dir_gnn_nods",
            "dir_gnn",
            ["--no-downstream"],
            [42, 43, 44],
            False,
            "7.5~8.5시간",
        ),
    ]
    return [_make_stage2b_notebook(*spec) for spec in specs]


def main() -> int:
    for p in build_stage2b_notebooks():
        print(f"Generated & AST-verified {p.relative_to(PROJECT)} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
