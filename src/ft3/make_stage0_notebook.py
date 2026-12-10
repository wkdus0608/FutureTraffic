"""Generate the zero-edit FT3 Stage 0 Colab Pro+ notebook (`notebooks/FT3_Stage0_Bench_Tune_Baselines.ipynb`).

Runs on Colab Pro+ [CPU + High-RAM]:
1. Installs `libsumo==1.27.1` alongside `eclipse-sumo==1.27.1` and verifies FT3 Stage 0 unit + SUMO equivalence tests.
2. Benchmarks legacy `eq12_run` (TraCI) vs `ft3.sim_fast` (TraCI / libsumo / handover snapshot) on full 60-min peak `20220823 08h`.
3. Grid-tunes `CalibratedActuated` and `WeightedMaxPressure` / `HysteresisQF` strictly on `poc_screen` under 100% leak-free 13-day rules (`config/ft3_rules_13d_v2.json`).
4. Evaluates all 7 non-learning baselines on `screen` and `dev_eval` under strict 13-day rules and writes comparison reports.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

from ft2.make_step1_notebooks import COMMON_CELL_2, _code, _md, _wrap  # noqa: E402

NB_DIR = PROJECT / "notebooks"

FT3_COMMON_CELL_1 = [
    "# 1. Drive 마운트 + GitHub 최신 동기화 + eclipse-sumo==1.27.1 & 고속 libsumo==1.27.1 설치",
    "from google.colab import drive",
    "from pathlib import Path",
    "import importlib.metadata, os, subprocess, sys, zipfile",
    "",
    "def run_cmd(cmd):",
    "    cmd = [str(x) for x in cmd]",
    "    print('$', ' '.join(cmd), flush=True)",
    "    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)",
    "    for line in p.stdout:",
    "        print(line, end='', flush=True)",
    "    rc = p.wait()",
    "    if rc != 0:",
    "        raise RuntimeError(f'명령 실패 (exit={rc}): {\" \".join(cmd)}')",
    "",
    "drive.mount('/content/drive')",
    "DRIVE = Path('/content/drive/MyDrive/FutureTraffic')",
    "REPO = Path('/content/FutureTraffic')",
    "if not REPO.exists():",
    "    run_cmd(['git', 'clone', 'https://github.com/wkdus0608/FutureTraffic.git', REPO])",
    "else:",
    "    run_cmd(['git', '-C', REPO, 'pull', '--ff-only'])",
    "os.chdir(REPO)",
    "",
    "os.environ['FOCUSED_RULESET'] = 'pet1'",
    "os.environ['FOCUSED_NORTH_EXT'] = '240'",
    "",
    "EXPECTED = {'numpy': '2.1.3', 'eclipse-sumo': '1.27.1', 'libsumo': '1.27.1', 'sumo-rl': '1.4.5'}",
    "def _ver(pkg):",
    "    try:",
    "        return importlib.metadata.version(pkg)",
    "    except importlib.metadata.PackageNotFoundError:",
    "        return None",
    "",
    "if {k: _ver(k) for k in EXPECTED} != EXPECTED:",
    "    run_cmd([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'])",
    "    run_cmd([sys.executable, '-m', 'pip', 'install', '-q', 'numpy==2.1.3', 'eclipse-sumo==1.27.1', 'libsumo==1.27.1', 'scipy'])",
    "",
    "import libsumo, torch",
    "CPU_N = os.cpu_count() or 1",
    "WORKERS = max(1, min(8, CPU_N))",
    "print('Versions:', {k: _ver(k) for k in EXPECTED}, '| libsumo OK | torch:', torch.__version__, '| CPU:', CPU_N, '| WORKERS:', WORKERS)",
    "if CPU_N < 4:",
    "    print('⚠️ 주의: 현재 런타임 CPU가 2코어입니다! [런타임 → 런타임 유형 변경 → CPU + 높은 RAM]으로 바꾸면 약 4~8배 빠릅니다!')",
]

FT3_COMMON_CELL_2 = COMMON_CELL_2[:-1] + [
    "",
    "# FT3 Stage 0 단위 + 실SUMO(libsumo) 동등성 테스트 통과 확인",
    "run_cmd([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_ft3_stage0.py', '-v'])",
]


def build_stage0_notebook(filename: str = "FT3_Stage0_Bench_Tune_Baselines.ipynb") -> Path:
    cells = [
        _md([
            "# FT3 Stage 0 — `libsumo` 고속 엔진 벤치마크 · 13일 엄격 규칙 · 비학습 기준선 보정/평가",
            "",
            "- **목적**:",
            "  1. Linux `libsumo==1.27.1` + `sumo-rl` 우회 + 예열 스냅샷 캐싱의 **정확한 수치 동등성**과 **실측 가속 배수**를 검증.",
            "  2. 100% 누수 없는 13일 규칙(`config/ft3_rules_13d_v2.json` — 최소녹색·횡단보도·차량최대대기·전적색 4종 전원 13일 기준) 하에서 **보정 감응식(`CalibratedActuated`)** 및 **차로가중 Max-Pressure + 히스테리시스(`WeightedMP` / `HysteresisQF`)**를 `poc_screen`에서만 튜닝.",
            "  3. 전체 비학습 기준선 7종을 `screen`과 `dev_eval`에서 평가해 FT3 Stage 2~5의 공정한 출발선을 확정.",
            "- **실행 방법**: 코드 수정 불필요. 런타임 유형 **[CPU + 높은 RAM]** → **런타임 → 모두 실행**.",
            "- **예상 소요**: `libsumo` 8워커 기준 약 **1.5~2.5시간** (끊겨도 완료 판 자동 건너뜀).",
        ]),
        _code(FT3_COMMON_CELL_1),
        _code(FT3_COMMON_CELL_2),
        _code([
            "# 3. 풀 60분 첨두 조각(20220823 08시) 속도·동등성 벤치마크 (legacy TraCI vs ft3 TraCI vs libsumo vs snapshot)",
            "STAGE0_ROOT = DRIVE / 'ft3_stage0'",
            "STAGE0_ROOT.mkdir(parents=True, exist_ok=True)",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft3/baselines.py', 'bench',",
            "    '--date', '20220823', '--hour', '8', '--seed', '42',",
            "    '--work', '/content/ft3_bench',",
            "    '--out', str(STAGE0_ROOT / 'stage0_benchmark.json'),",
            "])",
        ]),
        _code([
            "# 4. 엄격 13일 규칙 하에서 CalibratedActuated(9조합) & WeightedMP/HysteresisQF(16조합) 튜닝 (poc_screen 전용, 누수 0%)",
            "run_cmd([",
            "    sys.executable, 'src/ft3/baselines.py', 'tune',",
            "    '--split', 'poc_screen', '--seeds', '42', '43',",
            "    '--workers', str(WORKERS), '--backend', 'libsumo',",
            "    '--work', '/content/ft3_tune',",
            "    '--out', str(STAGE0_ROOT),",
            "])",
        ]),
        _code([
            "# 5. 전체 비학습 기준선 7종 평가 — screen(92판/정책) & dev_eval(92판/정책, 배출 포함)",
            "for split_name, extra in [('screen', []), ('dev_eval', ['--emissions'])]:",
            "    print(f'=== Evaluating all 7 Stage 0 baselines on {split_name} (13d v2 rules) ===', flush=True)",
            "    run_cmd([",
            "        sys.executable, 'src/ft3/baselines.py', 'eval-suite',",
            "        '--split', split_name, '--seeds', '42', '43',",
            "        '--workers', str(WORKERS), '--backend', 'libsumo',",
            "        '--tuning-json', str(STAGE0_ROOT / 'stage0_tuning.json'),",
            "        '--work', f'/content/ft3_eval_{split_name}',",
            "        '--out', str(STAGE0_ROOT),",
            "        *extra,",
            "    ])",
            "print('=== FT3 Stage 0 완료! Drive ft3_stage0/ 결과 파일 확인 ===')",
        ]),
    ]
    return _write_verified_nb(filename, cells)


def _write_verified_nb(filename: str, cells: list[dict]) -> Path:
    out_path = NB_DIR / filename
    nb = _wrap(cells)
    for i, c in enumerate(cells):
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]), filename=f"{filename}:cell{i}")
    out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return out_path


def build_stage0_resume_notebooks() -> list[Path]:
    """Generate 2 parallel resume notebooks to finish Stage 0 eval-suite ~8x faster on 2x CPU-8 runtimes.

    Skips already-completed bench/tune and already-finished `.json.gz` runs automatically:
    - Part 1: `screen` (`hysteresis_qf`, `weighted_mp`) + `dev_eval` (`fixc`, `actuated_legacy`, `actuated_cal`)
    - Part 2: `dev_eval` (`queue_first`, `max_pressure_legacy`, `hysteresis_qf`, `weighted_mp`)
    """
    specs = [
        (
            "FT3_Stage0_Resume_Part1.ipynb",
            "FT3 Stage 0 병렬 이어달리기 (Part 1/2)",
            "`screen` 남은 2종(`hysteresis_qf`, `weighted_mp`) 마무리 + `dev_eval` 전반 3종(`fixc`, `actuated_legacy`, `actuated_cal`)",
            [
                ("screen", ["hysteresis_qf", "weighted_mp"], []),
                ("dev_eval", ["fixc", "actuated_legacy", "actuated_cal"], ["--emissions"]),
            ],
            "1.5~2.0시간",
        ),
        (
            "FT3_Stage0_Resume_Part2.ipynb",
            "FT3 Stage 0 병렬 이어달리기 (Part 2/2)",
            "`dev_eval` 후반 4종(`queue_first`, `max_pressure_legacy`, `hysteresis_qf`, `weighted_mp`)",
            [
                ("dev_eval", ["queue_first", "max_pressure_legacy", "hysteresis_qf", "weighted_mp"], ["--emissions"]),
            ],
            "1.5~2.0시간",
        ),
    ]

    out_paths: list[Path] = []
    for fname, title, desc, jobs, est in specs:
        job_lines = ["JOBS = ["]
        for sp, pols, extra in jobs:
            job_lines.append(f"    ({sp!r}, {pols!r}, {extra!r}),")
        job_lines.append("]")

        cells = [
            _md([
                f"# {title}",
                "",
                f"- **담당 분량**: {desc}",
                "- **자동 재개**: 이미 Drive `ft3_stage0/`에 완료된 `bench`·`tune` 및 완료 `.json.gz` 판들은 100% 건너뛰고 남은 판만 실행합니다.",
                "- **병렬 안전**: Part 1과 Part 2는 서로 겹치는 정책이 없으며, 둘 다 끝나는 순간 7종 통합 비교표(`stage0_baselines_*.md`)가 자동 생성됩니다.",
                "- **실행 방법**: 코드 수정 불필요. 반드시 런타임 유형 **[CPU + 높은 RAM]** (8코어 확인!) → **런타임 → 모두 실행**.",
                f"- **예상 소요**: CPU 8코어(`WORKERS=8`) 기준 약 **{est}**.",
            ]),
            _code(FT3_COMMON_CELL_1),
            _code(FT3_COMMON_CELL_2),
            _code([
                "# 3. 남은 Stage 0 비학습 기준선 평가 실행 (완료 판 자동 건너뜀, 7종 완료 시 통합표 자동 생성)",
                "STAGE0_ROOT = DRIVE / 'ft3_stage0'",
                "STAGE2_ROOT = DRIVE / 'ft3_stage2a'",
                "assert (STAGE0_ROOT / 'stage0_tuning.json').exists(), 'stage0_tuning.json이 Drive에 없습니다!'",
                "",
                *job_lines,
                "",
                "for split_name, pols, extra in JOBS:",
                "    print(f'\\n=== [Stage 0 Resume] split={split_name} policies={pols} (WORKERS={WORKERS}) ===', flush=True)",
                "    run_cmd([",
                "        sys.executable, 'src/ft3/baselines.py', 'eval-suite',",
                "        '--split', split_name, '--seeds', '42', '43',",
                "        '--workers', str(WORKERS), '--backend', 'libsumo',",
                "        '--policies', *pols,",
                "        '--tuning-json', str(STAGE0_ROOT / 'stage0_tuning.json'),",
                "        '--work', f'/content/ft3_eval_{split_name}',",
                "        '--out', str(STAGE0_ROOT),",
                "        *extra,",
                "    ])",
                "",
                "# Stage 2-A 비교표에 고정신호 대비 % 자동 반영 (통합표 완성된 split만)",
                "if STAGE2_ROOT.exists() and ((STAGE0_ROOT / 'stage0_baselines_screen.json').exists() or (STAGE0_ROOT / 'stage0_baselines_dev_eval.json').exists()):",
                "    run_cmd([",
                "        sys.executable, 'src/ft3/stage2_compare.py',",
                "        '--stage2-root', str(STAGE2_ROOT),",
                "        '--stage0-root', str(STAGE0_ROOT),",
                "    ])",
                "print('=== 완료! Drive ft3_stage0/ 결과 확인 ===')",
            ]),
        ]
        out_paths.append(_write_verified_nb(fname, cells))
    return out_paths


def main() -> int:
    p = build_stage0_notebook()
    print(f"Generated & AST-verified {p.relative_to(PROJECT)} ({p.stat().st_size} bytes)")
    for rp in build_stage0_resume_notebooks():
        print(f"Generated & AST-verified {rp.relative_to(PROJECT)} ({rp.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
