"""Generate the 4 zero-edit Step 1 Colab Pro+ notebooks (MLP, Attention, GNN, Baselines+Compare)."""
from __future__ import annotations

import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
NB_DIR = PROJECT / "notebooks"


def _md(lines: list[str]) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in lines[:-1]] + [lines[-1]]}


def _code(lines: list[str]) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in lines[:-1]] + [lines[-1]],
    }


def _wrap(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


COMMON_CELL_1 = [
    "# 1. Drive 마운트 + GitHub 최신 코드 동기화 + EQ12 동일 버전 패키지(eclipse-sumo==1.27.1) 설치",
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
    "EXPECTED = {'numpy': '2.1.3', 'eclipse-sumo': '1.27.1', 'sumo-rl': '1.4.5'}",
    "def _ver(pkg):",
    "    try:",
    "        return importlib.metadata.version(pkg)",
    "    except importlib.metadata.PackageNotFoundError:",
    "        return None",
    "",
    "if {k: _ver(k) for k in EXPECTED} != EXPECTED:",
    "    run_cmd([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'])",
    "    run_cmd([sys.executable, '-m', 'pip', 'install', '-q', 'numpy==2.1.3', 'eclipse-sumo==1.27.1', 'scipy'])",
    "import torch",
    "WORKERS = max(1, min(8, os.cpu_count() or 1))",
    "print('Versions:', {k: _ver(k) for k in EXPECTED}, '| torch:', torch.__version__, '| CPU cores:', os.cpu_count(), '| WORKERS:', WORKERS)",
    "if (os.cpu_count() or 1) < 8:",
    "    print('⚠️ 주의: CPU 코어가 8개 미만입니다. 런타임 유형에서 [CPU + 높은 RAM]을 고르면 훨씬 빠릅니다.')",
]

COMMON_CELL_2 = [
    "# 2. Drive에서 비추적 원본 데이터(data/, safety/, pet/, network12) 추출 + FT2 단위 테스트 20종 통과 검증",
    "import json",
    "",
    "BASE_ZIP = DRIVE / 'FutureTraffic_EQ12FINAL.zip'",
    "NET12_ZIP = DRIVE / 'FutureTraffic_network12.zip'",
    "assert BASE_ZIP.exists() and NET12_ZIP.exists(), f'Drive 묶음 누락: {BASE_ZIP}, {NET12_ZIP}'",
    "",
    "KEEP_PREFIXES = ('data/', 'results/explore/eq12_20261118/safety/', 'results/explore/eq12_20261118/pet/')",
    "n_base = 0",
    "with zipfile.ZipFile(BASE_ZIP) as z:",
    "    for name in z.namelist():",
    "        if name.startswith(KEEP_PREFIXES) and not name.endswith('/'):",
    "            dst = REPO / name",
    "            if not dst.exists():",
    "                dst.parent.mkdir(parents=True, exist_ok=True)",
    "                dst.write_bytes(z.read(name))",
    "                n_base += 1",
    "print(f'Extracted {n_base} base data/safety files from EQ12FINAL zip')",
    "",
    "with zipfile.ZipFile(NET12_ZIP) as z:",
    "    z.extractall(REPO)",
    "m12 = json.loads((REPO / 'network12_manifest.json').read_text())",
    "assert m12['network12_fingerprint'] == '711875f6c939', f\"12개 지도 지문 불일치: {m12['network12_fingerprint']}\"",
    "print(f\"Verified network12 ({len(m12['files'])} files, fp={m12['network12_fingerprint']})\")",
    "",
    "run_cmd([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_ft2_*.py', '-v'])",
]


def make_model_notebook(filename: str, title: str, desc: str, arch: str, seed: int = 42) -> Path:
    cells = [
        _md([
            f"# {title}",
            "",
            f"- **모델**: `{arch}` — {desc}",
            "- **실행 방법**: 코드 수정 전혀 필요 없음. 런타임 유형 **[CPU + 높은 RAM]** 선택 후 **런타임 → 모두 실행**만 누르면 됨.",
            "- **수행 순서**: ① 40초 실SUMO 스모크 점검 → ② **시험 A (`poc4_zero`)** 3곳 학습 250판 + 미학습·번호반전 `204822` 0판 바로 붙이기 평가 → ③ **시험 B (`poc4_all`)** 4곳 직결 구간 전체 학습 250판 + 평가.",
            "- **예상 소요**: CPU 8코어 기준 총 **약 5~5.5시간** (끊겨도 다시 **모두 실행** 누르면 마지막 체크포인트/완료 판부터 자동 재개).",
        ]),
        _code(COMMON_CELL_1),
        _code(COMMON_CELL_2),
        _code([
            "# 3. 빠른 실SUMO 스모크 점검 (~40초) — 문제 있으면 본 학습 전에 즉시 중단",
            f"ARCH = '{arch}'",
            f"SEED = {seed}",
            "STEP1_ROOT = DRIVE / 'ft2_step1'",
            "STEP1_ROOT.mkdir(parents=True, exist_ok=True)",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'train',",
            "    '--arch', ARCH, '--regime', 'poc4_zero', '--seed', str(SEED),",
            "    '--episodes', '2', '--per-update', '2', '--warmup', '1', '--marks', '2',",
            "    '--until-s', '300', '--workers', '2',",
            "    '--work', f'/content/ft2_smoke_{ARCH}', '--out', f'/tmp/ft2_smoke_{ARCH}',",
            "])",
            "print('=== 스모크 점검 통과! 본 학습을 시작합니다 ===')",
        ]),
        _code([
            "# 4. 시험 A (poc4_zero): 3곳 학습 250판 -> 미학습·번호반전 204822 포함 4곳 0판 바로 붙이기 평가",
            "OUT_A = STEP1_ROOT / f'{ARCH}_poc4_zero_s{SEED}'",
            "OUT_A.mkdir(parents=True, exist_ok=True)",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'train',",
            "    '--arch', ARCH, '--regime', 'poc4_zero', '--seed', str(SEED),",
            "    '--train-split', 'poc_train', '--episodes', '250',",
            "    '--marks', '50', '100', '150', '200', '250',",
            "    '--workers', str(WORKERS), '--work', f'/content/ft2_work_{ARCH}_zero', '--out', str(OUT_A),",
            "])",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'select-eval',",
            "    '--train-dir', str(OUT_A), '--regime', 'poc4_zero', '--split', 'poc_screen',",
            "    '--marks', '100', '150', '200', '250', '--seeds', '42', '43', '44',",
            "    '--workers', str(WORKERS), '--work', f'/content/ft2_eval_{ARCH}_zero',",
            "])",
        ]),
        _code([
            "# 5. 시험 B (poc4_all): 4곳 직결 구간 전체 동시 학습 250판 + 평가 (이웃 GNN 통신 효과 검증)",
            "OUT_B = STEP1_ROOT / f'{ARCH}_poc4_all_s{SEED}'",
            "OUT_B.mkdir(parents=True, exist_ok=True)",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'train',",
            "    '--arch', ARCH, '--regime', 'poc4_all', '--seed', str(SEED),",
            "    '--train-split', 'poc_train', '--episodes', '250',",
            "    '--marks', '50', '100', '150', '200', '250',",
            "    '--workers', str(WORKERS), '--work', f'/content/ft2_work_{ARCH}_all', '--out', str(OUT_B),",
            "])",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'select-eval',",
            "    '--train-dir', str(OUT_B), '--regime', 'poc4_all', '--split', 'poc_screen',",
            "    '--marks', '100', '150', '200', '250', '--seeds', '42', '43', '44',",
            "    '--workers', str(WORKERS), '--work', f'/content/ft2_eval_{ARCH}_all',",
            "])",
        ]),
        _code([
            "# 6. 중간/최종 비교표 업데이트 (다른 모델 완료 여부에 따라 현재까지 완료된 결과 자동 집계)",
            "run_cmd([sys.executable, 'src/ft2/step1_compare.py', '--step1-root', str(STEP1_ROOT), '--split', 'poc_screen', '--seed', str(SEED)])",
        ]),
    ]
    out_path = NB_DIR / filename
    out_path.write_text(json.dumps(_wrap(cells), ensure_ascii=False, indent=1) + "\n")
    return out_path


def make_baselines_compare_notebook(filename: str) -> Path:
    cells = [
        _md([
            "# FT2 Step 1 (4/4) — 4곳 PoC 기준선(고정신호·단순제어) 평가 및 Gate 1 비교표 생성",
            "",
            "- **역할**: 4곳 PoC 구간(`cluster ↔ 204820 ↔ 204822 ↔ 201293`)의 공정 비교용 기준선 2종(`fixc`, `queue_first`, 각 42판)을 실행하고, 1~3번 노트북(MLP·Attention·GNN)과 합쳐 최종 **Step 1 Gate 1 비교표**를 생성함.",
            "- **실행 방법**: 런타임 유형 **[CPU + 높은 RAM]** → **런타임 → 모두 실행** (기준선 평가 약 35~40분).",
            "- **팁**: 1·2·3번 노트북과 동시에 켜두시면 기준선은 40분 만에 끝나고, 나중에 1~3번이 모두 끝난 뒤 5번 셀만 한 번 더 누르셔도 됩니다.",
        ]),
        _code(COMMON_CELL_1),
        _code(COMMON_CELL_2),
        _code([
            "# 3. 4곳 PoC 고정신호(fixc) 기준선 (poc_screen 14조각 x 3 seeds = 42판, 약 18분)",
            "STEP1_ROOT = DRIVE / 'ft2_step1'",
            "OUT_FIXC = STEP1_ROOT / 'baseline_fixc_poc_screen'",
            "OUT_FIXC.mkdir(parents=True, exist_ok=True)",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'eval-baseline',",
            "    '--policy', 'fixc', '--regime', 'poc4_all', '--split', 'poc_screen',",
            "    '--seeds', '42', '43', '44', '--workers', str(WORKERS),",
            "    '--work', '/content/ft2_work_fixc', '--out', str(OUT_FIXC),",
            "])",
        ]),
        _code([
            "# 4. 4곳 PoC 단순 제어(Queue-First) 기준선 (poc_screen 42판, 약 18분)",
            "OUT_QF = STEP1_ROOT / 'baseline_queue_first_poc_screen'",
            "OUT_QF.mkdir(parents=True, exist_ok=True)",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'eval-baseline',",
            "    '--policy', 'queue_first', '--regime', 'poc4_all', '--split', 'poc_screen',",
            "    '--seeds', '42', '43', '44', '--workers', str(WORKERS),",
            "    '--work', '/content/ft2_work_qf', '--out', str(OUT_QF),",
            "])",
        ]),
        _code([
            "# 5. Step 1 Gate 1 종합 비교표 생성 (MLP vs Attention vs GNN vs 고정신호 vs Queue-First)",
            "run_cmd([sys.executable, 'src/ft2/step1_compare.py', '--step1-root', str(STEP1_ROOT), '--split', 'poc_screen', '--seed', '42'])",
        ]),
    ]
    out_path = NB_DIR / filename
    out_path.write_text(json.dumps(_wrap(cells), ensure_ascii=False, indent=1) + "\n")
    return out_path


def main() -> int:
    paths = [
        make_model_notebook(
            "FT2_Step1_1_MLP.ipynb",
            "FT2 Step 1 (1/4) — 기존 68칸 공유 MLP (4곳 PoC 비교 기준)",
            "교차로 ID 없는 기존 68칸 공유 MLP (EQ12UN 동일 구조)",
            arch="mlp",
        ),
        make_model_notebook(
            "FT2_Step1_2_Attention.ipynb",
            "FT2 Step 1 (2/4) — 버전 1: 현시 카드 Attention + 하류 점유 (통신 없음)",
            "순서 무관(Permutation-Equivariant) 현시 카드 Self-Attention + 하류 100m 점유율",
            arch="attn",
        ),
        make_model_notebook(
            "FT2_Step1_3_GNN.ipynb",
            "FT2 Step 1 (3/4) — 버전 2: 현시 카드 Attention + 이웃 GNN 통신",
            "현시 카드 Self-Attention + 도로 그래프 1-hop 방향성 이웃 GNN 메시지 패싱",
            arch="gnn",
        ),
        make_baselines_compare_notebook("FT2_Step1_4_Baselines_Compare.ipynb"),
    ]
    for p in paths:
        nb = json.loads(p.read_text())
        print(f"Generated {p.relative_to(PROJECT)} ({len(nb['cells'])} cells, {p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
