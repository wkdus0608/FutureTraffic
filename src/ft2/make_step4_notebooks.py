"""Generate the 3 zero-edit Step 4-A Colab Pro+ notebooks (fits 3-runtime cap cleanly).

All sealed blind-test evaluations run on `locked_test` (4 sealed dates x 23 hours = 92 windows x 2 seeds [42, 43]
= 184 runs/policy, ~1.83M simulated vehicles/policy) under unified zero-leakage 13-day rules
(`config/ft2_rules_13d_v1.json`) with vehicle-level p95 delay, throughput %, and SUMO HBEFA CO2/fuel:

1. `FT2_Step4_1_Blind_Baselines_M2.ipynb` (~5.5-6.0h, 736 runs):
   - `EQ12FIXC` (+PET), `Queue-First`, `Max-Pressure`, Phase 1 `M2 (p2s43e1500)` (+PET) on `locked_test`.
2. `FT2_Step4_2_Blind_FT2_Champions.ipynb` (~6.0-6.5h, 736 runs):
   - `4-TLS Attn s42` (0-shot), `4-TLS GNN s42` (0-shot),
     `12-TLS Champion GNN s42 + Shield (+3s, +PET)`, `12-TLS Champion GNN s43 + Shield (+3s, +PET)` on `locked_test`.
3. `FT2_Step4_3_Blind_Shield_and_Stress.ipynb` (~6.0-6.5h, 732 runs):
   - `12-TLS Champion GNN s44 + Shield (+3s, +PET)` (completes 3-seed shielded champion!),
   - `12-TLS Champion GNN s44 Unshielded (+PET)` (exact paired blind-test shield ablation!),
   - Real-World Stress Suite (`dev_stress`, 14 stratified windows x 2 seeds = 28 runs):
     * `demand_plus25` (5 policies: `fixc`, `queue_first`, `m2`, `champ12_s44_sh3`, `champ12_s44_sh3_fb`)
     * `sensor_drop20` (4 policies: `queue_first`, `m2`, `champ12_s44_sh3`, `champ12_s44_sh3_fb`)
     * `driver_shift` (4 policies: `fixc`, `queue_first`, `m2`, `champ12_s44_sh3`)
   - Auto-runs `step4_compare.py` at the end of ALL 3 notebooks so whichever finishes last produces the complete report.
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

STEP4_CELL_2 = COMMON_CELL_2[:-1] + [
    "",
    "# 봉인 4일 최종 시험 수요 묶음(FutureTraffic_locked4_demand.zip) 추출 및 무결성 검증",
    "LOCKED4_ZIP = DRIVE / 'FutureTraffic_locked4_demand.zip'",
    "assert LOCKED4_ZIP.exists(), f'봉인 4일 수요 묶음 누락: {LOCKED4_ZIP}'",
    "with zipfile.ZipFile(LOCKED4_ZIP) as z:",
    "    for name in z.namelist():",
    "        if not name.endswith('/'):",
    "            dst = REPO / name",
    "            if not dst.exists():",
    "                dst.parent.mkdir(parents=True, exist_ok=True)",
    "                dst.write_bytes(z.read(name))",
    "for d in ('20220810', '20220821', '20220910', '20221028'):",
    "    p = REPO / f'results/network_demand/{d}_drop_bg80/routes.rou.xml'",
    "    assert p.exists() and p.stat().st_size > 1_000_000, f'봉인 날짜 경로 파일 누락: {p}'",
    "print('Verified sealed 4-day demand routes (20220810, 20220821, 20220910, 20221028)!')",
    "",
    "# Step 3 단위 테스트(net15)도 함께 통과하도록 15곳 지도가 Drive에 있으면 추출",
    "V3_ZIP = DRIVE / 'FutureTraffic_EQ12S15V3_patch.zip'",
    "NET15_REL = 'results/explore/eq12_20261118/n13/net15.net.xml'",
    "if V3_ZIP.exists() and not (REPO / NET15_REL).exists():",
    "    with zipfile.ZipFile(V3_ZIP) as z:",
    "        (REPO / NET15_REL).parent.mkdir(parents=True, exist_ok=True)",
    "        (REPO / NET15_REL).write_bytes(z.read(NET15_REL))",
    "",
    COMMON_CELL_2[-1],
]


def _save_nb(cells: list[dict], filename: str) -> Path:
    out_path = NB_DIR / filename
    nb = _wrap(cells)
    for i, c in enumerate(cells):
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]), filename=f"{filename}:cell{i}")
    out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
    return out_path


def make_nb1_baselines_m2(filename: str) -> Path:
    cells = [
        _md([
            "# FT2 Step 4 (1/3) — 봉인 4일 최종 블라인드 테스트: 기준선 3종 + 기존 1단계 M2",
            "",
            "- **실험 목적**: 학습·선정·규칙 산출에서 완전히 배제된 **봉인 4일**(`20220810 수`, `20220821 일`, `20220910 추석`, `20221028 금` · 92조각 × 2 seeds = 184판/정책)에서 누수 0% **13일 규칙(`ft2_rules_13d_v1.json`)** + **차량 p95 · 도착률 · SUMO HBEFA CO₂/연료 · PET**을 통일 측정.",
            "- **포함 정책 (총 736판)**: ① `EQ12FIXC` (+PET) · ② `Queue-First` · ③ `Max-Pressure` · ④ 기존 1단계 최종 `M2 (p2s43e1500)` (+PET).",
            "- **실행 방법**: 코드 수정 전혀 필요 없음. 런타임 유형 **[CPU + 높은 RAM]** → **런타임 → 모두 실행**.",
            "- **예상 소요**: 약 **5.5~6.0시간** (끊겨도 재실행 시 완료 판 자동 건너뜀).",
        ]),
        _code(COMMON_CELL_1),
        _code(STEP4_CELL_2),
        _code([
            "# 3. M2 가중치 확인 + 실SUMO 종단 스모크 점검 (13일 규칙 · CO2/p95 · PET 전부 검증, ~25초)",
            "STEP4_ROOT = DRIVE / 'ft2_step4'",
            "STEP4_ROOT.mkdir(parents=True, exist_ok=True)",
            "M2_DIR = DRIVE / 'eq12_p2/train/seed_43/marks/e1500'",
            "assert (M2_DIR / 'model.npz').exists(), f'M2 가중치 누락: {M2_DIR}'",
            "print(f'Verified Phase 1 M2 mark: {M2_DIR}')",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/step4_eval.py',",
            "    '--policy', 'm2', '--m2-dir', str(M2_DIR), '--label', 'smoke_m2',",
            "    '--split', 'dev_stress', '--seeds', '42', '--limit', '1', '--workers', '1',",
            "    '--rules-13d', '--record-extra', '--record-pet',",
            "    '--work', '/content/ft2_smoke_s4_1', '--out', '/tmp/ft2_smoke_s4_1',",
            "])",
            "sm = json.loads(Path('/tmp/ft2_smoke_s4_1/summary_dev_stress.json').read_text())",
            "assert sm['co2_kg_total'] and sm['co2_kg_total'] > 0 and sm['p95_delay_mean_s'] > 0 and sm['throughput_pct'] > 0",
            "assert sm['min_green_violations'] == 0 and 'pet' in sm",
            "print('=== Step 4-1 종단 스모크 통과! 봉인 4일 블라인드 평가 본 실행 시작 ===')",
        ]),
        _code([
            "# 4. 봉인 4일 블라인드 테스트: EQ12FIXC (+PET), Queue-First, Max-Pressure (각 184판)",
            "for pol, extra_flags in [",
            "    ('fixc', ['--record-pet']),",
            "    ('queue_first', []),",
            "    ('max_pressure', []),",
            "]:",
            "    out_dir = STEP4_ROOT / f'blind_{pol}'",
            "    out_dir.mkdir(parents=True, exist_ok=True)",
            "    print(f'=== [Blind 4-Day] {pol} (184 runs) ===', flush=True)",
            "    run_cmd([",
            "        sys.executable, 'src/ft2/step4_eval.py',",
            "        '--policy', pol, '--label', f'blind_{pol}',",
            "        '--split', 'locked_test', '--allow-locked-test',",
            "        '--seeds', '42', '43', '--workers', str(WORKERS),",
            "        '--rules-13d', '--record-extra', *extra_flags,",
            "        '--work', f'/content/ft2_s4_{pol}', '--out', str(out_dir),",
            "    ])",
        ]),
        _code([
            "# 5. 봉인 4일 블라인드 테스트: 기존 1단계 최종 M2 (p2s43e1500, 184판 + PET)",
            "out_m2 = STEP4_ROOT / 'blind_m2'",
            "out_m2.mkdir(parents=True, exist_ok=True)",
            "print('=== [Blind 4-Day] Phase 1 M2 p2s43e1500 (184 runs + PET) ===', flush=True)",
            "run_cmd([",
            "    sys.executable, 'src/ft2/step4_eval.py',",
            "    '--policy', 'm2', '--m2-dir', str(M2_DIR), '--label', 'blind_m2',",
            "    '--split', 'locked_test', '--allow-locked-test',",
            "    '--seeds', '42', '43', '--workers', str(WORKERS),",
            "    '--rules-13d', '--record-extra', '--record-pet',",
            "    '--work', '/content/ft2_s4_m2', '--out', str(out_m2),",
            "])",
        ]),
        _code([
            "# 6. Step 4 종합 비교표 자동 갱신",
            "run_cmd([sys.executable, 'src/ft2/step4_compare.py', '--step4-root', str(STEP4_ROOT)])",
        ]),
    ]
    return _save_nb(cells, filename)


def make_nb2_ft2_champions(filename: str) -> Path:
    cells = [
        _md([
            "# FT2 Step 4 (2/3) — 봉인 4일 최종 블라인드 테스트: 4곳 0판 2종 + 12곳 챔피언(s42·s43) + 쉴드",
            "",
            "- **실험 목적**: 2단계 핵심 모델들을 봉인 4일(92조각 × 2 seeds = 184판/정책)에서 누수 0% **13일 규칙** + **CO₂/연료 · p95 · 도착률 · PET**로 최종 검증.",
            "- **포함 모델 (총 736판)**:",
            "  - ① `4-TLS Phase-Card Attention s42` → 12곳 0판 (184판)",
            "  - ② `4-TLS Neighbor GNN s42` → 12곳 0판 (184판)",
            "  - ③ `12-TLS 안정화 챔피언 GNN s42 (e250) + 보행안전 쉴드 (+3초, +PET)` (184판)",
            "  - ④ `12-TLS 안정화 챔피언 GNN s43 (e200) + 보행안전 쉴드 (+3초, +PET)` (184판)",
            "- **실행 방법**: 코드 수정 전혀 필요 없음. 런타임 유형 **[CPU + 높은 RAM]** → **런타임 → 모두 실행**.",
            "- **예상 소요**: 약 **6.0~6.5시간** (끊겨도 재실행 시 완료 판 자동 건너뜀).",
        ]),
        _code(COMMON_CELL_1),
        _code(STEP4_CELL_2),
        _code([
            "# 3. 4곳/12곳 저장판 무결성 확인 + 실SUMO 종단 스모크 점검 (~25초)",
            "STEP4_ROOT = DRIVE / 'ft2_step4'",
            "STEP4_ROOT.mkdir(parents=True, exist_ok=True)",
            "MARKS = {",
            "    'attn4_s42': DRIVE / 'ft2_step1/attn_poc4_all_s42/marks/e150',",
            "    'gnn4_s42': DRIVE / 'ft2_step1/gnn_poc4_all_s42/marks/e200',",
            "    'champ12_s42': DRIVE / 'ft2_step2c/gnn_scratch12_stab_250_s42/marks/e250',",
            "    'champ12_s43': DRIVE / 'ft2_step2c/gnn_scratch12_stab_250_s43/marks/e200',",
            "}",
            "for k, p in MARKS.items():",
            "    assert (p / 'actor.pt').exists() and (p / 'manifest.json').exists(), f'저장판 누락 {k}: {p}'",
            "print('Verified all 4 FT2 marks for Step 4-2!')",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/step4_eval.py',",
            "    '--policy', 'mark', '--mark-dir', str(MARKS['champ12_s42']), '--label', 'smoke_c42',",
            "    '--split', 'dev_stress', '--seeds', '42', '--limit', '1', '--workers', '1',",
            "    '--rules-13d', '--record-extra', '--shield', '3', '--record-pet',",
            "    '--work', '/content/ft2_smoke_s4_2', '--out', '/tmp/ft2_smoke_s4_2',",
            "])",
            "sm = json.loads(Path('/tmp/ft2_smoke_s4_2/summary_dev_stress.json').read_text())",
            "assert sm['co2_kg_total'] and sm['co2_kg_total'] > 0 and sm['p95_delay_mean_s'] > 0 and sm['ped_infeasible'] == 0",
            "print('=== Step 4-2 종단 스모크 통과! 봉인 4일 본 실행 시작 ===')",
        ]),
        _code([
            "# 4. 봉인 4일 블라인드 테스트: 4곳 Attn 0판 & 4곳 GNN 0판 (각 184판)",
            "for key in ('attn4_s42', 'gnn4_s42'):",
            "    out_dir = STEP4_ROOT / f'blind_{key}'",
            "    out_dir.mkdir(parents=True, exist_ok=True)",
            "    print(f'=== [Blind 4-Day] {key} zero-shot (184 runs) ===', flush=True)",
            "    run_cmd([",
            "        sys.executable, 'src/ft2/step4_eval.py',",
            "        '--policy', 'mark', '--mark-dir', str(MARKS[key]), '--label', f'blind_{key}',",
            "        '--split', 'locked_test', '--allow-locked-test',",
            "        '--seeds', '42', '43', '--workers', str(WORKERS),",
            "        '--rules-13d', '--record-extra',",
            "        '--work', f'/content/ft2_s4_{key}', '--out', str(out_dir),",
            "    ])",
        ]),
        _code([
            "# 5. 봉인 4일 블라인드 테스트: 12곳 챔피언 s42 & s43 + 보행안전 쉴드 (+3초, +PET, 각 184판)",
            "for key in ('champ12_s42', 'champ12_s43'):",
            "    out_dir = STEP4_ROOT / f'blind_{key}_sh3'",
            "    out_dir.mkdir(parents=True, exist_ok=True)",
            "    print(f'=== [Blind 4-Day] {key} + Shield (+3s, +PET, 184 runs) ===', flush=True)",
            "    run_cmd([",
            "        sys.executable, 'src/ft2/step4_eval.py',",
            "        '--policy', 'mark', '--mark-dir', str(MARKS[key]), '--label', f'blind_{key}_sh3',",
            "        '--split', 'locked_test', '--allow-locked-test',",
            "        '--seeds', '42', '43', '--workers', str(WORKERS),",
            "        '--rules-13d', '--record-extra', '--shield', '3', '--record-pet',",
            "        '--work', f'/content/ft2_s4_{key}_sh3', '--out', str(out_dir),",
            "    ])",
        ]),
        _code([
            "# 6. Step 4 종합 비교표 자동 갱신",
            "run_cmd([sys.executable, 'src/ft2/step4_compare.py', '--step4-root', str(STEP4_ROOT)])",
        ]),
    ]
    return _save_nb(cells, filename)


def make_nb3_shield_and_stress(filename: str) -> Path:
    cells = [
        _md([
            "# FT2 Step 4 (3/3) — 봉인 4일 챔피언 s44(쉴드/무쉴드) + 현실 스트레스 테스트 3종",
            "",
            "- **실험 목적**:",
            "  - ① `12-TLS 챔피언 s44 (e250) + 보행안전 쉴드 (+3초, +PET)` (184판) → **3-Seed 쉴드 챔피언 552판 완성!**",
            "  - ② `12-TLS 챔피언 s44 (e250) 무쉴드 (+PET)` (184판) → **봉인 4일 정밀 쉴드 대조(지연 0손실 · 보행불가 0 · PET 단축 검증)**.",
            "  - ③ **현실 스트레스·강건성 테스트** (`dev_stress` 14 대표조각 × 2 seeds = 28판/조합, 총 364판):",
            "    - **수요 +25% 급증 (`demand_plus25`)**: `FIXC · Queue-First · M2 · 챔피언+쉴드 · 챔피언+쉴드+비상폴백`",
            "    - **검지기 20% 결측+노이즈 (`sensor_drop20`)**: `Queue-First · M2 · 챔피언+쉴드 · 챔피언+쉴드+비상폴백`",
            "    - **운전자 행태 변화 (`driver_shift`)**: `FIXC · Queue-First · M2 · 챔피언+쉴드`",
            "- **실행 방법**: 코드 수정 전혀 필요 없음. 런타임 유형 **[CPU + 높은 RAM]** → **런타임 → 모두 실행**.",
            "- **예상 소요**: 약 **6.0~6.5시간** (총 732판, 끊겨도 완료 판 자동 건너뜀).",
        ]),
        _code(COMMON_CELL_1),
        _code(STEP4_CELL_2),
        _code([
            "# 3. 챔피언 s44 & M2 가중치 확인 + 스트레스(수요+25% + 비상폴백 + 쉴드) 종단 스모크 점검 (~25초)",
            "STEP4_ROOT = DRIVE / 'ft2_step4'",
            "STEP4_ROOT.mkdir(parents=True, exist_ok=True)",
            "CHAMP_S44 = DRIVE / 'ft2_step2c/gnn_scratch12_stab_250_s44/marks/e250'",
            "M2_DIR = DRIVE / 'eq12_p2/train/seed_43/marks/e1500'",
            "assert (CHAMP_S44 / 'actor.pt').exists() and (CHAMP_S44 / 'manifest.json').exists(), f'저장판 누락: {CHAMP_S44}'",
            "assert (M2_DIR / 'model.npz').exists(), f'M2 누락: {M2_DIR}'",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/step4_eval.py',",
            "    '--policy', 'mark', '--mark-dir', str(CHAMP_S44), '--label', 'smoke_stress',",
            "    '--split', 'dev_stress', '--seeds', '42', '--limit', '1', '--workers', '1',",
            "    '--rules-13d', '--record-extra', '--shield', '3', '--fallback', '--stress', 'demand_plus25',",
            "    '--work', '/content/ft2_smoke_s4_3', '--out', '/tmp/ft2_smoke_s4_3',",
            "])",
            "sm = json.loads(Path('/tmp/ft2_smoke_s4_3/summary_dev_stress.json').read_text())",
            "assert sm['co2_kg_total'] and sm['co2_kg_total'] > 0 and sm['min_green_violations'] == 0 and sm['ped_infeasible'] == 0",
            "print('=== Step 4-3 스트레스+쉴드+폴백 종단 스모크 통과! 본 실행 시작 ===')",
        ]),
        _code([
            "# 4. 봉인 4일 블라인드 테스트: 챔피언 s44 + 쉴드(184판) & 무쉴드 대조(184판)",
            "for tag, extra in [",
            "    ('blind_champ12_s44_sh3', ['--shield', '3', '--record-pet']),",
            "    ('blind_champ12_s44_unshielded', ['--record-pet']),",
            "]:",
            "    out_dir = STEP4_ROOT / tag",
            "    out_dir.mkdir(parents=True, exist_ok=True)",
            "    print(f'=== [Blind 4-Day] {tag} (184 runs) ===', flush=True)",
            "    run_cmd([",
            "        sys.executable, 'src/ft2/step4_eval.py',",
            "        '--policy', 'mark', '--mark-dir', str(CHAMP_S44), '--label', tag,",
            "        '--split', 'locked_test', '--allow-locked-test',",
            "        '--seeds', '42', '43', '--workers', str(WORKERS),",
            "        '--rules-13d', '--record-extra', *extra,",
            "        '--work', f'/content/ft2_s4_{tag}', '--out', str(out_dir),",
            "    ])",
        ]),
        _code([
            "# 5. 현실 스트레스·강건성 테스트 3종 (dev_stress 14 대표조각 x 2 seeds = 28판/조합, 총 364판)",
            "STRESS_JOBS = [",
            "    # (scenario, pol_key, cli_args)",
            "    ('demand_plus25', 'fixc', ['--policy', 'fixc']),",
            "    ('demand_plus25', 'queue_first', ['--policy', 'queue_first']),",
            "    ('demand_plus25', 'm2', ['--policy', 'm2', '--m2-dir', str(M2_DIR)]),",
            "    ('demand_plus25', 'champ12_s44_sh3', ['--policy', 'mark', '--mark-dir', str(CHAMP_S44), '--shield', '3']),",
            "    ('demand_plus25', 'champ12_s44_sh3_fb', ['--policy', 'mark', '--mark-dir', str(CHAMP_S44), '--shield', '3', '--fallback']),",
            "    ('sensor_drop20', 'queue_first', ['--policy', 'queue_first']),",
            "    ('sensor_drop20', 'm2', ['--policy', 'm2', '--m2-dir', str(M2_DIR)]),",
            "    ('sensor_drop20', 'champ12_s44_sh3', ['--policy', 'mark', '--mark-dir', str(CHAMP_S44), '--shield', '3']),",
            "    ('sensor_drop20', 'champ12_s44_sh3_fb', ['--policy', 'mark', '--mark-dir', str(CHAMP_S44), '--shield', '3', '--fallback']),",
            "    ('driver_shift', 'fixc', ['--policy', 'fixc']),",
            "    ('driver_shift', 'queue_first', ['--policy', 'queue_first']),",
            "    ('driver_shift', 'm2', ['--policy', 'm2', '--m2-dir', str(M2_DIR)]),",
            "    ('driver_shift', 'champ12_s44_sh3', ['--policy', 'mark', '--mark-dir', str(CHAMP_S44), '--shield', '3']),",
            "]",
            "for sc, pol_key, pol_args in STRESS_JOBS:",
            "    tag = f'stress_{sc}_{pol_key}'",
            "    out_dir = STEP4_ROOT / tag",
            "    out_dir.mkdir(parents=True, exist_ok=True)",
            "    print(f'=== [Stress {sc}] {pol_key} (28 runs) ===', flush=True)",
            "    run_cmd([",
            "        sys.executable, 'src/ft2/step4_eval.py',",
            "        *pol_args, '--label', tag,",
            "        '--split', 'dev_stress', '--seeds', '42', '43', '--workers', str(WORKERS),",
            "        '--rules-13d', '--record-extra', '--stress', sc,",
            "        '--work', f'/content/ft2_s4_{tag}', '--out', str(out_dir),",
            "    ])",
        ]),
        _code([
            "# 6. Step 4 최종 블라인드 테스트 & 스트레스 종합 비교표 생성",
            "run_cmd([sys.executable, 'src/ft2/step4_compare.py', '--step4-root', str(STEP4_ROOT)])",
        ]),
    ]
    return _save_nb(cells, filename)


def main() -> int:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    p1 = make_nb1_baselines_m2("FT2_Step4_1_Blind_Baselines_M2.ipynb")
    p2 = make_nb2_ft2_champions("FT2_Step4_2_Blind_FT2_Champions.ipynb")
    p3 = make_nb3_shield_and_stress("FT2_Step4_3_Blind_Shield_and_Stress.ipynb")
    for p in (p1, p2, p3):
        print(f"Generated: {p} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
