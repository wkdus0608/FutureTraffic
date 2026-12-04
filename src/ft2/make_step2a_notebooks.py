"""Generate the 4 zero-edit Step 2-A Colab Pro+ notebooks (4-TLS models -> Full Bucheon 12-TLS Zero-Shot + PET + Shield)."""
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


def make_zero12_notebook(
    filename: str,
    title: str,
    desc: str,
    mark_rel: str,
    out_key: str,
    shield: int = 0,
) -> Path:
    sh_txt = f"동적 잔류차 안전 쉴드 ON (최대 +{shield}초)" if shield > 0 else "기본 EQ12 안전 규칙 (쉴드 OFF)"
    cells = [
        _md([
            f"# {title}",
            "",
            f"- **평가 대상**: `{mark_rel}` (4곳 PoC에서만 학습 → **부천 12곳 전체, 미학습 8곳 포함 0판 바로 투입**)",
            f"- **안전 설정**: {sh_txt} + `EQ12PET` 전 전환 PET 기록 켜짐",
            f"- **설명**: {desc}",
            "- **실행 방법**: 코드 수정 전혀 필요 없음. 런타임 유형 **[CPU + 높은 RAM]** → **런타임 → 모두 실행**.",
            "- **예상 소요**: `dev_eval` 46조각 × 5 seeds = 230판, CPU 8코어 기준 **약 75~90분** (끊겨도 자동 이어받기).",
        ]),
        _code(COMMON_CELL_1),
        _code(COMMON_CELL_2),
        _code([
            "# 3. 1판 빠른 실SUMO 스모크 점검 (~30초, PET 기록 + 안전 쉴드 경로 포함 검증)",
            f"MARK_DIR = DRIVE / '{mark_rel}'",
            f"OUT_KEY = '{out_key}'",
            f"SHIELD = {int(shield)}",
            "assert (MARK_DIR / 'actor.pt').exists(), f'Step 1 저장 모델 누락: {MARK_DIR}'",
            "STEP2A_ROOT = DRIVE / 'ft2_step2a'",
            "STEP2A_ROOT.mkdir(parents=True, exist_ok=True)",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'eval-mark',",
            "    '--mark-dir', str(MARK_DIR), '--regime', 'all12', '--split', 'dev_eval',",
            "    '--seeds', '42', '--limit', '1', '--until', '2400', '--workers', '1',",
            "    '--shield', str(SHIELD), '--record-pet',",
            "    '--work', f'/content/ft2_smoke_{OUT_KEY}', '--out', f'/tmp/ft2_smoke_{OUT_KEY}',",
            "])",
            "print('=== 스모크 점검 통과! 부천 12곳 전체 230판 0판 평가를 시작합니다 ===')",
        ]),
        _code([
            "# 4. 본 평가: 부천 12곳 전체 dev_eval 230판 (EQ12FINAL·Step 0과 완전히 같은 230판·2,458,905대)",
            "OUT_DIR = STEP2A_ROOT / f'{OUT_KEY}_dev_eval'",
            "OUT_DIR.mkdir(parents=True, exist_ok=True)",
            "",
            "run_cmd([",
            "    sys.executable, 'src/ft2/ppo.py', 'eval-mark',",
            "    '--mark-dir', str(MARK_DIR), '--regime', 'all12', '--split', 'dev_eval',",
            "    '--seeds', '42', '43', '44', '45', '46', '--workers', str(WORKERS),",
            "    '--shield', str(SHIELD), '--record-pet',",
            "    '--work', f'/content/ft2_work_{OUT_KEY}', '--out', str(OUT_DIR),",
            "])",
        ]),
        _code([
            "# 5. Step 2-A 종합 비교표 자동 갱신 (고정·Queue-First·기존 12곳 MLP 1500판 vs 4곳 모델 12곳 0판)",
            "run_cmd([sys.executable, 'src/ft2/step2a_compare.py', '--step2a-root', str(STEP2A_ROOT), '--split', 'dev_eval'])",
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
    specs = [
        (
            "FT2_Step2A_1_GNN_Zero12.ipynb",
            "FT2 Step 2-A (1/4) — 4곳 이웃 GNN → 부천 12곳 전체 0판 투입 (기본 규칙)",
            "4곳 PoC 우승 모델(gnn_poc4_all e200)을 추가 학습 0시간으로 부천 12곳(미학습 8곳 포함)에 바로 적용.",
            "ft2_step1/gnn_poc4_all_s42/marks/e200",
            "gnn_zero12",
            0,
        ),
        (
            "FT2_Step2A_2_GNN_Shield_Zero12.ipynb",
            "FT2 Step 2-A (2/4) — 4곳 이웃 GNN + 동적 안전 쉴드 → 부천 12곳 전체 0판 투입",
            "동일 4곳 GNN 모델에 Step 0 진단 기반 '동적 잔류차 전적색 연장 쉴드(+최대 3초)'를 켜고 PET<0·충돌 감소 검증.",
            "ft2_step1/gnn_poc4_all_s42/marks/e200",
            "gnn_shield_zero12",
            3,
        ),
        (
            "FT2_Step2A_3_Attn_Zero12.ipynb",
            "FT2 Step 2-A (3/4) — 4곳 현시 카드 Attention → 부천 12곳 전체 0판 투입 (통신 없음)",
            "4곳 Attention(attn_poc4_all e150)을 12곳에 0판 적용해 12곳 대규모에서도 이웃 GNN 통신 이득을 대조.",
            "ft2_step1/attn_poc4_all_s42/marks/e150",
            "attn_zero12",
            0,
        ),
        (
            "FT2_Step2A_4_MLP_Zero12.ipynb",
            "FT2 Step 2-A (4/4) — 4곳 기존 68칸 MLP → 부천 12곳 전체 0판 투입 (대조군)",
            "4곳 MLP(mlp_poc4_all e200)를 미학습 8곳 포함 12곳에 0판 적용해 기존 고정형 구조의 한계를 정량 대조.",
            "ft2_step1/mlp_poc4_all_s42/marks/e200",
            "mlp_zero12",
            0,
        ),
    ]
    for args in specs:
        p = make_zero12_notebook(*args)
        print(f"Generated & AST-verified {p.relative_to(PROJECT)} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
