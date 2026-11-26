"""EQ12S15(추가 탐색, 15곳 지도에서 처음부터 학습) Colab 덧묶음(FutureTraffic_EQ12S15_patch.zip)과 노트북 4개를 만든다.
조각 3개(런타임 3개, 375절): 0·1 = 신경망 s15n42·s15n43 학습(점검: 15곳 짧은 학습 판) → 600판 저장의 SUMO 난수 43·44 평가.
조각 2 = 두 신경망의 저장(100~600판)이 생기는 대로 SUMO 난수 42 평가(점검: 평가 경로 = 14절 저장 판) → 요약.
노트북은 'EQ12FINAL 묶음(Drive 서버 확인 끝) + 바뀐 파일만 든 덧묶음'을 쓴다(356절과 같은 방식). 얹은 뒤 모든 파일을 전체 목록의 SHA-256과 대조한다.
  .venv/bin/python src/eq12_s15_package.py
  .venv/bin/python src/eq12_s15_package.py --verify <zip>
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path

import eq12_ft_package as ftp
import eq12_im_package as base
import eq12_n13_package as n13p
import eq12_un_package as unp
from explore_nn12_package import NET12_CELL, PACKAGES_CELL, _wrap
from explore_weight_package import KIND, _safe_name, validate_archive

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "results/colab/FutureTraffic_EQ12S15.zip"
PATCH_OUT = PROJECT / "results/colab/FutureTraffic_EQ12S15_patch.zip"
BASE_ZIP = unp.BASE_ZIP
BASE_EXPERIMENT = unp.BASE_EXPERIMENT
SHARDS = 3
MODELS = ("s15n42", "s15n43")
NOTEBOOKS = {f"shard{s}": PROJECT / f"notebooks/EQ12S15_shard{s}.ipynb" for s in range(SHARDS)}
EXPERIMENT = "EQ12S15_V1"
PREREG = unp.PREREG
EXTRA_FILES = unp.EXTRA_FILES
REQUIRED_FILES = ("src/eq12_scratch15.py", "src/eq12_s15_package.py", "config/eq12_s15_v1.json", "tests/test_eq12_scratch15.py",
                  *n13p.REQUIRED_FILES, *(p.relative_to(PROJECT).as_posix() for p in NOTEBOOKS.values()))   # N13 지도·설정·EQ12UN 코드
PROTECTED_NAMES = {*ftp.PROTECTED_NAMES, "FutureTraffic_EQ12FT.zip", "FutureTraffic_EQ12FT_patch.zip"}

ZIP_CELL = ftp.ZIP_CELL.replace('"EQ12FT_V1"', '"EQ12S15_V1"').replace("EQ12FT 덧묶음", "EQ12S15 덧묶음").replace("EQ12FT 전체", "EQ12S15 전체").replace("EQ12FT에서", "EQ12S15에서")
assert '"EQ12S15_V1"' in ZIP_CELL and "EQ12FT" not in ZIP_CELL
TESTS_CELL = unp.TESTS_CELL
assert "test_eq12_*.py" in TESTS_CELL

RUN_INTRO = """# EQ12S15 — 15곳 지도에서 처음부터 학습(추가 탐색), 조각 {shard} (세 조각을 런타임 하나씩)

새 교차로 3곳(204817·203037·cluster_634204_634264)에 신호를 단 15곳 지도에서, 곳 구분 없는 공유 PPO를 **빈 신경망에서 600판** 배웁니다.
12곳 지도에서 배운 신경망을 그대로 붙였을 때(EQ12N13 V2)는 붐빌 때 204817이 병목이 되어 막혔습니다. 이번에는 15곳 지도에서 다시 배우면 고정신호를 넘는지, **몇 판이면 충분한지(100판마다 저장·평가)** 봅니다.
신경망은 2개(난수 42·43)이고, 저장은 100·200·300·400·500·600판입니다. 평가는 검증 2일 46조각, 15곳 모두 신경망이 제어합니다(모든 저장은 SUMO 난수 42, 600판은 43·44도).

**이 노트북(조각 {shard})이 하는 일:** {role}

방법은 `results/explore/eq12_20261118/사전등록.md` 16절(추가 탐색)에 적었습니다.

- 코드는 Drive의 `FutureTraffic_EQ12FINAL.zip`(바탕)에 `FutureTraffic_EQ12S15_patch.zip`(바뀐 파일만)을 얹어 씁니다. 얹은 뒤 모든 파일을 EQ12S15 목록의 SHA-256과 대조합니다.
- 런타임 유형 **CPU + 높은 RAM(CPU 8개)** 을 고르고 **런타임 → 모두 실행**을 누르세요. GPU는 필요 없습니다. 세 조각을 **동시에** 시작하세요.
- 처음 약 10분은 점검입니다. 학습 조각은 15곳 짧은 학습 판, 평가 조각은 '평가 판이 EQ12N13 V2 저장 판과 같은지'를 봅니다. 다르면 멈춥니다.
- 끊기면(Colab 24시간 상한 포함) 그 노트북만 다시 **모두 실행**하세요. 학습은 마지막 갱신부터, 평가는 끝난 판을 건너뛰고 이어 갑니다.
- **요약 노트북은 따로 없습니다.** {last}
"""
ROLE_TRAIN = "신경망 {model} 600판 학습(어림 8~11시간, 100판마다 저장) 뒤 600판 저장의 SUMO 난수 43·44 평가 92판(약 1시간)."
ROLE_EVAL = ("두 신경망(s15n42·s15n43)의 저장(100·200·…·600판)이 Drive에 생기는 대로 SUMO 난수 42로 평가합니다(저장마다 46판 × 2, 합 552판). "
             "학습 조각과 함께 돌아, 학습이 끝나고 1~1.5시간쯤 안에 끝납니다. 저장을 기다리는 동안에는 '저장 기다림'이 보입니다.")
LAST_2 = "이 조각(2)은 자기 일이 끝나면 다른 두 조각을 기다렸다가 요약까지 만듭니다. 맨 아래 칸에 표가 나오면 \"끝났어\"라고 알려 주세요. 결과: Drive `FutureTraffic/eq12_s15/summary/`."
LAST_N = "이 조각이 끝나도 따로 할 일은 없습니다. 요약은 조각 2 노트북이 만듭니다."

SETUP = (ftp.SETUP.replace("FutureTraffic_EQ12FT_patch.zip", "FutureTraffic_EQ12S15_patch.zip").replace('Path("/content/FutureTraffic_EQ12FT")', 'Path("/content/FutureTraffic_EQ12S15")')
         .replace('OUT = DRIVE / "eq12_ft"', 'OUT = DRIVE / "eq12_s15"').replace("EQ12FT에서", "EQ12S15에서"))
assert 'PATCH = DRIVE / "FutureTraffic_EQ12S15_patch.zip"' in SETUP and 'OUT = DRIVE / "eq12_s15"' in SETUP and "EQ12FT" not in SETUP

RUN_CELL = '''# 점검 → (조각 0·1) 학습 → 600판 추가 난수 평가 / (조각 2·3) 저장이 생기는 대로 평가. 백그라운드로 돌아 셀을 멈춰도 계속 돕니다. 끊기면 처음부터 다시 모두 실행하세요.
UN_ROOT = DRIVE / "eq12_un"
N13_ROOT = DRIVE / "eq12_n13v2"
for need in (UN_ROOT / "train" / "unA42" / "marks" / "e1500" / "model.npz", N13_ROOT / "runs" / "20220813_03_unA42c_42.json.gz", N13_ROOT / "runs" / "20220813_03_fixed_42.json.gz",
             DRIVE / "eq12_fixc" / "runs"):
    assert need.exists(), f"필요한 Drive 결과가 없습니다: {need}"
LOGS = OUT / "logs" / f"shard{SHARD}"
MODELS = ("s15n42", "s15n43")
assert SHARD in (0, 1, 2), "EQ12S15 조각은 0·1·2입니다."

def describe(name):
    s = colab.read_json(OUT / "status" / f"shard{SHARD}.json") or {}
    if s.get("phase") == "train":
        t = colab.read_json(OUT / "train" / MODELS[SHARD] / "status.json") or {}
        last = t.get("last") or {}
        return (f"[학습 {MODELS[SHARD]}] {t.get('episodes', 0)}/{t.get('budget', '?')}판, 저장 {t.get('saved_marks')}, 최근 학습 판 도로망 {t.get('recent_network_s')}, "
                f"버림 {t.get('discarded', 0)}, {t.get('hours', 0):.1f}시간, 한 바퀴 {last.get('round_seconds')}초")
    if s.get("phase") == "wait_mark":
        return f"[저장 기다림 {s.get('model')} {s.get('mark')}판] 학습 {s.get('train_episodes')} | 이 조각 평가 {s.get('finished', 0)}/{s.get('jobs', '?')}판"
    return f"[{s.get('phase', '?')}] {s.get('finished', 0)}/{s.get('jobs', '?')}판, 실패 {s.get('failed', 0)}, 끝 {s.get('done', False)}"

pids = colab.launch({f"eq12s15_shard{SHARD}": ["src/eq12_scratch15.py", "run", "--un", str(UN_ROOT), "--n13", str(N13_ROOT), "--out", str(OUT), "--work", "/content/eq12s",
                                               "--shard", str(SHARD), "--workers", str(CPUS)]}, WORKSPACE, LOGS)
code = colab.watch(pids, LOGS, 300, describe)
assert code == 0, "오류가 났습니다. 위 로그를 저에게 보내 주세요(다시 실행하면 끝난 일은 건너뜁니다)."
print("이 조각 끝.")'''

SUMMARY_CELL = '''# (조각 2만) 세 조각이 모두 끝날 때까지 5분마다 확인한 뒤 요약(SUMO 없음). 15곳 고정·다시 안 배운 C·H는 Drive eq12_n13v2/runs, 12곳 고정은 eq12_fixc/runs.
def statuses():
    return [colab.read_json(OUT / "status" / f"shard{s}.json") or {} for s in range(3)]

while True:
    ss = statuses()
    if any(s.get("ok") is False or (s.get("done") and s.get("failed", 0)) for s in ss):
        raise AssertionError(f"멈춘 조각이 있습니다: {ss}. 그 조각 노트북을 다시 모두 실행한 뒤 이 노트북을 다시 실행하세요.")
    if all(s.get("phase") == "done" and s.get("done") for s in ss):
        break
    print(time.strftime("%H:%M"), "다른 조각 기다리는 중:", [f"{s.get('phase', '?')} {s.get('finished', 0)}/{s.get('jobs', '?')}" for s in ss], flush=True)
    time.sleep(300)
code = colab.run_live(["src/eq12_scratch15.py", "summary", "--root", str(OUT), "--n13", str(DRIVE / "eq12_n13v2"), "--fixc", str(DRIVE / "eq12_fixc"), "--out", str(OUT / "summary")],
                      WORKSPACE, check=False)
if (OUT / "summary" / "s15_summary.md").exists():
    display(Markdown((OUT / "summary" / "s15_summary.md").read_text()))
print("요약 코드:", code, "(0이면 끝)")'''


def notebook(name: str) -> dict:
    shard = int(name.removeprefix("shard"))
    steps = [SETUP.format(shard=shard), ZIP_CELL, NET12_CELL, PACKAGES_CELL, TESTS_CELL, RUN_CELL] + ([SUMMARY_CELL] if shard == 2 else [])
    role = ROLE_TRAIN.format(model=MODELS[shard]) if shard < 2 else ROLE_EVAL
    intro = RUN_INTRO.format(shard=shard, role=role, last=LAST_2 if shard == 2 else LAST_N)
    return _wrap([base._cell("markdown", intro)] + [base._cell("code", c) for c in steps])


def write_notebooks() -> dict[str, str]:
    out = {}
    for name, path in NOTEBOOKS.items():
        nb = notebook(name)
        for i, c in enumerate(nb["cells"]):
            if c["cell_type"] == "code":
                compile("".join(c["source"]), f"{path.name}[{i}]", "exec")
        text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
        path.write_text(text)
        out[path.name] = hashlib.sha256(text.encode()).hexdigest()
    return out


def drive_folders() -> list[str]:
    """여러 런타임이 동시에 쓰는 Drive 폴더(미리 만들어 둔다, 272절)."""
    return ["runs", "status", "summary", "check", "train", *(f"train/{m}" for m in MODELS), *(f"train/{m}/marks" for m in MODELS), *(f"logs/shard{s}" for s in range(SHARDS))]


def validate_package(archive: Path) -> dict:
    manifest = validate_archive(archive)
    if manifest.get("experiment") != EXPERIMENT or manifest.get("source_models_included") is not False:
        raise ValueError("EQ12S15 묶음이 아니거나 모델·결과가 들어 있습니다.")
    for name in REQUIRED_FILES + EXTRA_FILES:
        if name not in manifest["files"]:
            raise ValueError(f"EQ12S15 묶음에 필요한 파일이 없습니다: {name}")
    return manifest


def build_package(out: Path = OUT) -> dict:
    import focused_package as original

    out = Path(out).resolve()
    if out.name in PROTECTED_NAMES:
        raise ValueError("이전 실험 묶음을 덮어쓸 수 없습니다.")
    original.check_before_packing(False)
    notebook_sha = write_notebooks()
    paths = set(original.files())
    paths.update(PROJECT / name for name in (*EXTRA_FILES, *REQUIRED_FILES))
    for name in (*REQUIRED_FILES, *EXTRA_FILES):
        if not (PROJECT / name).is_file():
            raise FileNotFoundError(f"EQ12S15 묶음 입력이 없습니다: {name}")
    sha = lambda p: hashlib.sha256((PROJECT / p).read_bytes()).hexdigest()  # noqa: E731
    lock = json.loads((PROJECT / "config/arena3_v1.json").read_text())
    manifest = {"kind": KIND, "experiment": EXPERIMENT, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **original.git_state(), "files": {}, "source_models_included": False,
                "lock_sha256": sha("config/arena3_v1.json"), "platoon0_config_sha256": sha("config/explore_platoon0_v1.json"), "plan_sha256": sha(PREREG),
                "eq12_fixc_config_sha256": sha("config/eq12_fixc_v1.json"), "eq12_teach_config_sha256": sha("config/eq12_teach_v1.json"), "eq12_im_config_sha256": sha("config/eq12_im_v1.json"),
                "eq12_r1_config_sha256": sha("config/eq12_r1_v1.json"), "eq12_p2_config_sha256": sha("config/eq12_p2_v1.json"), "eq12_final_config_sha256": sha("config/eq12_final_v1.json"), "eq12_rk_config_sha256": sha("config/eq12_rk_v1.json"), "eq12_p2x_config_sha256": sha("config/eq12_p2x_v1.json"), "eq12_un_config_sha256": sha("config/eq12_un_v1.json"), "eq12_ft_config_sha256": sha("config/eq12_ft_v1.json"), "eq12_s15_config_sha256": sha("config/eq12_s15_v1.json"), "eq12_n13_config_sha256": sha("config/eq12_n13_v2.json"), "net13_sha256": sha(n13p.NET13),
                "min_green_sha256": sha("config/eq12_min_green_v1.json"), "vehicle_wait_sha256": sha("config/eq12_vehicle_wait_v1.json"),
                "rules_sha256": sha("results/explore/eq12_20261118/safety/rules.json"),
                "all_red_sha256": sha("results/explore/eq12_20261118/pet/all_red.json"), "environment_fingerprint": lock["environment"]["fingerprint"], "notebook_sha256": notebook_sha}
    missing = sorted(k for k in set(re.findall(r"package_manifest\['([a-z0-9_]+)'\]", ZIP_CELL)) if k not in manifest)
    if missing:
        raise ValueError(f"노트북 ZIP 칸이 읽는 묶음 정보가 없습니다: {missing}")
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".eq12s15_package_", suffix=".zip", dir=out.parent)
    os.close(fd)
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for path in sorted(paths):
                relative = path.relative_to(PROJECT).as_posix()
                _safe_name(relative)
                data = path.read_bytes()
                manifest["files"][relative] = hashlib.sha256(data).hexdigest()
                z.writestr(relative, data)
            z.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
        validate_package(Path(temporary))
        os.replace(temporary, out)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    patch = build_patch(out)
    return {"path": str(out), "bytes": out.stat().st_size, "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "md5": hashlib.md5(out.read_bytes()).hexdigest(), "file_count": len(manifest["files"]),
            "experiment": EXPERIMENT, "notebook_sha256": notebook_sha, "plan_sha256": manifest["plan_sha256"], "git_commit": manifest["git_commit"], "git_uncommitted_changes": manifest["git_uncommitted_changes"],
            "patch": patch}


def build_patch(full: Path = OUT, base_zip: Path = BASE_ZIP, out: Path = PATCH_OUT) -> dict:
    """전체 묶음에서 바탕 묶음(EQ12FINAL)과 SHA-256이 다른·없는 파일만 담고, 바탕 묶음 SHA-256과 전체 목록을 적는다."""
    full_m = validate_package(full)
    with zipfile.ZipFile(base_zip) as zb:
        base_m = json.loads(zb.read("manifest.json"))
    if base_m.get("experiment") != BASE_EXPERIMENT:
        raise ValueError("바탕 묶음이 EQ12FINAL이 아닙니다.")
    changed = sorted(p for p, h in full_m["files"].items() if base_m["files"].get(p) != h)
    pm = {"experiment": EXPERIMENT, "base_experiment": BASE_EXPERIMENT, "base_zip_sha256": hashlib.sha256(Path(base_zip).read_bytes()).hexdigest(),
          "patch_files": {}, "full_manifest": full_m}
    tmp = Path(out).with_suffix(".tmp")
    with zipfile.ZipFile(full) as zf, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name in changed:
            data = zf.read(name)
            if hashlib.sha256(data).hexdigest() != full_m["files"][name]:
                raise ValueError(f"전체 묶음 파일 해시가 목록과 다릅니다: {name}")
            pm["patch_files"][name] = full_m["files"][name]
            z.writestr(name, data)
        z.writestr("patch_manifest.json", json.dumps(pm, ensure_ascii=False, indent=1) + "\n")
    os.replace(tmp, out)
    data = Path(out).read_bytes()
    return {"path": str(out), "bytes": len(data), "md5": hashlib.md5(data).hexdigest(), "sha256": hashlib.sha256(data).hexdigest(), "files": changed}


def apply_patch(base_zip: Path, patch: Path, workspace: Path) -> dict:
    """노트북 ZIP 칸과 같은 순서(맥 점검용): 바탕 묶음 검증 추출 → 덧묶음 얹기 → 전체 목록 대조."""
    import explore_weight_package as wp
    wp.extract_verified(base_zip, workspace)
    with zipfile.ZipFile(patch) as z:
        pm = json.loads(z.read("patch_manifest.json"))
        assert hashlib.sha256(Path(base_zip).read_bytes()).hexdigest() == pm["base_zip_sha256"]
        for name, want in pm["patch_files"].items():
            data = z.read(name)
            assert hashlib.sha256(data).hexdigest() == want
            (Path(workspace) / name).parent.mkdir(parents=True, exist_ok=True)
            (Path(workspace) / name).write_bytes(data)
    full = pm["full_manifest"]
    bad = [p for p, h in full["files"].items() if hashlib.sha256((Path(workspace) / p).read_bytes()).hexdigest() != h]
    return {"files": len(full["files"]), "patch_files": len(pm["patch_files"]), "bad": bad}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--verify", type=Path, help="이미 만든 묶음만 검사")
    args = parser.parse_args()
    if args.verify:
        manifest = validate_package(args.verify)
        print(json.dumps({"verified": str(args.verify), "file_count": len(manifest["files"])}, ensure_ascii=False))
    else:
        print(json.dumps(build_package(args.out), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
