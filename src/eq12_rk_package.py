"""EQ12RK(추가 탐색, 방법 1 여러 라운드) Colab 묶음(FutureTraffic_EQ12RK.zip)과 노트북 4개를 만든다.
같은 노트북 4개를 라운드마다 다시 돌린다. 노트북은 Drive eq12_rk의 앞 라운드 결정을 읽어 다음 라운드를 고른다(앞 라운드 미채택이면 멈춤).
조각마다 점검 → 자료(253판의 1/4, 기준 정책 운전 + 표본 굴림) → (조각 0) 라운드 학생 학습 → 거르기(828판의 1/4) → (조각 0) 요약·결정.
노트북은 전체 묶음 대신 'EQ12FINAL 묶음(Drive 서버 확인 끝) + 바뀐 파일만 든 덧묶음(FutureTraffic_EQ12RK_patch.zip)'을 쓴다.
11/21 전체 묶음(57 MB) 업로드가 Drive 앱 시간 초과로 계속 실패해서다(355절). 덧묶음을 얹은 뒤 모든 파일을 전체 묶음 목록의 SHA-256과 대조하므로 결과는 같다.
  .venv/bin/python src/eq12_rk_package.py
  .venv/bin/python src/eq12_rk_package.py --verify <zip>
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

import eq12_final_package as prev
import eq12_im_package as base
from explore_nn12_package import NET12_CELL, PACKAGES_CELL, _wrap
from explore_weight_package import KIND, _safe_name, validate_archive

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "results/colab/FutureTraffic_EQ12RK.zip"
PATCH_OUT = PROJECT / "results/colab/FutureTraffic_EQ12RK_patch.zip"
BASE_ZIP = PROJECT / "results/colab/FutureTraffic_EQ12FINAL.zip"
BASE_EXPERIMENT = "EQ12FINAL_V1"
SHARDS = 4
ROUNDS = range(2, 6)
NOTEBOOKS = {f"shard{s}": PROJECT / f"notebooks/EQ12RK_shard{s}.ipynb" for s in range(SHARDS)}
EXPERIMENT = "EQ12RK_V1"
PREREG = prev.PREREG
EXTRA_FILES = prev.EXTRA_FILES
REQUIRED_FILES = ("src/eq12_rounds.py", "src/eq12_rk_package.py", "config/eq12_rk_v1.json", "tests/test_eq12_rounds.py",
                  *(f for f in prev.REQUIRED_FILES if not f.startswith("notebooks/EQ12FINAL_")), *(p.relative_to(PROJECT).as_posix() for p in NOTEBOOKS.values()))
PROTECTED_NAMES = {*prev.PROTECTED_NAMES, "FutureTraffic_EQ12FINAL.zip"}

PATCH_STEP = '''
# 덧묶음: EQ12RK에서 바뀐·새 파일만. 바탕 묶음 SHA-256 → 덧묶음 파일 SHA-256 → 풀린 모든 파일을 EQ12RK 전체 목록과 대조합니다.
from pathlib import PurePosixPath as _P
with zipfile.ZipFile(PATCH) as patch:
    pnames = patch.namelist()
    patch_manifest = json.loads(patch.read("patch_manifest.json"))
    assert patch_manifest.get("experiment") == "EQ12RK_V1" and patch_manifest.get("base_experiment") == "EQ12FINAL_V1", "EQ12RK 덧묶음이 아닙니다"
    assert set(pnames) == set(patch_manifest["patch_files"]) | {"patch_manifest.json"}, "덧묶음 목록 불일치"
    h = hashlib.sha256()
    with open(ARCHIVE, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    assert h.hexdigest() == patch_manifest["base_zip_sha256"], "바탕 묶음(EQ12FINAL)이 덧묶음을 만든 묶음과 다릅니다"
    for name, want in patch_manifest["patch_files"].items():
        path = _P(name)
        assert path.parts and not path.is_absolute() and ".." not in path.parts and "\\\\" not in name, f"잘못된 덧묶음 경로: {name}"
        data = patch.read(name)
        assert hashlib.sha256(data).hexdigest() == want, f"덧묶음 SHA-256 불일치: {name}"
        dest = WORKSPACE / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
package_manifest = patch_manifest["full_manifest"]
bad = [p for p, want in package_manifest["files"].items() if hashlib.sha256((WORKSPACE / p).read_bytes()).hexdigest() != want]
assert not bad, f"EQ12RK 전체 목록과 다른 파일: {bad[:3]}"
print(f"덧묶음 {len(patch_manifest['patch_files'])}개 얹음 → EQ12RK 전체 {len(package_manifest['files'])}개 파일 SHA-256 일치 | 측정 계획 {package_manifest['plan_sha256'][:12]}")'''
ZIP_CELL = prev.ZIP_CELL + "\n" + PATCH_STEP
assert '"EQ12FINAL_V1", "EQ12FINAL 전용 ZIP이 아닙니다"' in ZIP_CELL and "patch_manifest" in ZIP_CELL
TESTS_CELL = prev.TESTS_CELL
assert "test_eq12_*.py" in TESTS_CELL

RUN_INTRO = """# EQ12RK — 방법 1 여러 라운드(추가 탐색), 조각 {shard} (네 조각을 런타임 하나씩)

방법 1(흉내 학생 → 라운드 1 R05) 위에 라운드를 하나씩 더 얹습니다. 라운드마다 앞 라운드까지의 정책이 12곳을 운전하고,
판단의 8%에서 다른 녹색으로 300초씩 굴려 본 결과로 학생을 하나 더 배운 뒤, 거르기 2일에서 앞 정책보다 짧은지 봅니다.

**같은 노트북 4개를 라운드마다 다시 돌립니다.** 노트북이 Drive `eq12_rk`의 앞 라운드 결정을 읽어 이번 라운드를 고릅니다.
앞 라운드가 채택되지 않았거나 라운드 5까지 끝났으면 "더 돌릴 라운드가 없습니다"를 보이고 끝납니다.

방법은 `results/explore/eq12_20261118/사전등록.md` 11절(추가 탐색)에 적었습니다.

- 코드는 Drive의 `FutureTraffic_EQ12FINAL.zip`(바탕)에 `FutureTraffic_EQ12RK_patch.zip`(바뀐 파일만)을 얹어 씁니다. 얹은 뒤 모든 파일을 EQ12RK 목록의 SHA-256과 대조합니다.
- 런타임 유형 **CPU + 높은 RAM(CPU 8개)** 을 고르고 **런타임 → 모두 실행**을 누르세요. GPU는 필요 없습니다. 네 조각을 **동시에** 시작하세요.
- 한 라운드는 조각마다 어림 20~22시간입니다(점검 약 15분 → 자료 → 조각 0 학습 → 거르기 약 3시간).
- 끊기면(Colab 24시간 상한 포함) 그 노트북만 다시 **모두 실행**하세요. 같은 라운드의 끝난 판은 건너뜁니다.
- **요약 노트북은 따로 없습니다.** {last}
"""
LAST_0 = "이 조각(0)은 자기 판이 끝나면 다른 세 조각의 거르기를 기다렸다가 그 라운드의 요약과 결정(채택·미채택)까지 만듭니다. 맨 아래 칸에 표가 나오면 \"끝났어\"라고 알려 주세요. 결과: Drive `FutureTraffic/eq12_rk/round_<번호>/summary/`."
LAST_N = "이 조각이 끝나도 따로 할 일은 없습니다. 요약과 결정은 조각 0 노트북이 만듭니다."

SETUP = (prev.SETUP.replace('WORKSPACE = Path("/content/FutureTraffic_EQ12FINAL")', 'WORKSPACE = Path("/content/FutureTraffic_EQ12RK")')
         .replace('OUT = DRIVE / "eq12_final"', 'OUT = DRIVE / "eq12_rk"')
         .replace('ARCHIVE = DRIVE / "FutureTraffic_EQ12FINAL.zip"\n', 'ARCHIVE = DRIVE / "FutureTraffic_EQ12FINAL.zip"          # 바탕 묶음(EQ12FINAL, 서버 확인 끝)\nPATCH = DRIVE / "FutureTraffic_EQ12RK_patch.zip"          # EQ12RK에서 바뀐·새 파일만\n')
         .replace("for path in (ARCHIVE, NET12_ZIP,", "for path in (ARCHIVE, PATCH, NET12_ZIP,"))
assert 'PATCH = DRIVE / "FutureTraffic_EQ12RK_patch.zip"' in SETUP and 'OUT = DRIVE / "eq12_rk"' in SETUP and "(ARCHIVE, PATCH, NET12_ZIP," in SETUP and 'Path("/content/FutureTraffic_EQ12RK")' in SETUP

RUN_CELL = '''# 이번 라운드를 고른 뒤 점검 → 자료 → (조각 0) 학습 → 거르기. 백그라운드로 돌아 셀을 멈춰도 계속 돕니다. 끊기면 처음부터 다시 모두 실행하세요.
IM_ROOT, R1_ROOT = DRIVE / "eq12_im", DRIVE / "eq12_r1"
for need in (IM_ROOT / "models" / "done.json", R1_ROOT / "models" / "done.json", R1_ROOT / "summary" / "r1_summary.json", R1_ROOT / "data", R1_ROOT / "runs"):
    assert need.exists(), f"필요한 Drive 결과가 없습니다: {need}"
import subprocess
nxt = json.loads(subprocess.run([sys.executable, "src/eq12_rounds.py", "next", "--rk", str(OUT), "--r1", str(R1_ROOT)], cwd=WORKSPACE, check=True, capture_output=True, text=True).stdout)
print("이번 라운드:", nxt)
ROUND = nxt.get("round")
if ROUND is None:
    print("더 돌릴 라운드가 없습니다:", nxt["stop"], "| 방법 1 여러 라운드 결과 = 라운드", nxt["final_round"], "까지")
else:
    LOGS = OUT / "logs" / f"shard{SHARD}"

    def describe(name):
        s = colab.read_json(OUT / f"round_{ROUND}" / "status" / f"shard{SHARD}.json") or {}
        return f"[라운드 {ROUND} {s.get('phase', '?')}] {s.get('finished', 0)}/{s.get('jobs', '?')}판, 실패 {s.get('failed', 0)}, 끝 {s.get('done', False)}"

    pids = colab.launch({f"eq12rk_r{ROUND}_shard{SHARD}": ["src/eq12_rounds.py", "run", "--round", str(ROUND), "--im", str(IM_ROOT), "--r1", str(R1_ROOT), "--rk", str(OUT),
                                                          "--work", "/content/eq12k", "--shard", str(SHARD), "--shards", "4", "--workers", str(CPUS)]}, WORKSPACE, LOGS)
    code = colab.watch(pids, LOGS, 300, describe)
    assert code == 0, "오류가 났습니다. 위 로그를 저에게 보내 주세요(다시 실행하면 끝난 일은 건너뜁니다)."
    print(f"라운드 {ROUND} 이 조각 끝.")'''

SUMMARY_CELL = '''# (조각 0만) 이번 라운드의 네 조각 거르기가 모두 끝날 때까지 5분마다 확인한 뒤 요약·결정(SUMO 없음).
if ROUND is not None:
    def statuses():
        return [colab.read_json(OUT / f"round_{ROUND}" / "status" / f"shard{s}.json") or {} for s in range(4)]

    while True:
        ss = statuses()
        if any(s.get("ok") is False or (s.get("done") and s.get("failed", 0)) for s in ss):
            raise AssertionError(f"멈춘 조각이 있습니다: {ss}. 그 조각 노트북을 다시 모두 실행한 뒤 이 노트북을 다시 실행하세요.")
        if all(s.get("phase") == "screen" and s.get("done") for s in ss):
            break
        print(time.strftime("%H:%M"), "다른 조각 기다리는 중:", [f"{s.get('phase', '?')} {s.get('finished', 0)}/{s.get('jobs', '?')}" for s in ss], flush=True)
        time.sleep(300)
    SUM = OUT / f"round_{ROUND}" / "summary"
    code = colab.run_live(["src/eq12_rounds.py", "summary", "--round", str(ROUND), "--im", str(IM_ROOT), "--r1", str(R1_ROOT), "--rk", str(OUT), "--out", str(SUM)], WORKSPACE, check=False)
    if (SUM / f"r{ROUND}_summary.md").exists():
        display(Markdown((SUM / f"r{ROUND}_summary.md").read_text()))
    print("요약 코드:", code, "(0이면 끝)")'''


def notebook(name: str) -> dict:
    shard = int(name.removeprefix("shard"))
    steps = [SETUP.format(shard=shard), ZIP_CELL, NET12_CELL, PACKAGES_CELL, TESTS_CELL, RUN_CELL] + ([SUMMARY_CELL] if shard == 0 else [])
    intro = RUN_INTRO.format(shard=shard, last=LAST_0 if shard == 0 else LAST_N)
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
    """여러 런타임이 동시에 쓰는 Drive 폴더(미리 만들어 둔다, 272절). 노트북 준비 칸이 보는 runs·status·logs와 라운드 2~5 폴더."""
    per = ["check", "check/data", "check/runs", "data", "runs", "models", "models/M", "models/P", "models/M/holdout", "models/P/holdout", "status", "summary"]
    return ["runs", "status", *(f"logs/shard{s}" for s in range(SHARDS)), *(f"round_{k}/{p}" for k in ROUNDS for p in per)]


def validate_package(archive: Path) -> dict:
    manifest = validate_archive(archive)
    if manifest.get("experiment") != EXPERIMENT or manifest.get("source_models_included") is not False:
        raise ValueError("EQ12RK 묶음이 아니거나 모델·결과가 들어 있습니다.")
    for name in REQUIRED_FILES + EXTRA_FILES:
        if name not in manifest["files"]:
            raise ValueError(f"EQ12RK 묶음에 필요한 파일이 없습니다: {name}")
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
            raise FileNotFoundError(f"EQ12RK 묶음 입력이 없습니다: {name}")
    sha = lambda p: hashlib.sha256((PROJECT / p).read_bytes()).hexdigest()  # noqa: E731
    lock = json.loads((PROJECT / "config/arena3_v1.json").read_text())
    manifest = {"kind": KIND, "experiment": EXPERIMENT, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **original.git_state(), "files": {}, "source_models_included": False,
                "lock_sha256": sha("config/arena3_v1.json"), "platoon0_config_sha256": sha("config/explore_platoon0_v1.json"), "plan_sha256": sha(PREREG),
                "eq12_fixc_config_sha256": sha("config/eq12_fixc_v1.json"), "eq12_teach_config_sha256": sha("config/eq12_teach_v1.json"), "eq12_im_config_sha256": sha("config/eq12_im_v1.json"),
                "eq12_r1_config_sha256": sha("config/eq12_r1_v1.json"), "eq12_p2_config_sha256": sha("config/eq12_p2_v1.json"), "eq12_final_config_sha256": sha("config/eq12_final_v1.json"), "eq12_rk_config_sha256": sha("config/eq12_rk_v1.json"),
                "min_green_sha256": sha("config/eq12_min_green_v1.json"), "vehicle_wait_sha256": sha("config/eq12_vehicle_wait_v1.json"),
                "rules_sha256": sha("results/explore/eq12_20261118/safety/rules.json"),
                "all_red_sha256": sha("results/explore/eq12_20261118/pet/all_red.json"), "environment_fingerprint": lock["environment"]["fingerprint"], "notebook_sha256": notebook_sha}
    missing = sorted(k for k in set(re.findall(r"package_manifest\['([a-z0-9_]+)'\]", ZIP_CELL)) if k not in manifest)
    if missing:
        raise ValueError(f"노트북 ZIP 칸이 읽는 묶음 정보가 없습니다: {missing}")
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".eq12rk_package_", suffix=".zip", dir=out.parent)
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
