"""EQ12N13 V2(추가 탐색, 새 교차로 3곳 붙이기) Colab 덧묶음(FutureTraffic_EQ12N13_patch.zip)과 노트북 4개를 만든다.
조각 k = 고정 판의 k번째 몫 + EQ12UN 신경망 k(unA42·unA43·unB42·unB43)의 H·C 판. 신경망 1,500판 저장이 Drive에 생길 때까지 기다린다. 조각 0이 요약.
노트북은 'EQ12FINAL 묶음(Drive 서버 확인 끝) + 바뀐 파일만 든 덧묶음'을 쓴다(356절과 같은 방식). 얹은 뒤 모든 파일을 전체 목록의 SHA-256과 대조한다.
  .venv/bin/python src/eq12_n13_package.py
  .venv/bin/python src/eq12_n13_package.py --verify <zip>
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

import eq12_im_package as base
import eq12_un_package as unp
from explore_nn12_package import NET12_CELL, PACKAGES_CELL, _wrap
from explore_weight_package import KIND, _safe_name, validate_archive

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "results/colab/FutureTraffic_EQ12N13.zip"
PATCH_OUT = PROJECT / "results/colab/FutureTraffic_EQ12N13_patch.zip"
BASE_ZIP = unp.BASE_ZIP
BASE_EXPERIMENT = unp.BASE_EXPERIMENT
SHARDS = 4
MODELS = unp.MODELS
NOTEBOOKS = {f"shard{s}": PROJECT / f"notebooks/EQ12N13_shard{s}.ipynb" for s in range(SHARDS)}
EXPERIMENT = "EQ12N13_V2"
PREREG = unp.PREREG
EXTRA_FILES = unp.EXTRA_FILES
NET13 = "results/explore/eq12_20261118/n13/net15.net.xml"
REQUIRED_FILES = ("src/eq12_new13.py", "src/eq12_n13_package.py", "config/eq12_n13_v2.json", "tests/test_eq12_new13.py", NET13,
                  *unp.REQUIRED_FILES, *(p.relative_to(PROJECT).as_posix() for p in NOTEBOOKS.values()))
PROTECTED_NAMES = {*unp.PROTECTED_NAMES, "FutureTraffic_EQ12UN.zip", "FutureTraffic_EQ12UN_patch.zip"}

ZIP_CELL = (unp.ZIP_CELL.replace('"EQ12UN_V1"', '"EQ12N13_V2"').replace("EQ12UN 덧묶음", "EQ12N13 덧묶음").replace("EQ12UN 전체", "EQ12N13 전체")
            .replace("EQ12UN에서", "EQ12N13에서"))
assert '"EQ12N13_V2"' in ZIP_CELL and "EQ12UN" not in ZIP_CELL
TESTS_CELL = unp.TESTS_CELL

RUN_INTRO = """# EQ12N13 V2 — 새 교차로 3곳 붙이기(추가 탐색), 조각 {shard} (네 조각을 런타임 하나씩)

지도에 신호가 없던 세 곳(204817·203037·cluster_634204_634264)에 신호를 새로 달고, EQ12UN의 곳 구분 없는 신경망이 다시 배우지 않고 그 곳들을 다루는지 봅니다.
- 고정: 15곳 모두 고정(12곳 = 보정 고정신호, 새 곳 = 시간대별 고정 계획)
- H: 12곳은 신경망, 새 3곳은 고정 계획 / C: 15곳 모두 신경망
주 질문은 새 곳마다 구간 지연에서 C가 H보다 짧은가입니다. 검증 2일 46조각 × SUMO 난수 3.

**이 노트북(조각 {shard})이 하는 일:** {role}

방법은 `results/explore/eq12_20261118/사전등록.md` 14절(추가 탐색)에 적었습니다.

- 코드는 Drive의 `FutureTraffic_EQ12FINAL.zip`(바탕)에 `FutureTraffic_EQ12N13_patch.zip`(바뀐 파일만)을 얹어 씁니다. 얹은 뒤 모든 파일을 EQ12N13 목록의 SHA-256과 대조합니다.
- 런타임 유형 **CPU + 높은 RAM(CPU 8개)** 을 고르고 **런타임 → 모두 실행**을 누르세요. GPU는 필요 없습니다. 네 조각을 **동시에** 시작해도 됩니다.
- 처음 약 10분은 점검입니다(지도 대조, 만든 차, 새 곳 신호가 고정 계획과 같은지, 넘겨받아 판단하는지). 다르면 멈춥니다.
- 신경망 판은 EQ12UN의 1,500판 저장(Drive `FutureTraffic/eq12_un/train/<신경망>/marks/e1500`)이 생길 때까지 10분마다 기다립니다. EQ12UN이 끝난 뒤 시작해도 됩니다.
- 끊기면 그 노트북만 다시 **모두 실행**하세요. 끝난 판은 건너뛰고 이어 갑니다.
- **요약 노트북은 따로 없습니다.** {last}
"""
ROLE = "고정 판 약 35개를 먼저 돌린 뒤, 신경망 {model}의 H·C 판 276개를 돌립니다(어림 3~4시간, 신경망을 기다리는 시간 빼고)."
LAST_0 = "이 조각(0)은 자기 일이 끝나면 다른 세 조각을 기다렸다가 요약까지 만듭니다. 맨 아래 칸에 표가 나오면 \"끝났어\"라고 알려 주세요. 결과: Drive `FutureTraffic/eq12_n13v2/summary/`(1곳짜리 옛 판 `eq12_n13`과 섞이지 않게 폴더를 나눔)."
LAST_N = unp.LAST_N

SETUP = (unp.SETUP.replace("FutureTraffic_EQ12UN_patch.zip", "FutureTraffic_EQ12N13_patch.zip").replace('Path("/content/FutureTraffic_EQ12UN")', 'Path("/content/FutureTraffic_EQ12N13")')
         .replace('OUT = DRIVE / "eq12_un"', 'OUT = DRIVE / "eq12_n13v2"').replace("EQ12UN에서", "EQ12N13에서"))
assert 'PATCH = DRIVE / "FutureTraffic_EQ12N13_patch.zip"' in SETUP and 'OUT = DRIVE / "eq12_n13v2"' in SETUP and "EQ12UN" not in SETUP

RUN_CELL = '''# 점검 → 고정 판 → (신경망 저장을 기다림) → 신경망 H·C 판. 백그라운드로 돌아 셀을 멈춰도 계속 돕니다. 끊기면 처음부터 다시 모두 실행하세요.
MODELS_ROOT = DRIVE / "eq12_un" / "train"
assert (DRIVE / "eq12_un").exists(), "Drive에 EQ12UN 결과 폴더(eq12_un)가 없습니다."
LOGS = OUT / "logs" / f"shard{SHARD}"
MODELS = ("unA42", "unA43", "unB42", "unB43")

def describe(name):
    s = colab.read_json(OUT / "status" / f"shard{SHARD}.json") or {}
    if s.get("phase") == "wait_model":
        t = colab.read_json(DRIVE / "eq12_un" / "train" / MODELS[SHARD] / "status.json") or {}
        return f"[신경망 기다림 {MODELS[SHARD]}] EQ12UN 학습 {t.get('episodes', 0)}/{t.get('budget', '?')}판 | 이 조각 {s.get('finished', 0)}/{s.get('jobs', '?')}판"
    return f"[{s.get('phase', '?')}] {s.get('finished', 0)}/{s.get('jobs', '?')}판, 실패 {s.get('failed', 0)}, 끝 {s.get('done', False)}"

pids = colab.launch({f"eq12n13_shard{SHARD}": ["src/eq12_new13.py", "run", "--models", str(MODELS_ROOT), "--out", str(OUT), "--work", "/content/eq12n", "--shard", str(SHARD), "--workers", str(CPUS)]}, WORKSPACE, LOGS)
code = colab.watch(pids, LOGS, 300, describe)
assert code == 0, "오류가 났습니다. 위 로그를 저에게 보내 주세요(다시 실행하면 끝난 일은 건너뜁니다)."
print("이 조각 끝.")'''

SUMMARY_CELL = '''# (조각 0만) 네 조각이 모두 끝날 때까지 5분마다 확인한 뒤 요약(SUMO 없음).
def statuses():
    return [colab.read_json(OUT / "status" / f"shard{s}.json") or {} for s in range(4)]

while True:
    ss = statuses()
    if any(s.get("ok") is False or (s.get("done") and s.get("failed", 0)) for s in ss):
        raise AssertionError(f"멈춘 조각이 있습니다: {ss}. 그 조각 노트북을 다시 모두 실행한 뒤 이 노트북을 다시 실행하세요.")
    if all(s.get("phase") == "done" and s.get("done") for s in ss):
        break
    print(time.strftime("%H:%M"), "다른 조각 기다리는 중:", [f"{s.get('phase', '?')} {s.get('finished', 0)}/{s.get('jobs', '?')}" for s in ss], flush=True)
    time.sleep(300)
code = colab.run_live(["src/eq12_new13.py", "summary", "--root", str(OUT), "--out", str(OUT / "summary")], WORKSPACE, check=False)
if (OUT / "summary" / "n13_summary.md").exists():
    display(Markdown((OUT / "summary" / "n13_summary.md").read_text()))
print("요약 코드:", code, "(0이면 끝)")'''


def notebook(name: str) -> dict:
    shard = int(name.removeprefix("shard"))
    steps = [SETUP.format(shard=shard), ZIP_CELL, NET12_CELL, PACKAGES_CELL, TESTS_CELL, RUN_CELL] + ([SUMMARY_CELL] if shard == 0 else [])
    intro = RUN_INTRO.format(shard=shard, role=ROLE.format(model=MODELS[shard]), last=LAST_0 if shard == 0 else LAST_N)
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
    """여러 런타임이 동시에 쓰는 Drive 폴더(eq12_n13v2 아래, 미리 만들어 둔다, 272절). 옛 1곳 판(eq12_n13)과 나눈다(365절)."""
    return ["runs", "status", "summary", "check", *(f"logs/shard{s}" for s in range(SHARDS))]


def validate_package(archive: Path) -> dict:
    manifest = validate_archive(archive)
    if manifest.get("experiment") != EXPERIMENT or manifest.get("source_models_included") is not False:
        raise ValueError("EQ12N13 묶음이 아니거나 모델·결과가 들어 있습니다.")
    for name in REQUIRED_FILES + EXTRA_FILES:
        if name not in manifest["files"]:
            raise ValueError(f"EQ12N13 묶음에 필요한 파일이 없습니다: {name}")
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
            raise FileNotFoundError(f"EQ12N13 묶음 입력이 없습니다: {name}")
    sha = lambda p: hashlib.sha256((PROJECT / p).read_bytes()).hexdigest()  # noqa: E731
    lock = json.loads((PROJECT / "config/arena3_v1.json").read_text())
    manifest = {"kind": KIND, "experiment": EXPERIMENT, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **original.git_state(), "files": {}, "source_models_included": False,
                "lock_sha256": sha("config/arena3_v1.json"), "platoon0_config_sha256": sha("config/explore_platoon0_v1.json"), "plan_sha256": sha(PREREG),
                "eq12_fixc_config_sha256": sha("config/eq12_fixc_v1.json"), "eq12_teach_config_sha256": sha("config/eq12_teach_v1.json"), "eq12_im_config_sha256": sha("config/eq12_im_v1.json"),
                "eq12_r1_config_sha256": sha("config/eq12_r1_v1.json"), "eq12_p2_config_sha256": sha("config/eq12_p2_v1.json"), "eq12_final_config_sha256": sha("config/eq12_final_v1.json"),
                "eq12_rk_config_sha256": sha("config/eq12_rk_v1.json"), "eq12_p2x_config_sha256": sha("config/eq12_p2x_v1.json"), "eq12_un_config_sha256": sha("config/eq12_un_v1.json"),
                "eq12_n13_config_sha256": sha("config/eq12_n13_v2.json"), "net13_sha256": sha(NET13),
                "min_green_sha256": sha("config/eq12_min_green_v1.json"), "vehicle_wait_sha256": sha("config/eq12_vehicle_wait_v1.json"),
                "rules_sha256": sha("results/explore/eq12_20261118/safety/rules.json"),
                "all_red_sha256": sha("results/explore/eq12_20261118/pet/all_red.json"), "environment_fingerprint": lock["environment"]["fingerprint"], "notebook_sha256": notebook_sha}
    missing = sorted(k for k in set(re.findall(r"package_manifest\['([a-z0-9_]+)'\]", ZIP_CELL)) if k not in manifest)
    if missing:
        raise ValueError(f"노트북 ZIP 칸이 읽는 묶음 정보가 없습니다: {missing}")
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".eq12n13_package_", suffix=".zip", dir=out.parent)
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


apply_patch = unp.apply_patch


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
