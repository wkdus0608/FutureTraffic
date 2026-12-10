"""SUMO 화면(sumo-gui) 시연. 기존 신호(fixed) 또는 공유 PPO(ai)가 12개 교차로를 제어하는 모습을 본다.

평가와 같은 실행기(ft3.sim_fast.run_window_fast)를 그대로 쓰고, 실행 파일만 sumo-gui로 바꾼다.
준비 30분은 화면 없이 먼저 계산해 저장해 두고, 화면은 신호를 넘겨받는 시점부터 시작한다.

  .venv/bin/python src/demo_gui.py ai
  .venv/bin/python src/demo_gui.py fixed
  .venv/bin/python src/demo_gui.py both    # 왼쪽 고정신호, 오른쪽 AI

시연용이다. 한 조각 한 번의 숫자는 성능 근거가 아니다(SUMO 시뮬레이션).
"""
from __future__ import annotations

import argparse
import contextlib
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from ft3 import sim_fast as sf  # noqa: E402

M2_DIR = PROJECT / "results/explore/eq12_20261118/p2/colab/train/seed_43/marks/e1500"
CACHE = Path(tempfile.gettempdir()) / "futuretraffic_demo"
LABEL = {"fixed": "기존 신호(고정신호)", "ai": "AI 신호(공유 PPO)"}


def ensure_display() -> None:
    """macOS의 sumo-gui는 XQuartz 화면이 있어야 뜬다. 꺼져 있으면 켜고, 못 켜면 고치는 방법을 알려 준다."""
    xdpyinfo = "/opt/X11/bin/xdpyinfo"
    if sys.platform != "darwin":
        return
    if not Path(xdpyinfo).exists():
        raise SystemExit("XQuartz가 필요합니다: https://www.xquartz.org 에서 설치한 뒤 다시 로그인하세요.")

    def ready() -> bool:
        # XQuartz 설치 뒤 다시 로그인하기 전에는 DISPLAY가 연결되지 않는 주소일 수 있어 :0도 시도한다.
        for display in (os.environ.get("DISPLAY"), ":0"):
            if display and subprocess.run([xdpyinfo, "-display", display], capture_output=True).returncode == 0:
                os.environ["DISPLAY"] = display
                return True
        return False

    if ready():
        return
    sock = Path("/tmp/.X11-unix")
    if not sock.is_dir() or sock.stat().st_uid != 0:
        raise SystemExit("XQuartz 소켓 폴더가 없습니다. 아래 명령을 한 번 실행한 뒤(비밀번호 입력) 다시 시도하세요.\n"
                         "  sudo install -d -o root -g wheel -m 1777 /tmp/.X11-unix")
    subprocess.run(["open", "-a", "XQuartz"], check=False)
    for _ in range(20):
        time.sleep(1)
        if ready():
            return
    raise SystemExit("XQuartz 화면이 열리지 않습니다. 맥을 재시동한 뒤 다시 시도하세요.")


def screen_size() -> tuple[int, int]:
    """XQuartz 화면 크기. 알 수 없으면 1440x870으로 본다."""
    try:
        out = subprocess.run(["/opt/X11/bin/xdpyinfo"], capture_output=True, text=True).stdout
        w, h = re.search(r"dimensions:\s+(\d+)x(\d+)", out).groups()
        return int(w), int(h)
    except (OSError, AttributeError):
        return 1440, 870


def run_both(a: argparse.Namespace) -> int:
    """왼쪽에 고정신호, 오른쪽에 AI 창을 함께 띄운다."""
    # 두 창이 같은 준비 계산을 두 번 하지 않게 먼저 한 번 만들어 둔다.
    print("준비 30분을 계산합니다(처음 한 번만 오래 걸립니다)...", flush=True)
    sf.build_handover_snapshot(a.date, a.hour, a.seed, CACHE / "snapshots", rules_13d_v2=False)
    w, h = screen_size()
    half = w // 2
    common = [a.date, str(a.hour), str(a.seed), str(a.delay), a.focus, str(a.zoom_m)]
    flags = ["--date", "--hour", "--seed", "--delay", "--focus", "--zoom-m"]
    args = [v for pair in zip(flags, common) for v in pair]
    if a.minutes:
        args += ["--minutes", str(a.minutes)]
    print("왼쪽 창 = 기존 신호(고정신호), 오른쪽 창 = AI 신호(공유 PPO). Ctrl+C로 둘 다 닫습니다.", flush=True)
    procs = [subprocess.Popen([sys.executable, "-u", __file__, policy, *args,
                               "--window-pos", f"{x},25", "--window-size", f"{half},{h - 50}"])
             for policy, x in (("fixed", 0), ("ai", half))]
    try:
        return max(p.wait() for p in procs)
    except KeyboardInterrupt:
        for p in procs:
            p.terminate()
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("policy", choices=[*sorted(LABEL), "both"], nargs="?", default="ai")
    ap.add_argument("--date", default="20220823")
    ap.add_argument("--hour", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--delay", type=int, default=100, help="화면에서 시뮬레이션 1초마다 쉬는 시간(ms). 클수록 느리다")
    ap.add_argument("--minutes", type=float, help="이만큼만 보여 주고 닫는다(기본 60분)")
    ap.add_argument("--focus", default="204820", help="처음에 확대할 교차로(기본 석천사거리). all이면 전체 지도")
    ap.add_argument("--zoom-m", type=float, default=150, help="확대 범위(교차로 중심에서 m)")
    ap.add_argument("--window-size", default="1200,900", help="창 크기 가로,세로")
    ap.add_argument("--window-pos", help="창 위치 x,y")
    a = ap.parse_args()
    ensure_display()
    if a.policy == "both":
        return run_both(a)

    make_chooser = None
    if a.policy == "ai":
        import eq12_ppo as ppo

        weights = ppo.load_mark(M2_DIR)
        make_chooser = lambda x: ppo.Greedy(weights)  # noqa: E731

    print(f"[1/2] {a.date} {a.hour:02d}시 준비 30분을 계산합니다(처음 한 번만 오래 걸립니다)...", flush=True)
    sf.build_handover_snapshot(a.date, a.hour, a.seed, CACHE / "snapshots", rules_13d_v2=False)

    until = None
    if a.minutes:
        until = sf.er.handover_of(a.date, a.hour) + int(a.minutes * 60)

    build_cmd, open_sumo = sf._build_sumo_cmd, sf.open_sumo

    def gui_cmd(**kwargs):
        cmd = build_cmd(**kwargs)
        cmd[0] = str(Path(cmd[0]).with_name("sumo-gui"))
        cmd += ["--start", "true", "--quit-on-end", "true", "--delay", str(a.delay),
                "--window-size", a.window_size]
        if a.window_pos:
            cmd += ["--window-pos", a.window_pos]
        return cmd

    @contextlib.contextmanager
    def open_and_zoom(cmd, backend="auto"):
        with open_sumo(cmd, backend="traci") as (conn, used):
            view = "View #0"
            conn.gui.setSchema(view, "real world")
            if a.focus != "all":
                x, y = conn.junction.getPosition(a.focus)
                r = a.zoom_m
                conn.gui.setBoundary(view, x - r, y - r, x + r, y + r)
            yield conn, used

    sf._build_sumo_cmd, sf.open_sumo = gui_cmd, open_and_zoom

    print(f"[2/2] SUMO 화면을 엽니다: {LABEL[a.policy]}", flush=True)
    # 창을 여러 개 띄워도 작업 폴더가 겹치지 않게 프로세스 번호를 붙인다.
    job = {"name": f"demo_{a.policy}_{os.getpid()}","date": a.date, "hour": a.hour, "seed": a.seed, "policy": a.policy,
           "work": str(CACHE / "work"), "until": until}
    try:
        r = sf.run_window_fast(job, make_chooser, backend="traci", rules_13d_v2=False,
                               handover_cache_dir=CACHE / "snapshots")
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ != "FatalTraCIError":
            raise
        print("SUMO 창이 닫혀 시연을 마칩니다.")
        return 0
    if not a.minutes and r["network"]:
        print(f"{LABEL[a.policy]} 도로망 평균 지연 {r['network']['mean_delay_s']:.1f}초 (이 한 조각 기준)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
