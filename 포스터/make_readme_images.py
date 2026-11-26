"""README에 넣을 포스터 그림 두 개를 만든다.

- 포스터/포스터_미리보기.jpg: 포스터 전체(가로 1400px)
- 포스터/그림/포스터_공유PPO_동시제어.png: 포스터의 '하나의 신경망을 공유하는 PPO 동시 신호 제어' 구조도

원본은 SOFTCON 제출 포스터 PDF(softcon/포스터.pdf, Git에 넣지 않음)다. pdftoppm(poppler)이 필요하다.
실행: .venv/bin/python 포스터/make_readme_images.py [포스터 PDF 경로]
"""
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PDF = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "softcon" / "포스터.pdf"
PREVIEW = ROOT / "포스터" / "포스터_미리보기.jpg"
DIAGRAM = ROOT / "포스터" / "그림" / "포스터_공유PPO_동시제어.png"
DPI = 100
PREVIEW_WIDTH = 1400
# 구조도 자리: 포스터 가로를 1414로 놓고 잰 좌표(왼쪽, 위, 오른쪽, 아래)
DIAGRAM_BOX_1414 = (105, 712, 720, 1157)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        stem = Path(tmp) / "poster"
        subprocess.run(["pdftoppm", "-r", str(DPI), "-png", "-singlefile", str(PDF), str(stem)], check=True)
        page = Image.open(f"{stem}.png").convert("RGB")
    w, h = page.size
    page.resize((PREVIEW_WIDTH, round(h * PREVIEW_WIDTH / w)), Image.LANCZOS).save(
        PREVIEW, quality=85, optimize=True, progressive=True)
    scale = w / 1414
    page.crop(tuple(round(v * scale) for v in DIAGRAM_BOX_1414)).save(DIAGRAM, optimize=True)
    print(PREVIEW)
    print(DIAGRAM)


if __name__ == "__main__":
    main()
