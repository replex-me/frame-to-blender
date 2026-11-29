"""Generate an original five-frame moving mannequin and its known annotations."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

import anatomy as A
from dance import pagefile, prepare, write
from skin_render import draw


def demo(destination, stride):
    destination.mkdir(parents=True, exist_ok=False)
    movie = destination / "input.mp4"
    video = cv2.VideoWriter(str(movie), cv2.VideoWriter_fourcc(*"mp4v"), 12, (320, 240))
    if not video.isOpened():
        raise OSError("예제 영상 생성 실패")
    pages = []
    for i in range(5):
        body = A.REST.copy() + [i * 0.035 - 0.07, 3.0, 1.0]
        camera = np.array([0.0, 0.0, 1.0])
        image = np.full((240, 320, 3), 24, np.uint8)
        draw(image, body[None], None, 1, camera=(camera, np.eye(3), 320))
        video.write(image)
        uv = (body - camera)[:, [0, 2]] / body[:, 1:2] * [320, -320] + [160, 120]
        marks = {str(j): [*uv[j], "visible"] for j in range(17)}
        pages.append(dict(frame=i, actors={"0": marks}, facing={"0": "front"}))
    video.release()
    run = destination / "job"
    prepare(movie, run, stride)
    for page in pages:
        i = page["frame"]
        if i % stride == 0 or i == len(pages) - 1:
            write(pagefile(run, i), page)
    print(run)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("--stride", type=int, choices=(1, 2), default=1)
    args = p.parse_args()
    demo(args.destination, args.stride)
