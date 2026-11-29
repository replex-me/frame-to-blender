"""Export page observations and representative frame fingerprints, never video."""

import argparse
import gzip
import json
from pathlib import Path

from fingerprint import fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    job = json.loads((args.run / "job.json").read_text())
    indices = sorted({round(i * (job["frames"] - 1) / 8) for i in range(9)})
    header = {key: job[key] for key in ("fps", "frames", "size", "stride")}
    header.update(
        format="frame-to-blender-observations-v1",
        source_sha256=job.get("observation_source_sha256", job["sha256"]),
        fingerprint_frames=indices,
        fingerprints=fingerprint(job["video"], indices),
    )
    # Exclusive creation protects existing published observations.
    with args.output.open("xb") as raw, gzip.open(
        raw, "wt", encoding="utf-8"
    ) as stream:
        stream.write(json.dumps(header, ensure_ascii=False) + "\n")
        for i in range(job["frames"]):
            page = json.loads((args.run / "pages" / f"{i:08}.json").read_text())
            if page.get("frame") != i:
                raise ValueError(f"프레임 번호가 잘못됐습니다: {i}")
            stream.write(json.dumps(page, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
