"""Import published observations into a new local run for the matching clip."""
import argparse
import gzip
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import dance
from fingerprint import fingerprint, mismatch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path, help='exact source clip used for the observations')
    parser.add_argument('observations', type=Path, help='observations.jsonl.gz')
    parser.add_argument('--run', type=Path, required=True, help='new, empty run directory')
    args = parser.parse_args()
    run = args.run.resolve()
    if run.exists() and (not run.is_dir() or any(run.iterdir())):
        parser.error('작업 폴더는 없거나 비어 있어야 합니다.')
    run.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.observations, 'rt', encoding='utf-8') as stream:
        header = json.loads(stream.readline())
        if header.get('format') != 'frame-to-blender-observations-v1':
            raise ValueError('지원하지 않는 관측자료 형식입니다.')
        with tempfile.TemporaryDirectory(prefix='.import-', dir=run.parent) as directory:
            scratch = Path(directory) / 'run'
            dance.prepare(args.video, scratch, header['stride'])
            job = json.loads((scratch / 'job.json').read_text())
            for key in ('fps', 'frames', 'size', 'stride'):
                if job[key] != header[key]:
                    raise ValueError(f'영상 정보가 관측자료와 다릅니다: {key}')
            if mismatch(header['fingerprints'], fingerprint(args.video, header['fingerprint_frames'])):
                raise ValueError('대표 프레임이 관측자료의 원본 구간과 다릅니다.')
            if header.get('source_sha256'):
                job['observation_source_sha256'] = header['source_sha256']
                dance.write(scratch / 'job.json', job)
            for expected in range(job['frames']):
                line = stream.readline()
                if not line:
                    raise ValueError(f'관측자료가 중간에 끝났습니다: {expected}')
                row = json.loads(line)
                if row.get('frame') != expected:
                    raise ValueError(f'프레임 순서가 잘못됐습니다: {expected}')
                dance.write(dance.pagefile(scratch, expected), row)
            if stream.readline():
                raise ValueError('관측자료에 예상하지 못한 추가 행이 있습니다.')
            dance.observations(job, scratch)
            if run.exists():
                run.rmdir()
            shutil.move(str(scratch), str(run))
    print(f'관측자료를 가져왔습니다: {run}')


if __name__ == '__main__':
    main()
