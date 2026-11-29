# 두 번째 팀 공연 재현하기

## 전신 자세 보정 예비판 재현하기

이 판본은 [전신 자세 보정 예비판](https://github.com/replex-me/frame-to-blender/releases/tag/second-couple-posture-preview)의 관측자료와 기존 동작 자료를 함께 사용합니다. 기존 구두·무릎 예비판과 연속 동작 예비판의 자료는 각각 해당 판본을 재현하는 데 사용합니다. 공개 영상에는 모형만 나오며 원본 공연 영상과 음원은 배포하지 않습니다.

아래 원본 준비 안내대로 공연 클립을 만들고, 저장소 최상위 폴더에서 [실행 환경](../../README.md#실행-환경)을 준비한 뒤 다음 명령을 실행하세요. 작업 폴더는 새로 만듭니다.

```sh
curl -fL -o observations.jsonl.gz https://github.com/replex-me/frame-to-blender/releases/download/second-couple-posture-preview/observations.jsonl.gz
curl -fL -o base-motion.npz https://github.com/replex-me/frame-to-blender/releases/download/second-couple-posture-preview/base-motion.npz
.venv/bin/python examples/second-couple/import_observations.py second-couple.mp4 observations.jsonl.gz --run runs/second-couple-posture
.venv/bin/python dance.py reconcile --run runs/second-couple-posture --base-motion base-motion.npz
```

`reconcile`은 입력 영상과 기존 동작의 출처, 프레임·인물·장면 구성, 기존 관절 표식과 그 출처를 확인합니다. 이 조건이 달라 거부되면 해당 작업 폴더에서 `dance.py fit`으로 전체 계산을 수행합니다. 결과는 `runs/second-couple-posture/motion.blend`, `motion.npz`, `comparison.mp4`에 생성됩니다. 비교 영상은 원본이 위, 모형이 아래입니다. 계산된 결과를 원본의 같은 프레임과 연속 재생으로 대조하고, 관측에 사용한 점과 독립적으로 다시 확인한 범위를 구별해 기록합니다.

## 이전 예비판과 원본 준비

구두와 무릎을 다시 맞춘 예비판을 재현할 때는 [해당 판본의 관측자료](https://github.com/replex-me/frame-to-blender/releases/download/second-couple-stance-preview/observations.jsonl.gz)를 아래 가져오기 명령에 넣으세요. [원본과 대조한 범위](https://github.com/replex-me/frame-to-blender/releases/tag/second-couple-stance-preview)

이전 연속 동작 예비판을 재현할 때는 [새 관측자료](https://github.com/replex-me/frame-to-blender/releases/download/second-couple-continuity-preview/observations.jsonl.gz)를 받으세요. 아래의 원본 구간과 가져오기 명령은 같습니다. [예비판의 검증 결과](https://github.com/replex-me/frame-to-blender/releases/tag/second-couple-continuity-preview)

[지정된 결승 영상](https://www.youtube.com/watch?v=1y5dVVf9RDM&t=103s)에서 두 번째 팀의 공연을 2,875장으로 잘라, 두 사람의 보이는 자세를 프레임마다 읽었습니다. 관측자료에는 직접 보이는 점과 옷·몸의 윤곽에서 읽은 점 94,882개가 들어 있습니다. 영상과 음원은 관측자료에 포함되어 있지 않습니다. 재현하려면 원본 영상을 직접 준비하고 관측자료를 내려받으세요. [관측자료 내려받기](https://github.com/replex-me/frame-to-blender/releases/download/second-couple-direct/observations.jsonl.gz)

원본의 0부터 세는 2467~5341번 프레임을 사용합니다. 해당 클립은 2875장, 1920 × 1080, 초당 24000/1001장입니다. 원본이 그 규격과 프레임 순서를 유지한 경우 아래 명령으로 클립을 만들 수 있습니다. 사용 권한이 있는 파일을 입력하세요.

```sh
ffmpeg -i source.mp4 -vf 'trim=start_frame=2467:end_frame=5342,setpts=PTS-STARTPTS' -af 'atrim=start=102.894458333:end=222.805916667,asetpts=PTS-STARTPTS' -c:v libx264 -crf 16 -c:a aac second-couple.mp4
```

저장소 최상위 폴더에서 [설치 안내](../../README.md#실행-환경)를 따른 뒤 실행합니다. 관측자료 경로는 내려받은 위치로 바꾸세요.

```sh
.venv/bin/python examples/second-couple/import_observations.py second-couple.mp4 /path/to/observations.jsonl.gz --run runs/second-couple
.venv/bin/python dance.py fit --run runs/second-couple
```

가져오기는 프레임 수, 해상도, 프레임률과 공연의 여러 시점에서 뽑은 화면의 지각 해시를 검사합니다. 영상 파일의 바이트가 달라도 화면이 유사하면 통과할 수 있습니다. 대표 장면을 검사하는 방식이므로 모든 프레임이 완전히 일치함을 보장하지는 않습니다. 다른 편집본이나 크롭본이 거부되면 위 원본 구간과 프레임 순서를 확인하세요. 기존 작업 폴더는 덮어쓰지 않습니다.

완료되면 `runs/second-couple/motion.blend`에서 편집하고, `comparison.mp4`에서 원본과 모형을 위아래로 비교합니다. 배포 때 사용한 저장소 버전은 릴리스의 태그에서 확인할 수 있습니다. 가려진 부위와 깊이는 추정입니다.

원본을 다시 확인한 접촉점에는 확인 표시를 남깁니다. 잘못 연결된 관절 표식은 좌표를 보존한 채 신뢰 제외로 기록하며, 계산에서 제외하는 범위는 [작업 안내](../../AGENTS.md)에 설명합니다.

좌표와 접촉은 원본에 대조해 수정할 수 있습니다. 프레임 번호는 공연 클립의 첫 장을 0으로 합니다. 옷이나 몸의 윤곽에서 읽은 관절에는 그 근거를 표시했고, 몸을 가리는 구간에서는 관절과 깊이를 계산으로 추정했습니다.

### 원본과 같은 시점에서 비교하기

- 클립 23초 전후에 청록 원피스가 회색 재킷의 몸통을 가립니다. 원본에서 몸통 순서를 판별해 입력한 646장 모두에서 모형의 가슴과 허리 중점도 같은 순서였습니다. 손이 상대의 등 앞으로 넘어오는 동작은 몸통의 순서와 구별했습니다.
- 초반 포옹에서 상대의 등 뒤에 가려져야 할 회색 무용수의 팔이 옆으로 뻗는 장면이 남았습니다. 클립 약 24초와 36초에서 확인할 수 있습니다.
- 약 1분 4초에 회색 무용수가 한 발을 듭니다. 주변 15장에서 양쪽 앞꿈치를 다시 짚은 30점과 모형 사이 거리의 중앙값이 첫 직접판독본 239화소에서 수정본 22화소로 줄었습니다.
- 약 1분 26초에 회색 무용수의 굽힌 무릎은 모형에서 여전히 더 펴져 있습니다. 한 카메라에서 겹치는 두 다리의 깊이와 굽힘은 추정값입니다.

같은 원본 관측 94,882점과 모형의 화면상 거리 중앙값은 이전 자동 보정본의 36.3화소에서 이 판본의 21.8화소로 줄었습니다. 이 점들을 복원 입력에도 사용했습니다. 반면 별도 자동 검출기와의 거리 중앙값은 17.4화소에서 36.1화소로 늘었고, 촬영 전환을 제외한 한 프레임 골반 최대 이동도 12.3센티미터에서 18.9센티미터로 커졌습니다.

### 결과 검증

블렌더 파일에는 두 사람의 관절·방향점이 각각 42개 있습니다. 파일을 다시 열고 2,875장 모두에서 내보내기 전 좌표와 비교한 결과, 좌표 차이의 중앙값은 0.978밀리미터였습니다. 원본 무용수의 깊이는 한 카메라에서 추정하며 삼차원 실측 오차는 측정하지 못했습니다.

[이전 자동 추정 보정본](https://github.com/replex-me/frame-to-blender/releases/tag/second-couple-example)
