# DOFBOT 분리수거 로봇

Yahboom **DOFBOT (Raspberry Pi 5)** 로봇팔이 판 위의 재활용 물체를 카메라 한 장으로 인식합니다. 그다음 물체마다 정해진 방법으로 집어서 맞는 색종이 위에 내려놓습니다.
웹 페이지의 **버튼 하나(▶ 분리수거 시작)** 로 한 판 전체가 자동으로 돌아갑니다.

![인식 결과](docs/images/latest_scene_yolo.jpg)

- **Task 1**: 우리 물체 6종(피크닉, 초코파이, 묶은 비닐, 요플레, 야쿠르트, 종이공)을 분리합니다. 규격을 아는 물체는 규격을 씁니다.
- **Task 2 (일반화)**: 처음 보는 같은 종류의 물체도 분리합니다. 클래스는 상품 이름이 아니라 **종류 + 자세**이고, 크기는 사진에서 직접 잽니다.
- 물체 분할 데이터셋과 학습 코드는 따로 있습니다: [kang-jun-mo12/dofbot-recycle-seg](https://github.com/kang-jun-mo12/dofbot-recycle-seg)

---

## 1. 전체 구성

```
 ┌──────────── Raspberry Pi 5 (DOFBOT) ────────────┐        ┌──────────────── 노트북 (Windows, CPU) ─────────────────┐
 │ dual_cam_view.py  :8090  외부 카메라 2592x1944    │◀──────▶│ collect_server.py :8095  웹 페이지 + 자동 분리수거       │
 │ teleop_server.py  :8091  서보 읽기/쓰기, /grip    │        │   ├ scene_yolo.py   판 인식 (YOLO + CLIP + 가장자리 SAM) │
 │   (Arm_Lib 가 있는 Docker 컨테이너 안에서 실행)    │        │   ├ box_measure.py  종이팩 크기 재기 / 규격 맞춤        │
 └──────────────────────────────────────────────────┘        │   └ 물체별 집기 스크립트 실행                           │
                                                              │       pick_place_calib.py  (세운 물체, 종이공)          │
                                                              │       bag_pick.py          (봉지, 비닐, 누운 물체)      │
                                                              │ yolo_server.py    :8099  YOLO26m-seg + FastSAM + CLIP   │
                                                              │                          + SAM2.1 (/sam_box)            │
                                                              └─────────────────────────────────────────────────────────┘
```

- **카메라**: 판 위쪽에 고정한 외부 카메라(OV5647) 1대만 씁니다. 손목 카메라는 쓰지 않습니다.
- **카메라 ↔ 로봇 좌표**: 판 네 모서리의 ArUco 마커(12, 13, 19, 21번)로 집을 때마다 다시 보정합니다(약 0.8초). 마커가 1~2개만 보이면, 그 마커들이 6 px 이내로 맞을 때 마지막으로 성공한 자세를 다시 씁니다.
- **판 높이 지도**: `plate_map.json`은 손가락 끝으로 판 곳곳을 눌러서 잰 실제 판 높이입니다. 판이 기울어 있어서 필요합니다.
- **작업 영역**: 로봇 받침대 앞변 가운데를 중심으로 한 반지름 23 cm 반원입니다. 색종이 위치는 `paper_places.json`에 있습니다(파랑, 초록, 빨강).

## 2. 분류 규칙 (어떤 물체를 어느 색종이로)

| 종류 | 자세 | 색종이 | 집기 명령 |
|---|---|---|---|
| 종이공 | - | 파랑 | `pick_place_calib.py --object paper` |
| 종이팩 | 세움 | 파랑 | `pick_place_calib.py --object picnic` (크기는 사진으로 잼, 규격이 맞으면 규격 사용) |
| 종이팩 | 누움 | 파랑 | `bag_pick.py --picnic` |
| 과자봉지 | 앞면/뒷면 | 초록 | `bag_pick.py` / `bag_pick.py --back` |
| 묶은 비닐 | - | 초록 | `bag_pick.py --white` |
| 플라스틱병 | 세움 | 빨강 | `pick_place_calib.py --object yakult` |
| 플라스틱병 | 누움 | 빨강 | `bag_pick.py --bottle-lying` |
| 플라스틱컵 | 세움 | 빨강 | `pick_place_calib.py --object yoplait` |
| 플라스틱컵 | 누움 | 빨강 | `bag_pick.py --cup-lying` |
| 플라스틱컵 | 뒤집힘 | 빨강 | `pick_place_calib.py --object yoplait_upside` |

물체별로 어디를 어떻게 잡는지는 [docs/GRASP_RULES.md](docs/GRASP_RULES.md)에 정리했습니다. 모두 손으로 직접 가르치거나 실제로 돌려 보며 고친 규칙입니다.

## 3. 한 판이 도는 순서 (`collect_server.py`)

1. **판 사진 1장**: Pi `:8090/external_full.jpg`
2. **물체 찾기** (`scene_yolo.py`):
   - YOLO26m-seg(1536 px로 학습)가 윤곽과 종류를 찾습니다.
   - CLIP ViT-B/16이 종류를 다시 확인하고, 우리 물체가 아닌 것은 버립니다.
   - 반원 밖에 있거나 이미 색종이 위에 있는 물체는 뺍니다.
3. **가장자리 다시 찾기** (`_edge_sweep`): 판 가장자리에서 YOLO가 놓친 종이팩을 FastSAM 후보와 SAM2.1 박스로 다시 찾습니다.
4. **옆쪽 종이팩도 같은 방식** (`SIDE_SAM_DEG` 45°): 로봇 정면에서 45° 이상 옆에 있는 종이팩은 YOLO가 찾았더라도 SAM2.1 윤곽 → CLIP 확인(물체가 아니면 제외) → 잘라 맞춘 상자 재기(`fit_box_trim`)로 잽니다. 옆쪽 피크닉에서 오류가 가장 많아서 2026-12-12에 바꿨습니다.
5. **종이팩 크기 재기** (`box_measure.py`):
   - 윤곽에 3D 상자를 맞춰 가로, 세로, 높이와 세움/누움을 정합니다.
   - 잰 크기가 아는 규격(`KNOWN_BOXES`, 예: 피크닉 3.8×4.8×11.9)과 비슷하면, 크기는 규격으로 고정하고 위치와 방향만 다시 맞춥니다.
6. **가까운 물체부터 집기**: 물체마다 위 표의 스크립트를 실행합니다(`DOFBOT_BOX`로 잰 상자를 넘김). 한 자리에서 최대 3번까지 시도합니다.
6. 판이 빌 때까지 2~5를 반복합니다. 웹 페이지에 진행 시간, 현재 단계, 결과가 표시됩니다.

## 4. 공통 동작 규칙

- 시작과 끝은 **접힌 자세 + 받침대를 왼쪽으로 175° 돌린 상태**입니다. **절대 똑바로 세우지 않습니다**(카메라와 부딪힘).
- 빠르고 부드럽게 움직입니다. 던지지 않고, 내려놓은 뒤 놓습니다.
- 집게는 **활짝 벌리고(6) 다가가고**, 닿으면 멈춘 뒤 10° 더 조여 자리 잡게 하고, **실제 손가락 위치 + 5°로 한 번 맞춰 그대로 유지**합니다(계속 조이면 모터가 갈려서).
- 받침대 각도 보정: `BASE_OFFSET_DEG = -3.3`(기계적 영점), 위치에 따른 `base_extra`(최대 3°).
- 로봇 받침대 검은 판 근처(반지름 9 cm 안쪽)에서는 손가락이 판에 걸리지 않도록 잡는 점을 바깥으로 옮깁니다(`BASE_CLEAR`).

## 5. 실행 방법

### Pi (DOFBOT)
```bash
ssh pi@<pi 주소>
# 카메라 서버 (호스트)
python3 ~/dofbot_tools/dual_cam_view.py            # :8090
# 서보 서버 (Arm_Lib 가 있는 Docker 컨테이너 안)
docker exec -it <컨테이너> python3 /path/teleop_server.py   # :8091
```
Pi 주소는 `pi_host.txt`에 적습니다. 휴대폰 핫스팟이 바뀌면 주소도 바뀝니다.

### 노트북
두 개의 Python 환경을 씁니다.

| 환경 | 용도 | 패키지 |
|---|---|---|
| 일반 Python 3.10 | `collect_server.py`, 집기 스크립트 | `requirements.txt` |
| ML 가상환경 (`dofbot_ml`) | `yolo_server.py`, `sam_server.py` | `requirements-ml.txt` |

```bash
# 1) 인식 서버 (ML 환경)
dofbot_ml/Scripts/python -u yolo_server.py --port 8099 --model <best.pt 경로>
# 2) 분리수거 서버 + 웹 페이지
python -u collect_server.py --port 8095
# 브라우저: http://localhost:8095  →  ▶ 분리수거 시작
```

- 모델 가중치(`best.pt`, FastSAM-s, SAM2.1-s, CLIP)는 용량 때문에 저장소에 넣지 않았습니다. 모델은 [dofbot-recycle-seg](https://github.com/kang-jun-mo12/dofbot-recycle-seg)에서 학습합니다.
- `yolo_server.py`는 판 영역 계산을 위해 `dofbot-recycle-seg`의 `dofbot_seg` 패키지를 씁니다(`--repo` 옵션).
- 일부 스크립트에는 작성자 PC의 경로(`C:/Users/...`)가 기본값으로 들어 있습니다. 다른 PC에서는 옵션으로 바꿔 주세요.

### 팔 없이 시험하기
```bash
python teleop_server.py --dry-run --port 8091     # 가짜 서보
python check_rules.py                              # 판 위 물체마다 어느 규칙으로 어디를 잡을지 그림으로 확인
```
`samples/`에 실제 판 사진 2장이 있습니다.

## 6. 파일 안내

**자동 분리수거 (핵심)**
| 파일 | 설명 |
|---|---|
| `collect_server.py`, `collect.html` | 노트북 웹 서버와 버튼 페이지. 판 인식, 가장자리 찾기, 종이팩 측정, 집기 순서. (`RECORD=True`이면 ACT 학습용 에피소드도 저장) |
| `scene_yolo.py` | YOLO-seg와 CLIP으로 판 인식, 반원과 색종이 판정 |
| `scene.py` | 예전 규칙 기반 인식기. 공통 함수(특징, 높이 추정)도 들어 있음 |
| `yolo_server.py`, `clip_cls.py` | 인식 서버(YOLO26m-seg, FastSAM 후보, CLIP 분류, SAM2.1 박스) |
| `box_measure.py` | 종이팩 상자 맞춤(측정 크기 / 아는 규격) |
| `pick_place_calib.py` | 세운 물체와 종이공 집기, 공통 모션(IK, 그리퍼 `gentle_close`, 카메라 보정) |
| `bag_pick.py` | 봉지, 비닐(매듭 찾기), 누운 컵/병/종이팩 집기 |
| `classes.py` | 클래스 이름, 색, 한국어 이름 |
| `armctl.py` | 팔 모델(IK/FK), 관절 한계 |

**Pi 쪽**
| 파일 | 설명 |
|---|---|
| `teleop_server.py`, `dofbot_teleop.html` | 서보 API(`/api/servos`, `/api/grip` 등)와 3D 원격 조종 페이지 |
| `dual_cam_view.py`, `recorder.py` | 카메라 스트림, 시연 녹화 |
| `hand_teach_server.py`, `hand_teach.html` | 손으로 팔을 움직여 자세 가르치기 |

**보정 (카메라와 판)**
`camera_pose_check.py`, `extcam.py`, `aruco_calib.py`, `charuco_touch_calib.py`, `calib_*.py`, `plate_map.py`, `plate_robot_link.py`, `make_*.py`(마커 시트, 체커보드, 반원 표적 출력) 그리고 결과 파일 `camera_default.json`, `camera_current.json`, `extcam_*.json`, `plate_map.json`, `plate_link_corners.json`, `paper_places.json`

**데이터 라벨링 (YOLO-seg 학습용)**
`label_server.py`, `label.html`, `sam_server.py`, `sam_prompts.py`, `label_20261207_*.py`, `paper_bg.py`, `paper_leak_test.py`, `migrate_classes.py`

**점검과 실험 도구**
`check_rules.py`, `hover_check.py`, `point_check.py`, `hole_air.py`, `limit_test.py`, `record_*.py`, `snap.py`, `camsnap.py`, `measure.py`, `soft_pick.py`, `auto_touch.py`, `sam_bench.py`, `world_test.py`

**실행 중 생기는 폴더**
`cam_ref/`: 집을 때마다 찍는 사진, 그리퍼 기록(`grip_log.jsonl`), 디버그 그림

## 7. 개발 기록 요약

- 11월 중순: 외부 카메라를 붙이고 ArUco/ChArUco로 카메라와 로봇 좌표를 보정했습니다.
- 11월 말: 물체별 집기 규칙을 손으로 가르쳤습니다(피크닉, 요플레, 야쿠르트, 초코파이, 비닐). 클래스를 **종류 + 자세**로 바꿨습니다.
- 12월 초:
  - SAM 자동 라벨과 검수로 YOLO-seg를 학습했습니다(YOLO26m, 1536 px).
  - CLIP으로 처음 보는 물체도 분류합니다.
  - 판 높이 지도를 만들었습니다.
- 12월 10일:
  - 웹 페이지를 버튼 하나로 줄이고 속도를 개선했습니다(판 인식 약 5.5초, 종이팩 측정 5배 빠름).
  - 종이팩 크기를 사진으로 재고, 아는 규격은 규격으로 맞춥니다.
  - 받침대 판 근처에서 손가락이 걸리지 않게 했습니다.
  - 비닐은 방향과 상관없이 집게 가운데가 매듭에 오도록 고쳤습니다.

![비닐 매듭 찾기 (빨간 원)](docs/images/vinyl_knots.jpg)
