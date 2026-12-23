# 캠퍼스 순찰 로봇 · campus_patrol

한양대 ERICA [AvSim v2.3](https://github.com/ingyu0808/avsim-assignment)용 ROS 2 주행 패키지입니다. 출발 지점을 원점으로 만든 지도에 현재 카메라 영상을 맞추고, 편집한 순찰 경로를 따라 정문으로 돌아옵니다. 시뮬레이터와 브리지는 공식 저장소에서 실행합니다.

**시연**은 `ros2 launch campus_patrol drive.launch.py gui:=true`, **채점**은 `ros2 launch campus_patrol drive.launch.py gui:=false`입니다. 시드와 평가 결과 파일은 AvSim에서 관리합니다.

## 1. 처음 설치하기

[공식 학생 안내서](https://github.com/ingyu0808/avsim-assignment/blob/7f9fb694b61aa16b98092fcaf2e29477ca08ace6/docs/assignment/student-guide.md)에 맞춰 Ubuntu 22.04 x86-64, ROS 2 Humble, 시스템 Python 3.10 및 NVIDIA GPU와 드라이버가 설치된 PC를 사용합니다. 데스크톱 시연에는 웹 브라우저가 필요합니다. 이미 AvSim v2.3을 설치했다면 패키지 설치 단계부터 시작하세요.

```bash
cd ~ &&
git clone https://github.com/ingyu0808/avsim-assignment.git &&
cd avsim-assignment &&
git checkout --detach 7f9fb694b61aa16b98092fcaf2e29477ca08ace6 &&
./scripts/get-sim.sh &&
./ros2_ws/setup_deps.sh
```

처음 설치할 때는 AvSim 폴더에서 이 저장소를 복제합니다.

```bash
cd ~/avsim-assignment &&
git clone https://github.com/gamsaon/campus_patrol.git ros2_ws/src/campus_patrol
```

ZIP을 받은 경우에는 압축을 풀고 `package.xml`이 있는 폴더를 `~/avsim-assignment/ros2_ws/src/campus_patrol`에 놓으세요. 이미 Git으로 설치했다면 로컬 작업을 먼저 보관하고 해당 패키지 폴더에서 `git pull --ff-only`로 업데이트할 수 있습니다. 아래 명령은 최초 설치와 업데이트 후 빌드에 모두 사용합니다.

```bash
cd ~/avsim-assignment &&
bash ros2_ws/src/campus_patrol/install.sh &&
source /opt/ros/humble/setup.bash &&
cd ros2_ws &&
colcon build --symlink-install &&
source install/setup.bash &&
/usr/bin/python3 -B "$(ros2 pkg prefix --share campus_patrol)/scripts/self_check.py"
```

설치기는 apt 패키지 설치에만 sudo를 사용합니다. ROS와 제어기는 시스템 Python으로 실행하고 YOLO 추론은 사용자 전용 가상환경에 설치합니다. 설치 도중 GPU용 PyTorch 다운로드가 수 GB까지 진행될 수 있습니다. 실행할 때 가상환경을 직접 활성화할 필요가 없습니다. 지도 조각 4개는 빌드 중에만 한 파일로 복원하고 해시를 대조합니다. Git LFS나 별도의 모델 다운로드가 필요 없습니다.

- `install.sh`는 GPU 0번을 확인하고 설치할 PyTorch 배포판을 선택합니다. 적합한 배포판을 결정하지 못하면 설치를 중단합니다. 설치 마지막에 GPU 연산과 모델 4개를 실제로 검사합니다.
- 명시적으로 고르려면 `bash ros2_ws/src/campus_patrol/install.sh cu130` 또는 `cu126`을 사용합니다. [PyTorch 배포판](https://pytorch.org/get-started/previous-versions/)과 [드라이버 호환표](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)를 확인하세요.
- CPU 추론 시험에는 `install.sh cpu`와 실행 옵션 `device:=cpu`를 함께 씁니다. 이 경우에도 Unity 렌더링에는 NVIDIA GPU가 필요합니다. 저속 환경에서는 인식 정보가 오래돼 정차할 수 있습니다.

## 2. 시연하기

**시뮬레이터와 브리지가 이미 실행 중이면 터미널 3의 순찰 명령만 실행하세요.**

- **공식 기본 실행**은 터미널 2와 3을 사용합니다. AvSim이 시뮬레이터를 열면서 브리지를 자동으로 시작합니다.
- **브리지를 따로 실행할 때**는 터미널 1, 2, 3 순으로 실행합니다. 시뮬레이터가 기존 브리지를 재사용합니다.

각 명령은 같은 PC의 새 터미널에서 실행하세요. 설치 위치가 다르면 `~/avsim-assignment`를 바꾸고, `ROS_DOMAIN_ID`를 지정했다면 모든 터미널에 같은 값을 사용하세요.

### 터미널 1 · AvSim 공식 브리지 직접 실행 시

```bash
cd ~/avsim-assignment
./scripts/ros-bridge.sh
```

`Starting server on 127.0.0.1:10000`이 보이면 이 터미널을 열어 둡니다. 이 스크립트가 내부에서 `ros2 launch av_sim_bringup sim.launch.py`를 실행하므로 같은 명령을 따로 입력할 필요가 없습니다.

### 터미널 2 · AvSim 시뮬레이터

```bash
cd ~/avsim-assignment
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
result="/tmp/campus-972944105-$(date +%s).json"
./scripts/run-sim.sh --seed 972944105 --result "$result"
```

터미널 1에서 브리지를 켰다면 `ROS endpoint ready (existing node).`가 표시됩니다. Unity에 캠퍼스가 보이고 차량이 출발점에 정지해 있으면 다음 단계로 넘어갑니다.

### 터미널 3 · 캠퍼스 순찰 프로그램

```bash
cd ~/avsim-assignment
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 launch campus_patrol drive.launch.py gui:=true
```

센서 입력과 모델이 준비되면 차량이 자동으로 출발합니다. 주행 명령은 이 프로그램만 보내도록 다른 주행 노드를 함께 실행하지 마세요.

- [실시간 주행](http://127.0.0.1:8770/live)에서 카메라, 인식 결과, 지도와 속도를 봅니다. 기본 브라우저가 자동으로 열리지 않으면 주소를 직접 여세요.
- [캠퍼스 순찰 관제](http://127.0.0.1:8770/)는 새 탭에서 엽니다. 회차별 사건 위치와 사진을 확인할 수 있습니다. 포트가 바뀌면 터미널 3의 `Live dashboard` 주소를 사용하고, 이력은 그 주소에서 `/live`를 뺀 뒤 엽니다.

### 보행자 경고와 사진 저장

**관제에서 확인하는 방법**
실시간 화면에 빨간 경고가 떴다면 하단 **이력 보기**를 누르세요. [무단횡단 의심 이력](http://127.0.0.1:8770/#possible_jaywalk)에서는 **순찰 회차**를 선택한 뒤 **사건 확인**을 눌러 최근 접수 건의 지도 위치와 사진을 볼 수 있습니다. 다른 건은 목록에서 선택하세요. **사건 확인**은 상세 화면만 엽니다. 검토를 마치면 **처리 상태**를 고르고 **상태 저장**을 누르세요.

**판정 기준**
[patrol_alert.py](scripts/patrol_alert.py)는 YOLO가 찾은 사람과 깊이 영상에서 추적한 물체의 위치를 맞춰 차량 경로로 진입하는지 살핍니다. 횡단 지점의 실시간 노면과 지도 제작 때 같은 장소에서 촬영한 참조 영상을 대조합니다. 사건 분류는 웹 경고와 기록에 사용하며 조향이나 제동 명령을 보내지 않습니다.

| 관제 분류 | 판단 근거 |
|---|---|
| 무단횡단 의심 | 차량 경로로 진입하는 움직임을 확인하고 서로 다른 촬영 시각에 보행자를 2회 이상 검출했습니다. 횡단 지점이 일반 노면으로 3회 연속 판정되고 횡단보도나 그 인접 구간이라는 근거가 없을 때 접수합니다. |
| 횡단보도 위험 | 보행자 위험이 발생한 지점에 횡단보도 무늬가 확인됩니다. 같은 사건을 추적하는 중 무늬가 뒤늦게 확인되면 기존 사건 번호를 유지하고 분류를 정정합니다. |
| 횡단 위치 미확인 | 위험은 감지됐지만 가림이나 위치 오차 등으로 노면을 구분하기 어렵습니다. 횡단보도 무늬가 보이지 않는다는 이유만으로 무단횡단을 의심하지 않습니다. |

**저장되는 자료**
회차별 폴더의 `alerts.jsonl`에 보행자 경고가 기록됩니다. [patrol_history.py](scripts/patrol_history.py)는 같은 사건 번호의 반복 경고를 한 건으로 묶습니다. 사진 저장은 기본으로 켜져 있습니다. [patrol_photo.py](scripts/patrol_photo.py)는 해당 시각과 위치에 맞는 사람이 한 명으로 좁혀질 때만 상반신을 가리고 주변을 모자이크 처리해 사건당 최대 한 장을 저장합니다. 예를 들어 P002의 사진은 `incident_photos/P002.jpg`입니다. 검출 영상이 늦거나 대상이 모호하면 사건만 남을 수 있습니다. 실행 명령 끝에 `photos:=false`를 붙이면 사진 저장을 끕니다.

### 종료와 결과 확인

1. 터미널 3에서 `Ctrl+C`로 순찰 프로그램을 종료합니다. 브라우저를 닫아도 주행은 계속됩니다.
2. Unity 창을 닫습니다. 위 명령으로 실행해 결과가 저장되면 **터미널 2**에서 `/usr/bin/python3 scripts/scenario_average.py "$result"`로 공식 결과를 확인합니다.
3. 브리지를 직접 켰다면 터미널 1에서 `Ctrl+C`로 종료합니다. 공식 스크립트가 자동으로 시작한 브리지는 다음 실행에서 재사용됩니다.

주행 기록은 기본적으로 `~/campus_patrol_runs/`에 회차별로 남습니다. 다시 주행할 때는 차량을 출발점에서 시작하고 순찰 프로그램도 새로 실행하세요.

## 3. 공식 채점 스크립트로 점검하기

수동 시연을 끝낸 뒤 사용합니다. [grade.sh](https://github.com/ingyu0808/avsim-assignment/blob/7f9fb694b61aa16b98092fcaf2e29477ca08ace6/scripts/grade.sh)는 판마다 플레이어와 학생 명령을 실행합니다. 주행 패키지 설치와 빌드를 먼저 완료해야 합니다. 공식 시간 제한 1,500초에는 모델 시작 시간도 포함됩니다.

```bash
cd ~/avsim-assignment
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
./scripts/grade.sh --launch "ros2 launch campus_patrol drive.launch.py gui:=false" 104
```

여러 판은 마지막에 시드를 공백으로 구분해 추가합니다. 창을 끄면 화면 인코딩과 경고음도 꺼집니다. 주행과 사건 기록은 유지됩니다. 원래의 Unity 점수는 공식 채점 출력에서 확인하세요. 주행기 내부의 종점 도달 기록과 공식 완주 판정은 다를 수 있습니다.

### 설치 문제 빠르게 확인하기

| 증상 | 확인 방법 |
|---|---|
| `Package 'campus_patrol' not found` | 공식 저장소의 `ros2_ws`에서 `colcon list`로 위치를 확인하고 빌드한 뒤 같은 터미널에서 `source install/setup.bash`를 실행합니다. |
| CUDA 오류 또는 모델 시작 실패 | `nvidia-smi`로 드라이버를 확인합니다. 가상환경 설치 때와 같은 사용자로 `~/.local/share/campus_patrol/vision/bin/python ros2_ws/src/campus_patrol/scripts/check_vision.py 0`을 실행합니다. |
| `no_sensor_start` | 노드를 종료하고 Unity에서 플레이가 시작됐는지 확인한 뒤 `ros2 topic hz /camera/image_raw`와 `ros2 topic info /cmd_ackermann`을 확인합니다. 브리지가 기존 도메인에서 동작 중이면 공식 안내서의 브리지 절차를 따릅니다. |
| 경로 자료 검증 실패 | 모델 4개와 참조 조각 4개가 같은 커밋에서 왔는지 확인합니다. 압축 파일을 다시 받거나 Git에서 누락된 자료를 복원한 뒤 재빌드합니다. |

## 4. 파일 구조와 제어 흐름

```text
campus_patrol/
├── package.xml, CMakeLists.txt     ROS 2 패키지 및 빌드 설정
├── install.sh, packages.txt        설치와 apt 의존성
├── requirements.txt                추론용 Python 의존성
├── launch/drive.launch.py          시연·채점의 공통 실행 진입점
├── src/voxel_map.cpp               Nav2 VoxelLayer 장애물 격자
├── scripts/
│   ├── run.py, paths.py            프로세스·실행 경로·종료 관리
│   ├── course_driver.py            위치 보정, 경로 추종, 최종 명령
│   ├── road_localizer.py           카메라와 참조 영상 정합
│   ├── patrol_depth.py, vision_lab/ 영상 동기화·OpenCV 처리
│   ├── signal_watch.py, person_watch.py, cone_watch.py
│   ├── obstacle_map.py, obstacle_stop.py, pedestrian_yield.py
│   ├── patrol_limits.py            속도·정지 거리·위험 기준
│   ├── patrol_alert.py             보행자 진입과 횡단 지점 판정
│   ├── patrol_history.py, patrol_photo.py  사건 이력과 가림 처리 사진
│   ├── live_camera.py, patrol_live.html, patrol_console.py, patrol_console.html
│   └── assets.py, self_check.py, check_vision.py
├── assets/
│   ├── map/                        점유 지도, 편집 경로, 차로 경계 및 경유지
│   ├── reference/                  영상 정합 데이터의 무손실 분할본
│   └── models/                     신호등·보행자·공사 물체·측면 검출용 모델
└── Dockerfile                      선택 사항인 Humble 검증용 기본 환경
```

1. 전방·좌·우 카메라의 색상, 깊이, 보정값과 `/odom`, `/imu/data`를 받습니다. 카메라 토픽은 [공식 권장값](https://github.com/ingyu0808/avsim-assignment/blob/7f9fb694b61aa16b98092fcaf2e29477ca08ace6/docs/assignment/student-guide.md#L119-L130)에 따라 RELIABLE과 큐 깊이 1로 구독합니다. 각 방향의 색상·깊이·보정값은 촬영 시각이 같은 자료만 짝지어 씁니다. 뒤 카메라, 정답 위치, 시드, 미션 배치표, 공식 채점 파일은 주행 입력으로 읽지 않습니다.
2. 휠 이동량과 IMU 자세로 위치를 예측하고 전방 영상을 이전에 수집한 참조 영상과 비교해 보정합니다. 경로는 사전에 편집했으며 신호 접근 위치와 정지선 기준도 사전 관측에서 만들었습니다. 실제 신호색은 주행 중 카메라에서 읽습니다.
3. Pure Pursuit로 목표점을 추종합니다. Nav2의 VoxelLayer는 깊이 점군으로 장애물 격자를 만드는 데 사용합니다. 경로 전체를 Nav2가 매 순간 재계획하는 구조는 아닙니다.
4. 신호, 보행자, 보호구역 및 경로상 장애물 판단으로 속도를 제한합니다. 순찰 속도 명령 상한은 40 km/h, 보호구역은 9 km/h입니다. 일반 장애물 3 m, 보행자 양보 7 m는 목표 간격입니다. `course_driver.py` 하나만 `/cmd_ackermann`에 발행합니다.

## 5. 의존성과 출력

| 구분 | 구성 |
|---|---|
| 빌드 | C++17, CMake, ament_cmake, colcon |
| ROS 2 | Humble, rclpy, rclcpp, nav2_costmap_2d, nav2_util, tf2_ros, Ackermann·표준 센서·지도·시각화 메시지 |
| 제어와 관제 | 시스템 Python 3.10, Ubuntu 제공 OpenCV, NumPy, SciPy |
| YOLO 추론 | Python 3.10 venv, Torch 2.14.1, TorchVision 0.29.1, Ultralytics 8.4.222, OpenCV headless 4.11, NumPy 1.26.4, SciPy 1.15.3 |
| 선택 기능 | xdg-open으로 브라우저 실행, aplay로 경고음 출력 |

- 실행마다 `~/campus_patrol_runs/signal_stop_날짜_시각/`에 주행, 센서 판정, 사진과 접수 처리 내역을 저장합니다. `PATROL_RESULTS`로 경로를 바꿀 수 있습니다. 관제는 이 폴더를 다시 읽어 누적하므로 지우면 해당 이력도 사라집니다.
- `gui:=true browser:=false`는 브라우저 자동 실행만 끕니다. `port:=8771`로 포트를 지정할 수 있습니다. `siren:=false`는 경고음만, `photos:=false`는 [사건 사진 저장](#보행자-경고와-사진-저장)만 끕니다.
- 주행을 종료한 뒤 이력만 보려면 ROS 환경을 불러온 터미널에서 `/usr/bin/python3 "$(ros2 pkg prefix --share campus_patrol)/scripts/patrol_console.py" --port 8770`을 실행합니다.
- 가상환경 기본 위치는 `~/.local/share/campus_patrol/vision`입니다. 변경할 경우 설치와 실행에 같은 `PATROL_VENV`를 적용하세요.
- 시드별로 조명, 시간과 관측이 달라집니다. 늦게 진입한 보행자를 놓치거나 신호 전환 시점에 위반할 수 있습니다. 앞차가 떠나도 노면을 확인하지 못하거나 영상 위치 보정이 끊기면 중단할 수 있습니다. 이 경우 실행 폴더의 `result.json`, `console.txt`, `obstacles.csv`를 먼저 확인하세요. 원인이 해결되지 않으면 시뮬레이터와 순찰 프로그램을 종료한 뒤 다른 시드로 다시 실행하세요. 모든 시드의 완주를 보장하지 않습니다.

[외부 자료와 라이선스](THIRD_PARTY.md) · [AvSim 과제 안내](https://github.com/ingyu0808/avsim-assignment)
