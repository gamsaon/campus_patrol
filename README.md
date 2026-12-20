# 캠퍼스 순찰 로봇 · campus_patrol

한양대 ERICA [AvSim v2.3](https://github.com/ingyu0808/avsim-assignment)용 ROS 2 주행 패키지입니다. 출발 지점을 원점으로 만든 지도에 현재 카메라 영상을 맞추고, 편집한 순찰 경로를 따라 정문으로 돌아옵니다. 시뮬레이터와 브리지는 공식 저장소에서 실행합니다.

**시연**은 `ros2 launch campus_patrol drive.launch.py gui:=true`, **채점**은 `ros2 launch campus_patrol drive.launch.py gui:=false`입니다. 시드와 평가 결과 파일은 AvSim에서 관리합니다.

## 1. 처음 설치하기

[공식 학생 안내서](https://github.com/ingyu0808/avsim-assignment/blob/main/docs/assignment/student-guide.md)에 맞춰 Ubuntu 22.04 x86-64, ROS 2 Humble, 시스템 Python 3.10 및 NVIDIA GPU와 드라이버가 설치된 PC를 사용합니다. 데스크톱 시연에는 웹 브라우저가 필요합니다. 아래는 새 작업공간 예시입니다. 공식 저장소가 이미 있으면 그 폴더에서 두 번째 명령 묶음부터 진행하세요.

```bash
cd ~
git clone https://github.com/ingyu0808/avsim-assignment.git
cd avsim-assignment
./scripts/get-sim.sh
./ros2_ws/setup_deps.sh
```

```bash
git clone https://github.com/gamsaon/campus_patrol.git ros2_ws/src/campus_patrol
bash ros2_ws/src/campus_patrol/install.sh
source /opt/ros/humble/setup.bash
cd ros2_ws
colcon build --symlink-install
source install/setup.bash
/usr/bin/python3 -B "$(ros2 pkg prefix --share campus_patrol)/scripts/self_check.py"
cd ..
```

ZIP으로 받았다면 압축을 풀고 package.xml이 있는 폴더를 `ros2_ws/src/campus_patrol`로 옮겨 위 git clone 단계만 생략하세요.

설치기는 apt 패키지 설치에만 sudo를 사용합니다. ROS와 제어기는 시스템 Python으로 실행하고 YOLO 추론은 사용자 전용 가상환경에 설치합니다. 설치 도중 GPU용 PyTorch 다운로드가 수 GB까지 진행될 수 있습니다. 실행할 때 가상환경을 직접 활성화할 필요가 없습니다. 지도 조각 4개는 빌드 중에만 한 파일로 복원하고 해시를 대조합니다. Git LFS나 별도의 모델 다운로드가 필요 없습니다.

- `install.sh`는 GPU 0번을 확인하고 설치할 PyTorch 배포판을 선택합니다. 적합한 배포판을 결정하지 못하면 설치를 중단합니다. 설치 마지막에 GPU 연산과 모델 4개를 실제로 검사합니다.
- 명시적으로 고르려면 `bash ros2_ws/src/campus_patrol/install.sh cu130` 또는 `cu126`을 사용합니다. [PyTorch 배포판](https://pytorch.org/get-started/previous-versions/)과 [드라이버 호환표](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)를 확인하세요.
- CPU 추론 시험에는 `install.sh cpu`와 실행 옵션 `device:=cpu`를 함께 씁니다. 이 경우에도 Unity 렌더링에는 NVIDIA GPU가 필요합니다. 저속 환경에서는 인식 정보가 오래돼 정차할 수 있습니다.

## 2. 시연하기

새 터미널 두 개에서 각각 다음을 실행합니다. 설치 위치가 다르면 아래 경로를 실제 공식 저장소 위치로 바꾸세요. 두 터미널의 ROS_DOMAIN_ID는 같아야 합니다. 기존 주행 노드는 먼저 종료하세요.

**터미널 1에서 Unity와 공식 브리지를 엽니다.**

```bash
cd ~/avsim-assignment
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
./scripts/run-sim.sh --seed 104 --result /tmp/campus-104.json
```

**터미널 2에서 출발 지점에 차가 정차해 있을 때 시작합니다.**

```bash
cd ~/avsim-assignment
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 launch campus_patrol drive.launch.py gui:=true
```

Unity와 [실시간 관제](http://127.0.0.1:8770/live)를 나란히 보세요. 전방·좌·우 영상, 경계 후보와 깊이 확인 결과, 검출 상자, 휠 오도메트리와 보정 위치, 주행 제어 상태를 표시합니다. [접수 이력](http://127.0.0.1:8770/)에서 라바콘, 보행자 위험, 앞차 급정거 의심을 확인하고 처리 상태를 바꿀 수 있습니다. 브라우저가 열리지 않거나 기본 포트가 사용 중이면 터미널의 Live dashboard 주소를 확인하세요.

종료할 때 터미널 2에서 Ctrl+C를 누르고 Unity를 종료하세요. 주행 중 리셋하면 위치 추정이 끊깁니다. 새 판마다 주행 노드를 다시 시작하세요. 수동 시연 결과는 Unity 종료 후 공식 폴더에서 `/usr/bin/python3 scripts/scenario_average.py /tmp/campus-104.json`으로 확인합니다.

## 3. 공식 채점 스크립트로 점검하기

수동 시연을 끝낸 뒤 사용합니다. [grade.sh](https://github.com/ingyu0808/avsim-assignment/blob/main/scripts/grade.sh)는 판마다 플레이어와 학생 명령을 실행합니다. 주행 패키지 설치와 빌드를 먼저 완료해야 합니다. 공식 시간 제한 1,500초에는 모델 시작 시간도 포함됩니다.

```bash
cd ~/avsim-assignment
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
./scripts/grade.sh --launch "ros2 launch campus_patrol drive.launch.py gui:=false" 104
```

여러 판은 마지막에 시드를 공백으로 구분해 추가합니다. 창을 끄면 화면 인코딩과 경고음도 꺼집니다. 주행과 사건 기록은 유지됩니다. 원래의 Unity 점수는 공식 채점 출력에서 확인하세요. 주행기 내부의 종점 도달 기록과 공식 완주 판정은 다를 수 있습니다.

### 공개본의 실행 확인 결과

GitHub에서 패키지를 다시 받아 Ubuntu 22.04·ROS 2 Humble 컨테이너에서 AvSim v2.3 공식 채점기로 시험했습니다. 주행에 사용한 소스와 모델은 [f97f616](https://github.com/gamsaon/campus_patrol/tree/f97f6168438b972bed4cfa89355aaaa7554d4aa8)과 같습니다. 설치 후 먼저 실행할 예시는 104입니다. 아래는 해당 PC에서의 관측 결과이며 동일한 시드에서도 실행 시점과 센서 처리에 따라 결과가 달라질 수 있습니다.

| 시드 | 시험 횟수 | 공식 판정과 관측 |
|---|---:|---|
| 104 | 1 | 완주 60점, 732.69초. 신호 위반 1회, 불필요 정차 4회 |
| 103 | 2 | 두 번 모두 미완주 0점. 내부 경로 2,642.4 m와 2,125.5 m에서 영상 위치 보정이 끊겨 주행기 정지 후 시험자가 Unity 종료 |

위치 보정 없이 휠 이동이 14 m를 넘으면 제어기가 정차하고 `lost_visual_match`를 기록합니다. 순찰 경로 끝까지 도착했는지는 공식 결과의 `completed`로 확인하세요.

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
│   ├── live_camera.py, patrol_live.html, patrol_console.py, patrol_console.html
│   └── assets.py, self_check.py, check_vision.py
├── assets/
│   ├── map/                        점유 지도, 편집 경로, 차로 경계 및 경유지
│   ├── reference/                  영상 정합 데이터의 무손실 분할본
│   └── models/                     신호등·보행자·공사 물체·측면 검출용 모델
└── Dockerfile                      선택 사항인 Humble 검증용 기본 환경
```

1. 전방·좌·우 카메라의 색상, 깊이, 보정값과 `/odom`, `/imu/data`를 받습니다. 카메라 토픽은 [공식 권장값](https://github.com/ingyu0808/avsim-assignment/blob/main/docs/assignment/student-guide.md#L119-L130)에 따라 RELIABLE과 큐 깊이 1로 구독합니다. 각 방향의 색상·깊이·보정값은 촬영 시각이 같은 자료만 짝지어 씁니다. 뒤 카메라, 정답 위치, 시드, 미션 배치표, 공식 채점 파일은 주행 입력으로 읽지 않습니다.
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
- `gui:=true browser:=false`는 브라우저 자동 실행만 끕니다. `port:=8771`로 포트를 지정할 수 있습니다. `siren:=false`는 경고음만, `photos:=false`는 사건 사진 저장만 끕니다. 보행자 사진의 상단은 가립니다.
- 주행을 종료한 뒤 이력만 보려면 ROS 환경을 불러온 터미널에서 `/usr/bin/python3 "$(ros2 pkg prefix --share campus_patrol)/scripts/patrol_console.py" --port 8770`을 실행합니다.
- 가상환경 기본 위치는 `~/.local/share/campus_patrol/vision`입니다. 변경할 경우 설치와 실행에 같은 `PATROL_VENV`를 적용하세요.
- 시드별로 조명, 시간과 관측이 달라집니다. 늦게 진입한 보행자를 놓치거나 신호 전환 시점에 위반할 수 있습니다. 앞차가 떠나도 노면을 확인하지 못하거나 영상 위치 보정이 끊기면 중단할 수 있습니다. 이 경우 실행 폴더의 `result.json`, `console.txt`, `obstacles.csv`를 먼저 확인하세요. 모든 시드의 완주를 보장하지 않습니다.

[외부 자료와 라이선스](THIRD_PARTY.md) · [AvSim 과제 안내](https://github.com/ingyu0808/avsim-assignment)
