# 포함된 외부 자료

- 이 패키지의 실행 대상은 [AvSim v2.3](https://github.com/ingyu0808/avsim-assignment)입니다. Unity 실행 파일과 ROS 브리지는 공식 저장소에서 따로 받습니다.
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)과 포함한 가중치의 메타데이터는 AGPL-3.0을 표시합니다. 관련 고지는 [ULTRALYTICS_LICENSE](ULTRALYTICS_LICENSE)에 있습니다. `yolo11n.pt`는 Ultralytics 사전 학습 모델입니다. `traffic_light.pt`, `person.pt`, `mission_objects.pt`는 이 프로젝트에서 시뮬레이션 관측을 바탕으로 추가 학습한 모델입니다. 원본 메타데이터의 학습 경로는 실행에 쓰이지 않습니다.
- [Navigation2](https://github.com/ros-navigation/navigation2)의 costmap 라이브러리는 ROS 2 설치 패키지로 링크합니다.
- 코스 자료는 이전 주행으로 만든 지도, 영상 기반 위치 보정용 참조, 수동으로 편집한 고정 경로와 카메라 관측으로 작성한 신호 접근 기준입니다. 미션별 정답이나 회차별 결과를 포함하지 않습니다.
