"""WS5 순찰 설정. 저장 후 다음 실행부터 적용한다."""

from math import isfinite

SPEED_LIMIT_KMH = 40.0   # 주행 속도 명령의 상한. 회전·정차 제한이 더 낮으면 그 값을 사용한다.
GREEN_CREEP_S = 3.0      # 적색·황색에 정차한 뒤 초록불에서 저속으로 출발하는 시간
GREEN_CREEP_MPS = .30    # 초록불 저속 출발 명령 상한 (1.08 km/h)
SCHOOL_TARGET_KMH = 9.0  # 보호구역의 10 km/h 제한에 1 km/h 여유
SCHOOL_DECEL_MPS2 = 1.6  # 모터 감속만으로 진입하도록 멀리서부터 접근 속도 상한을 낮춘다
SCHOOL_SETTLE_S = 1.2   # 목표 속도에 도달할 여유 거리 계산용 (9 km/h에서 3 m)
SCHOOL_LOSS_S = 5.0      # 양쪽 차선 옆의 빨간 띠가 모두 보이지 않을 때 제한 해제
SHOULDER_KMH = 5.0       # 경로 옆 정차 차량이 가리는 구간의 속도 명령 상한
SHOULDER_LOOKAHEAD_M = 30.0  # 앞범퍼에서 정차 차량을 미리 살피는 경로 거리
SHOULDER_PASS_M = 10.0   # 앞범퍼가 주차 차량의 가까운 면에 도달한 뒤 유지할 거리
WALK_APPROACH_KMH = 20.0  # 바닥 줄무늬가 연속해서 확인된 접근 구간
WALK_CAUTION_KMH = 10.0   # 통행로 가까이 깊이로 확인한 물체가 있을 때
ALERT_HOLD_S = .40       # 양보 제동 중 보행자 진입 위험이 지속돼야 경고
ALERT_COOLDOWN_S = 3.0  # 경고 종료 후 재점등과 사이렌 반복 억제
SUDDEN_TTC_S = 1.5       # 현재 속도로 이 시간 안에 도달하는 급진입 대상은 즉시 양보
SUDDEN_INWARD_MPS = 1.0  # 경로 안쪽으로 접근하는 최소 측면 속도
SUDDEN_HINT_MAX_S = .18  # 즉시 경고에 사용할 사람 검출과 깊이 촬영의 최대 시차
YIELD_GAP_M = 7.0         # 앞범퍼에서 횡단 대상까지 유지할 목표 거리
STOP_GAP_M = 3.0         # 경로에서 차체가 처음 닿는 지점까지 남길 거리
CREEP_MPS = 0.40         # 장애물 가까이 접근하거나 위치 보정을 다시 기다릴 때의 명령 상한
CREEP_TARGET_MPS = 0.30  # 휠 속도를 보고 저속 명령을 보정할 때의 목표
CREEP_APPROACH_M = 2.0   # 3 m 정차 목표까지 남은 거리로 저속 진입 시작
REACQUIRE_M = 1.5        # 통로가 열린 뒤 정상 영상 보정 없이 전진할 수 있는 거리
BRAKE_DECEL_MPS2 = 10.8  # AvSim 정지 명령 후 측정한 감속보다 낮게 계획
REACTION_TIME_S = 0.14   # 제어 주기와 제동 응답 여유. 촬영 후 이동은 별도 보정
CLEAR_FRAMES = 5         # 서로 다른 촬영 시각에 비었던 경로를 연속 확인
RESUME_ACCEL_MPS2 = 1.0  # 재출발 때 속도 명령 상승률
GRID_TIMEOUT_S = 0.40    # 장애물 지도 유효 시간

if not isfinite(SPEED_LIMIT_KMH) or SPEED_LIMIT_KMH <= 0:
    raise ValueError("SPEED_LIMIT_KMH must be positive and finite")
if not isfinite(GREEN_CREEP_S) or GREEN_CREEP_S < 0 or not 0 < GREEN_CREEP_MPS <= .5:
    raise ValueError("Check green creep duration and speed limit")
if (not 0 < SCHOOL_TARGET_KMH <= 10 or not isfinite(SCHOOL_DECEL_MPS2)
        or SCHOOL_DECEL_MPS2 <= 0 or not isfinite(SCHOOL_LOSS_S) or SCHOOL_LOSS_S <= 0
        or not isfinite(SCHOOL_SETTLE_S) or SCHOOL_SETTLE_S < 0):
    raise ValueError("Check school zone speed, deceleration, settling time and timeout")
if not (0 < SHOULDER_KMH <= 10 and 0 < SHOULDER_LOOKAHEAD_M <= 50
        and 0 < SHOULDER_PASS_M <= 30):
    raise ValueError("Check parked vehicle speed and distances")
if not (0 < ALERT_HOLD_S <= 5. and 0 <= ALERT_COOLDOWN_S <= 60.):
    raise ValueError("Check pedestrian warning times")
if not (0 < SUDDEN_TTC_S <= 3. and 0 < SUDDEN_INWARD_MPS < 5. and 0 < SUDDEN_HINT_MAX_S <= .25):
    raise ValueError("Check sudden entry time, lateral speed and observation age")
if not (0 < WALK_CAUTION_KMH <= WALK_APPROACH_KMH <= SPEED_LIMIT_KMH
        and STOP_GAP_M <= YIELD_GAP_M < 15.):
    raise ValueError("Check crosswalk speed and pedestrian gap")
if not isfinite(STOP_GAP_M) or STOP_GAP_M <= 0:
    raise ValueError("STOP_GAP_M must be positive and finite")
if not (0 < CREEP_TARGET_MPS <= CREEP_MPS <= .5 and
        all(isfinite(x) and x > 0 for x in (CREEP_APPROACH_M, REACQUIRE_M))):
    raise ValueError("Check obstacle approach speed and distances")
if (not all(isfinite(x) and x > 0 for x in
            (BRAKE_DECEL_MPS2, REACTION_TIME_S, RESUME_ACCEL_MPS2, GRID_TIMEOUT_S))
        or type(CLEAR_FRAMES) is not int or CLEAR_FRAMES < 1):
    raise ValueError("Check brake, timing and clearance parameters")
