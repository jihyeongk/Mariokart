# RAM 경로 추종 (2026-10-06)

`run_ai.py`의 기본 모드는 이제 `path`입니다. 미국판 Mario Kart 64의 Luigi Raceway 2인 VS에서만 동작합니다. 학습된 신경망이 아니라 위치와 코스 경로를 읽어 조향하는 기준 정책입니다. RAM을 수정하지 않고 2P 컨트롤러 입력만 보냅니다. 1P는 기존 게임패드/키보드로 조작합니다.

1. BizHawk에서 미국판 ROM과 2인 VS Luigi Raceway 레이스를 준비합니다.
2. Lua Console에서 `bizhawk/live.lua` 하나만 실행합니다. 이미 열려 있으면 Refresh로 다시 불러옵니다. 콘솔은 열어 둡니다.
3. PyCharm에서 `run_ai.py`를 실행합니다. 기본 600프레임 후 일시정지합니다. 다시 실행하면 그 자리에서 이어집니다.
4. 저장된 터널부터 재현하려면 `python run_ai.py --tunnel-test --blocks 300`을 사용합니다. 현재 레이스를 저장된 시험 상태로 바꾸는 옵션입니다.

현재 아이템은 120프레임 간격의 Z 입력입니다. 회전 복구 중이거나 경로에서 멀면 입력을 억제합니다. 아이템 종류별 전략, 다른 코스, AI끼리 대결 학습은 아직 구현하지 않았습니다.

## 관측과 제어

6프레임마다 `telemetry.json`을 읽고 같은 run ID, sequence, frame인지 검사합니다. ROM SHA-1은 `579c48e211ae952530ffc8738709f078d5dd215e`입니다. 코스와 플레이어 수, 모드, 사람 조작 캐릭터 상태, 경로 데이터 범위도 검사합니다. 불일치하면 중단합니다.

메인 메모리 주소는 빅엔디언이며 Player 2 구조체는 `0xF7768`입니다. 상대 오프셋은 위치 XYZ `0x14/0x18/0x1C`, yaw `0x2E`, 속도 벡터 X/Z `0x34/0x3C`, speed `0x94`, effects `0xBC`입니다. 경로 포인터는 `0x164550`, 점 개수는 `0x1645C8`, P2 최근접 경로 인덱스는 `0x16443A`, 랩은 `0x164394`입니다. 실행 중 631개 경로점과 저장 상태의 위치·방향을 확인했습니다.

전방 경로점을 향한 각도 오차로 조향합니다. 큰 각도 오차는 감속 후 A+B 회전으로 줄입니다. 정지 고착은 짧게 후진하며, 복구 횟수와 회전 시간에는 상한이 있습니다. 시작 대기와 완주에는 가속하지 않습니다.

2026-10-11 주행 안정성 조정: 전방 경로의 굽은 정도와 방향 오차로 목표 속도를 정하고, 이를 넘으면 가속을 놓습니다. 일반 조향은 6프레임마다 최대 18단위씩 변하며 방향 오차에 대한 반응을 높였습니다. 회전/후진 복구 입력은 이 제한에서 제외합니다. 복구 시도 상한은 정상 속도로 경로 인덱스가 30회 연속 전진하면 초기화합니다. 이는 다른 구간의 사고 때문에 레이스 전체가 중단되는 것을 막습니다. 아이템 정책은 변경하지 않았습니다.

근거: [MK64 구조체](https://github.com/n64decomp/mk64/blob/master/include/common_structs.h), [경로 코드](https://github.com/n64decomp/mk64/blob/master/src/cpu_vehicles_camera_path.c), [BizHawk 경로 참조](https://github.com/weatherton/BizHawkMarioKart64/blob/master/MarioKart64_Waypoints.lua), [Lua API](https://tasvideos.org/Bizhawk/LuaFunctions).

시험별 화면, 입력, 관측과 결과는 `runtime/live/trials/<run_id>/`에 남습니다. 과거 이미지 기반 `road` 모드는 역주행 실패가 있어 기본값에서 제외했습니다.
