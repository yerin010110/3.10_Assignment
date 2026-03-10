# GridWorld TD Learning

## 과제명
랜덤 벽 GridWorld에서 TD Learning 구현

## 과제내용
랜덤하게 생성되는 벽이 존재하는 4x4 GridWorld 환경을 만들고, 에이전트가 랜덤 정책(또는 ε-greedy)으로 움직일 때 TD Learning을 이용해 상태가치 V(s)를 학습한다.
환경 규칙과 이동 제약은 아래 “환경 규칙”을 따른다.

아래는 과제 요구사항을 정리한 목록이다.

- 4*4 GridWorld 환경 구현
- 시작 위치 `(0, 0)`
- 목표 위치 `(3, 3)`
- 행동 -> `0:왼쪽, 1:위, 2:오른쪽, 3:아래`
- 매 에피소드가 시작될 때마다 격자 안에 벽을 랜덤하게 생성(이동 불가)
  - 벽의 개수는 2개 또는 3개
  - 시작 위치에 벽이 생성되면 안 됨
  - 목표 위치에 벽이 생성되면 안 됨
  - 같은 위치에 벽이 중복 생성되면 안 됨
- 이동하려는 위치가 빈 칸이면 이동 가능
  - 격자를 벗어나면 원래 위치에 그대로 둠
  - 벽이 있는 칸으로 이동하면 제자리 유지
- 보상: 일반 이동 `-1`
- 목표: `(3, 3)`에 도착하면 에피소드 종료

## 일반 그리드 환경과 벽 그리드 환경의 상태가치 차이
일반 그리드 환경(벽 없음)에서는 모든 상태가 목표까지의 “평균 이동 횟수”에 상대적으로 비례하기 때문에, V(s)가 목표 방향으로 비교적 부드럽고 단조롭게 증가(덜 음수)하는 패턴을 보인다.
반면 벽이 있는 환경에서는 특정 경로가 막히거나 돌아가야 하는 경우가 생기므로, 같은 거리라도 가치가 크게 달라질 수 있다.
즉, 벽이 있는 환경의 V(s)는 “장애물 배치에 따른 국소적인 굴곡”이 생기고, 목표에 가까워도 벽에 의해 우회가 필요하면 값이 낮아질 수 있다.
또한 본 과제는 매 에피소드마다 벽 배치가 바뀌므로, 최종 V(s)는 고정된 장애물이 있는 환경보다 덜 매끈하고 분산된 형태가 된다.

랜덤 벽이 있는 4x4 GridWorld에서 TD(0)로 상태가치 V(s)를 학습하는 예제입니다.

## 주요 기능
- 매 에피소드마다 벽 2~3개 랜덤 생성 (시작/목표 제외)
- 랜덤 정책 또는 ε-greedy 정책 (기본)
- TD(0)로 V(s) 업데이트
- 텍스트 시각화 + Pygame 시각화

## 요구 사항
- Python 3.8+
- `--mode pygame` 사용 시 Pygame 필요

Pygame 설치 (선택):

```sh
pip install pygame
```

## 실행
텍스트 모드 (기본):

```sh
python3 gridworld_td.py
```

Pygame 모드:

```sh
python3 gridworld_td.py --mode pygame --episodes 200 --fps 10
```

## 옵션
- `--mode` `text|pygame`
- `--episodes` 에피소드 수
- `--alpha` 학습률
- `--gamma` 감가율
- `--epsilon` ε-greedy 탐험 비율
- `--max-steps` 에피소드 최대 스텝
- `--render-episodes` 단계별 출력할 에피소드 수 (텍스트 모드)
- `--fps` 프레임 속도 (Pygame 모드)
- `--seed` 랜덤 시드
- `--window` 학습 곡선 평균 구간 (텍스트 모드)

## 환경 규칙
- 시작 위치: `(0, 0)`
- 목표 위치: `(3, 3)`
- 행동: `0=왼쪽, 1=위, 2=오른쪽, 3=아래`
- 보상: 이동마다 `-1`
- 목표 도착 시 에피소드 종료
- 격자 밖 또는 벽으로 이동 시 제자리 유지

## 설명
이 과제는 “랜덤 벽이 있는 GridWorld 환경”과 “TD(0) 가치학습”을 한 흐름으로 묶어 구현하는 것입니다. 먼저 4x4 격자를 만들고, 에피소드가 시작될 때마다 벽을 2~3개 랜덤으로 배치합니다. 이때 시작 `(0, 0)`과 목표 `(3, 3)` 위치에는 벽이 절대 생기지 않도록 해야 합니다. 에이전트가 이동하려는 칸이 격자 밖이거나 벽이면, 이동하지 않고 제자리에 그대로 둡니다.

학습 부분은 매 스텝마다 바로 업데이트하는 TD(0) 방식입니다. 현재 상태를 s, 다음 상태를 s'라고 하면 아래 식으로 현재 상태의 가치를 갱신합니다.

`V(s) ← V(s) + α [ r + γ V(s') − V(s) ]`

여기서 핵심은 “이동하기 전 상태”의 가치가 업데이트된다는 점입니다. 그래서 코드에서는 항상 현재 상태를 먼저 저장하고, 행동을 수행한 뒤 보상을 받아 TD 업데이트를 적용하는 순서를 지키는 것이 중요합니다.

구현 흐름을 자연스럽게 정리하면 다음과 같습니다.
- `reset()`에서 벽을 새로 생성하고 시작점으로 초기화
- 상태 s를 저장한 뒤 행동을 선택
- `step()`으로 다음 상태 s', 보상 r, 종료 여부를 받기
- TD(0) 식으로 V(s) 업데이트
- 목표 도달 시 에피소드 종료

## Pygame 실행 화면 
![alt text](image.png)

```sh
```

python3 gridworld_td.py  실행 출력 결과

Episode 1 start
A # . .
. . . .
. . . .
# . . G

Step 1, action 0, reward -1
A # . .
. . . .
. . . .
# . . G

Step 2, action 3, reward -1
S # . .
A . . .
. . . .
# . . G

Step 3, action 0, reward -1
S # . .
A . . .
. . . .
# . . G

Step 4, action 2, reward -1
S # . .
. A . .
. . . .
# . . G

Step 5, action 1, reward -1
S # . .
. A . .
. . . .
# . . G

Step 6, action 3, reward -1
S # . .
. . . .
. A . .
# . . G

Step 7, action 0, reward -1
S # . .
. . . .
A . . .
# . . G

Step 8, action 0, reward -1
S # . .
. . . .
A . . .
# . . G

Step 9, action 0, reward -1
S # . .
. . . .
A . . .
# . . G

Step 10, action 1, reward -1
S # . .
A . . .
. . . .
# . . G

Step 11, action 0, reward -1
S # . .
A . . .
. . . .
# . . G

Step 12, action 1, reward -1
A # . .
. . . .
. . . .
# . . G

Step 13, action 0, reward -1
A # . .
. . . .
. . . .
# . . G

Step 14, action 0, reward -1
A # . .
. . . .
. . . .
# . . G

Step 15, action 3, reward -1
S # . .
A . . .
. . . .
# . . G

Step 16, action 2, reward -1
S # . .
. A . .
. . . .
# . . G

Step 17, action 2, reward -1
S # . .
. . A .
. . . .
# . . G

Step 18, action 3, reward -1
S # . .
. . . .
. . A .
# . . G

Step 19, action 2, reward -1
S # . .
. . . .
. . . A
# . . G

Step 20, action 2, reward -1
S # . .
. . . .
. . . A
# . . G

Step 21, action 3, reward -1
S # . .
. . . .
. . . .
# . . A

Episode 2 start
A . . .
. . # .
. . . .
. . # G

Step 1, action 2, reward -1
S A . .
. . # .
. . . .
. . # G

Step 2, action 1, reward -1
S A . .
. . # .
. . . .
. . # G

Step 3, action 2, reward -1
S . A .
. . # .
. . . .
. . # G

Step 4, action 1, reward -1
S . A .
. . # .
. . . .
. . # G

Step 5, action 2, reward -1
S . . A
. . # .
. . . .
. . # G

Step 6, action 1, reward -1
S . . A
. . # .
. . . .
. . # G

Step 7, action 3, reward -1
S . . .
. . # A
. . . .
. . # G

Step 8, action 0, reward -1
S . . .
. . # A
. . . .
. . # G

Step 9, action 0, reward -1
S . . .
. . # A
. . . .
. . # G

Step 10, action 1, reward -1
S . . A
. . # .
. . . .
. . # G

Step 11, action 0, reward -1
S . A .
. . # .
. . . .
. . # G

Step 12, action 0, reward -1
S A . .
. . # .
. . . .
. . # G

Step 13, action 1, reward -1
S A . .
. . # .
. . . .
. . # G

Step 14, action 3, reward -1
S . . .
. A # .
. . . .
. . # G

Step 15, action 3, reward -1
S . . .
. . # .
. A . .
. . # G

Step 16, action 3, reward -1
S . . .
. . # .
. . . .
. A # G

Step 17, action 0, reward -1
S . . .
. . # .
. . . .
A . # G

Step 18, action 0, reward -1
S . . .
. . # .
. . . .
A . # G

Step 19, action 0, reward -1
S . . .
. . # .
. . . .
A . # G

Step 20, action 2, reward -1
S . . .
. . # .
. . . .
. A # G

Step 21, action 2, reward -1
S . . .
. . # .
. . . .
. A # G

Step 22, action 1, reward -1
S . . .
. . # .
. A . .
. . # G

Step 23, action 2, reward -1
S . . .
. . # .
. . A .
. . # G

Step 24, action 1, reward -1
S . . .
. . # .
. . A .
. . # G

Step 25, action 2, reward -1
S . . .
. . # .
. . . A
. . # G

Step 26, action 3, reward -1
S . . .
. . # .
. . . .
. . # A
State-Value V(s) after TD Learning:
  -7.91   -6.96   -6.84   -7.18
  -7.15   -6.67   -5.33   -4.98
  -7.02   -6.19   -2.68   -1.58
  -6.90   -5.39   -1.33    0.00

Learning curve (avg return per window):
Episodes     1-  500:  -17.57
Episodes   501- 1000:  -16.52
Episodes  1001- 1500:  -19.31
Episodes  1501- 2000:  -13.81
Episodes  2001- 2500:  -19.18
Episodes  2501- 3000:  -16.34
Episodes  3001- 3500:  -18.43
Episodes  3501- 4000:  -18.57
Episodes  4001- 4500:  -16.31
Episodes  4501- 5000:  -15.47


```
```

이 README는 캡처 파일을 포함하지 않으므로, 직접 실행 후 스크린샷을 저장해 위 경로에 두면 됩니다.

## 실행 로그 예시 (전체)
아래처럼 더 길게 출력되는 로그가 정상입니다.

## 실행 예시
텍스트 모드로 기본 실행:

```sh
python3 gridworld_td.py
```

텍스트 모드에서 1개 에피소드만 간단히 확인:

```sh
python3 gridworld_td.py --episodes 1 --render-episodes 1
```

Pygame 시각화 모드:

```sh
python3 gridworld_td.py --mode pygame --episodes 200 --fps 10
```

## 결과 해석
이 과제는 “모든 이동 보상이 -1”이므로, 학습된 V(s)는 대부분 음수 값이 됩니다.  
목표 지점 `(3, 3)`에 가까울수록 적은 이동으로 도달할 가능성이 높아지기 때문에, 보통 목표 근처 상태의 값이 덜 음수(더 큰 값)로 수렴합니다.  
랜덤 벽이 매 에피소드마다 바뀌기 때문에 값이 매끈하게 정렬되지는 않지만, 전체적으로는 목표 방향 쪽이 상대적으로 높은 값이 나타나는 흐름을 확인할 수 있습니다.

학습 곡선(평균 리턴)을 보면, 값이 완만하게 좋아지거나 요동칠 수 있습니다.  
이는 벽 배치가 매번 바뀌고 랜덤/ε-greedy 정책을 쓰기 때문이며, 에피소드 수를 늘리면 평균적으로는 안정적인 경향을 확인할 수 있습니다.

아래는 텍스트 모드의 결과 예시입니다.

## 과제 설명
이 과제는 “랜덤 벽이 있는 4x4 GridWorld”에서 TD(0)으로 상태가치 V(s)를 학습하는 프로그램을 구현하는 것이다.
에피소드가 시작될 때마다 벽을 2~3개 무작위로 생성하며, 시작 위치 `(0, 0)`와 목표 위치 `(3, 3)`에는 벽이 생성되지 않도록 한다.
벽은 에이전트가 통과할 수 없는 장애물로, 이동하려는 칸이 벽이거나 격자 밖이면 에이전트는 제자리에 머문다.
이동할 때마다 보상은 `-1`이 주어지며, 목표 위치에 도달하면 에피소드가 종료된다.

학습은 매 스텝마다 업데이트하는 TD(0) 방식으로 수행한다.
현재 상태를 s, 다음 상태를 s'라고 할 때, 업데이트 식은 다음과 같다.

`V(s) ← V(s) + α [ r + γV(s') − V(s) ]`

즉, 현재 상태에서 받은 보상 r과 다음 상태 가치 V(s')를 사용해 TD 오차를 계산하고, 이를 학습률 α만큼 현재 상태 가치에 반영한다.
이 과정은 에피소드 전체에 대해 반복되며, 에피소드가 진행될수록 목표에 가까운 상태의 가치는 덜 음수(더 큰 값)로 수렴하는 경향을 보인다.
다만 벽이 매 에피소드마다 랜덤하게 배치되기 때문에, 가치 함수는 일반적인 고정 벽 환경보다 더 분산된 형태를 가질 수 있다.

## 참고
- 벽 배치는 매 에피소드마다 새로 생성됩니다.
- pygame 미설치시 에러가 발생할 수 있습니다. "pip install pygame" 실행 필요합니다.