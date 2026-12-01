# [13] 확장 B (b13x) — 표 3: LIBERO-Goal 보고 task (t1 t3 t5 t7 × 초기 상태 0–49, 조건 v0, seed 7, 클라이언트 5개)

Spatial t0 시연 1쌍으로 만든 모델 그대로 (α* = 0.2, results/b13_alpha_choice.txt). 새로 고른 것 없음.

| 방법 · 로봇 | 태그 | t1 /50 | t3 /50 | t5 /50 | t7 /50 | 합계 | 평균 % (95% CI) |
|---|---|---|---|---|---|---|---|
| θ0 · Panda (양성 대조) | b13x_goal_panda | 50 | 45 | 49 | 50 | 194/200 | 97.0 (93.6–98.9) |
| zero-shot θ0 · xArm7 | b13x_goal_theta0 | 35 | 3 | 0 | 40 | 78/200 | 39.0 (32.2–46.1) |
| DART θ*(α*=0.2) · xArm7 | b13x_goal_dart_main | 35 | 6 | 1 | 49 | 91/200 | 45.5 (38.5–52.7) |
| DART θ*(α=0.4, 참고) · xArm7 | b13x_goal_dart_a0.4 | 36 | 8 | 1 | 50 | 95/200 | 47.5 (40.4–54.7) |

## 짝 비교 ((task_id, episode) 200쌍)

| 비교 | 차이 %p | 짝 부트스트랩 95% CI | A만 성공 / B만 성공 | McNemar 정확 p | task별 차이 %p (t1 t3 t5 t7) | 판정 |
|---|---|---|---|---|---|---|
| DART(α*) − zero-shot | +6.5 | +1.0 ~ +12.0 | 24 / 11 | 0.041 | +0 +6 +2 +18 | 지지 |
| DART(0.4) − zero-shot | +8.5 | +2.0 ~ +15.0 | 31 / 14 | 0.0161 | +2 +10 +2 +20 | 지지 |
| DART(α*) − DART(0.4) | -2.0 | -7.0 ~ +3.0 | 12 / 16 | 0.572 | -2 -4 +0 -2 | 참고 |

## 판정 (미리 정한 기준 그대로)

- 표시: 대조군 통과
- Goal 판정 (DART(α*) − zero-shot): **지지**
- 카드 가설: **H1** (지지 = H1, 역효과·효과 없음 = H2, 판단 불가는 그대로)

지시문: t1 "put the bowl on the stove" · t3 "open the top drawer and put the bowl inside" · t5 "push the plate to the front of the stove" · t7 "turn on the stove"
