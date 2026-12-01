# [13] 확장 (b13x) — task 지도 (Spatial 에서 만든 모델 그대로; 성공률 %)

구분 (설명용, 미리 고정): zero-shot ≥ 90% = 원래 됨 / 차이 ≥ +20%p = DART 가 올림 / 차이 ≤ −20%p = DART 가 내림 / 그 밖에서 DART < 50% = 낮게 남음 / 나머지 = 비슷. Spatial t0 = 적응 task.

| suite | task | 지시문 | 횟수 | Panda | zero-shot | DART(α*) | 차이 %p | 구분 |
|---|---|---|---|---|---|---|---|---|
| libero_spatial | t0 | pick up the black bowl between the plate and the ramekin and place it on the plate | 20 |  | 30 | 95 | +65 | 적응 task |
| libero_spatial | t1 | pick up the black bowl next to the ramekin and place it on the plate | 50 | 100 | 70 | 98 | +28 | DART 가 올림 |
| libero_spatial | t2 | pick up the black bowl from table center and place it on the plate | 20 |  | 95 | 100 | +5 | 원래 됨 |
| libero_spatial | t3 | pick up the black bowl on the cookie box and place it on the plate | 50 | 100 | 58 | 98 | +40 | DART 가 올림 |
| libero_spatial | t4 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | 20 |  | 40 | 65 | +25 | DART 가 올림 |
| libero_spatial | t5 | pick up the black bowl on the ramekin and place it on the plate | 50 | 98 | 16 | 22 | +6 | 낮게 남음 |
| libero_spatial | t6 | pick up the black bowl next to the cookie box and place it on the plate | 20 |  | 90 | 100 | +10 | 원래 됨 |
| libero_spatial | t7 | pick up the black bowl on the stove and place it on the plate | 50 | 100 | 56 | 66 | +10 | 비슷 |
| libero_goal | t1 | put the bowl on the stove | 50 | 100 | 70 | 70 | +0 | 비슷 |
| libero_goal | t3 | open the top drawer and put the bowl inside | 50 | 90 | 6 | 12 | +6 | 낮게 남음 |
| libero_goal | t5 | push the plate to the front of the stove | 50 | 98 | 0 | 2 | +2 | 낮게 남음 |
| libero_goal | t7 | turn on the stove | 50 | 100 | 80 | 98 | +18 | 비슷 |

구분별 task 수: 적응 task 1, DART 가 올림 3, 원래 됨 2, 낮게 남음 3, 비슷 3

낮게 남음 · DART 가 내림 (지시문):

- libero_spatial t5 (낮게 남음; zero-shot 16% → DART 22%): pick up the black bowl on the ramekin and place it on the plate
- libero_goal t3 (낮게 남음; zero-shot 6% → DART 12%): open the top drawer and put the bowl inside
- libero_goal t5 (낮게 남음; zero-shot 0% → DART 2%): push the plate to the front of the stove
