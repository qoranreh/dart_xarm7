# [13] 확장 C (b13x) — 표 4: 넓히기 (task 당 20회, 클라이언트 5개)

| 블록 | suite · task | 행 | 합계 | 평균 % (95% CI) | 표시 |
|---|---|---|---|---|---|
| Goal 나머지 | libero_goal t0,2,4,6,8,9 | θ0 · Panda (b13x_goalr_panda) | 117/120 | 97.5 (92.9–99.5) | 대조군 통과 |
| Goal 나머지 | libero_goal t0,2,4,6,8,9 | zero-shot θ0 · xArm7 (b13x_goalr_theta0) | 72/120 | 60.0 (50.7–68.8) |  |
| Goal 나머지 | libero_goal t0,2,4,6,8,9 | DART θ*(α*=0.2) · xArm7 (b13x_goalr_dart) | 92/120 | 76.7 (68.1–83.9) |  |
| Spatial 나머지 | libero_spatial t8,9 | θ0 · Panda (b13x_spr_panda) | 39/40 | 97.5 (86.8–99.9) | 대조군 통과 |
| Spatial 나머지 | libero_spatial t8,9 | zero-shot θ0 · xArm7 (b13x_spr_theta0) | 25/40 | 62.5 (45.8–77.3) |  |
| Spatial 나머지 | libero_spatial t8,9 | DART θ*(α*=0.2) · xArm7 (b13x_spr_dart) | 35/40 | 87.5 (73.2–95.8) |  |
| Object | libero_object t0,1,2,3,4,5,6,7,8,9 | θ0 · Panda (b13x_obj_panda) | 197/200 | 98.5 (95.7–99.7) | 대조군 통과 |
| Object | libero_object t0,1,2,3,4,5,6,7,8,9 | zero-shot θ0 · xArm7 (b13x_obj_theta0) | 60/200 | 30.0 (23.7–36.9) |  |
| Object | libero_object t0,1,2,3,4,5,6,7,8,9 | DART θ*(α*=0.2) · xArm7 (b13x_obj_dart) | 160/200 | 80.0 (73.8–85.3) |  |
| LIBERO-10 | libero_10 t0,1,2,3,4,5,6,7,8,9 | θ0 · Panda (b13x_l10_panda) | 188/200 | 94.0 (89.8–96.9) | 대조군 통과 |
| LIBERO-10 | libero_10 t0,1,2,3,4,5,6,7,8,9 | zero-shot θ0 · xArm7 (b13x_l10_theta0) | 25/200 | 12.5 (8.3–17.9) |  |
| LIBERO-10 | libero_10 t0,1,2,3,4,5,6,7,8,9 | DART θ*(α*=0.2) · xArm7 (b13x_l10_dart) | 94/200 | 47.0 (39.9–54.2) |  |

| 블록 | DART(α*) − zero-shot %p | 짝 95% CI | A만 / B만 | McNemar p | Holm p | 판정 |
|---|---|---|---|---|---|---|
| Goal 나머지 | +16.7 | +8.3 ~ +25.0 | 26 / 6 | 0.000535 |  | 지지 |
| Spatial 나머지 | +25.0 | +10.0 ~ +40.0 | 11 / 1 | 0.00635 |  | 지지 |
| Object | +50.0 | +43.0 ~ +57.0 | 107 / 7 | 4.23e-24 | 1.27e-23 | 지지 |
| LIBERO-10 | +34.5 | +27.5 ~ +41.0 | 79 / 10 | 1.87e-14 | 3.75e-14 | 지지 |
| Goal 표 3 (참고, 50회) | +6.5 | +1.0 ~ +12.0 | 24 / 11 | 0.041 | 0.041 | 지지 |

Holm 보정: Goal (표 3)·Object·LIBERO-10 중 있는 검정 3개 (goal (표 3), Object, LIBERO-10).
