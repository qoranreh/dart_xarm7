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
| libero_spatial | t8 | pick up the black bowl next to the plate and place it on the plate | 20 | 100 | 85 | 100 | +15 | 비슷 |
| libero_spatial | t9 | pick up the black bowl on the wooden cabinet and place it on the plate | 20 | 95 | 40 | 75 | +35 | DART 가 올림 |
| libero_goal | t0 | open the middle drawer of the cabinet | 20 | 95 | 90 | 95 | +5 | 원래 됨 |
| libero_goal | t1 | put the bowl on the stove | 50 | 100 | 70 | 70 | +0 | 비슷 |
| libero_goal | t2 | put the wine bottle on top of the cabinet | 20 | 100 | 60 | 95 | +35 | DART 가 올림 |
| libero_goal | t3 | open the top drawer and put the bowl inside | 50 | 90 | 6 | 12 | +6 | 낮게 남음 |
| libero_goal | t4 | put the bowl on top of the cabinet | 20 | 95 | 85 | 100 | +15 | 비슷 |
| libero_goal | t5 | push the plate to the front of the stove | 50 | 98 | 0 | 2 | +2 | 낮게 남음 |
| libero_goal | t6 | put the cream cheese in the bowl | 20 | 100 | 50 | 75 | +25 | DART 가 올림 |
| libero_goal | t7 | turn on the stove | 50 | 100 | 80 | 98 | +18 | 비슷 |
| libero_goal | t8 | put the bowl on the plate | 20 | 100 | 75 | 90 | +15 | 비슷 |
| libero_goal | t9 | put the wine bottle on the rack | 20 | 95 | 0 | 5 | +5 | 낮게 남음 |
| libero_object | t0 | pick up the alphabet soup and place it in the basket | 20 | 90 | 50 | 75 | +25 | DART 가 올림 |
| libero_object | t1 | pick up the cream cheese and place it in the basket | 20 | 100 | 5 | 35 | +30 | DART 가 올림 |
| libero_object | t2 | pick up the salad dressing and place it in the basket | 20 | 95 | 0 | 100 | +100 | DART 가 올림 |
| libero_object | t3 | pick up the bbq sauce and place it in the basket | 20 | 100 | 55 | 90 | +35 | DART 가 올림 |
| libero_object | t4 | pick up the ketchup and place it in the basket | 20 | 100 | 45 | 90 | +45 | DART 가 올림 |
| libero_object | t5 | pick up the tomato sauce and place it in the basket | 20 | 100 | 0 | 85 | +85 | DART 가 올림 |
| libero_object | t6 | pick up the butter and place it in the basket | 20 | 100 | 20 | 60 | +40 | DART 가 올림 |
| libero_object | t7 | pick up the milk and place it in the basket | 20 | 100 | 35 | 95 | +60 | DART 가 올림 |
| libero_object | t8 | pick up the chocolate pudding and place it in the basket | 20 | 100 | 80 | 95 | +15 | 비슷 |
| libero_object | t9 | pick up the orange juice and place it in the basket | 20 | 100 | 10 | 75 | +65 | DART 가 올림 |
| libero_10 | t0 | put both the alphabet soup and the tomato sauce in the basket | 20 | 90 | 0 | 65 | +65 | DART 가 올림 |
| libero_10 | t1 | put both the cream cheese box and the butter in the basket | 20 | 100 | 5 | 10 | +5 | 낮게 남음 |
| libero_10 | t2 | turn on the stove and put the moka pot on it | 20 | 95 | 5 | 100 | +95 | DART 가 올림 |
| libero_10 | t3 | put the black bowl in the bottom drawer of the cabinet and close it | 20 | 100 | 5 | 0 | -5 | 낮게 남음 |
| libero_10 | t4 | put the white mug on the left plate and put the yellow and white mug on the right plate | 20 | 100 | 5 | 50 | +45 | DART 가 올림 |
| libero_10 | t5 | pick up the book and place it in the back compartment of the caddy | 20 | 100 | 65 | 70 | +5 | 비슷 |
| libero_10 | t6 | put the white mug on the plate and put the chocolate pudding to the right of the plate | 20 | 95 | 0 | 25 | +25 | DART 가 올림 |
| libero_10 | t7 | put both the alphabet soup and the cream cheese box in the basket | 20 | 100 | 15 | 60 | +45 | DART 가 올림 |
| libero_10 | t8 | put both moka pots on the stove | 20 | 60 | 5 | 35 | +30 | DART 가 올림 |
| libero_10 | t9 | put the yellow and white mug in the microwave and close it | 20 | 100 | 20 | 55 | +35 | DART 가 올림 |

구분별 task 수: 적응 task 1, DART 가 올림 22, 원래 됨 3, 낮게 남음 6, 비슷 8

낮게 남음 · DART 가 내림 (지시문):

- libero_spatial t5 (낮게 남음; zero-shot 16% → DART 22%): pick up the black bowl on the ramekin and place it on the plate
- libero_goal t3 (낮게 남음; zero-shot 6% → DART 12%): open the top drawer and put the bowl inside
- libero_goal t5 (낮게 남음; zero-shot 0% → DART 2%): push the plate to the front of the stove
- libero_goal t9 (낮게 남음; zero-shot 0% → DART 5%): put the wine bottle on the rack
- libero_10 t1 (낮게 남음; zero-shot 5% → DART 10%): put both the cream cheese box and the butter in the basket
- libero_10 t3 (낮게 남음; zero-shot 5% → DART 0%): put the black bowl in the bottom drawer of the cabinet and close it
