# [13-후속1] b13f1 — 적응 task 바꾸기 (보고 task t1 t3 t5 t7 × 초기 상태 0–49, α=0.4, 조건 v0, seed 7)

| 행 | 태그 | t1 /50 | t3 /50 | t5 /50 | t7 /50 | 합계 /200 | 평균 % (95% CI) |
|---|---|---|---|---|---|---|---|
| zero-shot θ0 · xArm7 | b13f1_theta0 | 34 | 26 | 12 | 28 | 100 | 50.0 (42.9–57.1) |
| DART 적응 t0 (α=0.4) · xArm7 | b13f1_dart_t0 | 49 | 50 | 8 | 30 | 137 | 68.5 (61.6–74.9) |
| DART 적응 t2 (α=0.4) · xArm7 | b13f1_dart_t2 | 49 | 42 | 4 | 34 | 129 | 64.5 (57.4–71.1) |
| DART 적응 t4 (α=0.4) · xArm7 | b13f1_dart_t4 | 41 | 50 | 6 | 40 | 137 | 68.5 (61.6–74.9) |
| DART 적응 t6 (α=0.4) · xArm7 | b13f1_dart_t6 | 20 | 49 | 1 | 27 | 97 | 48.5 (41.4–55.7) |

## ① DART_tK − zero-shot (200쌍)

| 적응 task | 차이 %p | 짝 95% CI | A만 / B만 | McNemar p | task별 (t1 t3 t5 t7) | 판정 |
|---|---|---|---|---|---|---|
| t0 | +18.5 | +11.0 ~ +26.5 | 58 / 21 | 3.8e-05 | +30 +48 -8 +4 | 지지 |
| t2 | +14.5 | +7.0 ~ +22.5 | 52 / 23 | 0.0011 | +30 +32 -16 +12 | 지지 |
| t4 | +18.5 | +12.0 ~ +25.5 | 51 / 14 | 4.5e-06 | +14 +48 -12 +24 | 지지 |
| t6 | -1.5 | -8.5 ~ +5.5 | 32 / 35 | 0.81 | -28 +46 -22 -2 | 판단 불가 |

## ② DART_tK − DART_t0 (200쌍, Holm 보정)

| 적응 task | 차이 %p | 짝 95% CI | A만 / B만 | McNemar p | Holm p | task별 (t1 t3 t5 t7) |
|---|---|---|---|---|---|---|
| t2 | -4.0 | -10.5 ~ +2.5 | 19 / 27 | 0.3 | 0.6 | +0 -16 -8 +8 |
| t4 | +0.0 | -5.5 ~ +5.5 | 17 / 17 | 1 | 1 | -16 +0 -4 +20 |
| t6 | -20.0 | -27.0 ~ -13.0 | 13 / 53 | 7.2e-07 | 2.2e-06 | -58 -2 -14 -6 |

## 네 모델 묶음 (DART_t0 t2 t4 t6)

- 성공률 평균 62.5% · 최고−최저 20.0%p (최고 t0, 최저 t6) · Cochran Q = 41.58, p = 4.9e-09 (자유도 3)

## 모듈별 δ 비교 (A = δ_t0, B = δ_tK, 둘 다 α=0.4; 기록용)

| 적응 task | 전체 ‖δ_tK‖/‖δ_t0‖ · cos | vision | VLM | expert |
|---|---|---|---|---|
| t2 | 1.017 · 0.035 | 1.051 · 0.037 | 1.007 · 0.029 | 1.007 · 0.048 |
| t4 | 1.059 · 0.021 | 1.060 · 0.021 | 1.059 · 0.013 | 1.059 · 0.045 |
| t6 | 1.053 · 0.022 | 1.069 · 0.024 | 1.053 · 0.016 | 1.032 · 0.038 |

## 판정 (미리 정한 기준 그대로)

- 판정: 민감 (H2) — 둔감 H1 = 네 모델 모두 ① 지지 (아니오) 이고 최고−최저 < 14%p / 민감 H2 = 최고−최저 ≥ 14%p
- 범위: 최고−최저 20.0%p (t0 68.5 · t2 64.5 · t4 68.5 · t6 48.5%), 평균 62.5%
- Cochran Q 41.58, p 4.9e-09

## 쓴 시연 (STOP1 규칙)

```
# [13-후속1 b13f1] STOP1 (a)(b) 시연 선택 (규칙: demo_0 부터, Panda 재생·xArm7 재타깃 둘 다 끝에서 성공하는 첫 번호) — 잡 143242.ECE-util1
t2 N=0 failed= wall=200s
t2 t2 demo_0: Panda 첫 성공 92 · xArm7 첫 성공 85 · 프레임 {'src_panda': 103, 'tgt_xarm7_retarget_rotclip': 103} · ±1 클립 11스텝 · env_meta 'XARM7_COLOR=white, XARM7_DYNAMICS=panda' · task 'pick up the black bowl from table center and place it on the plate' · 확인 15/15
t4 N=1 failed=demo_0(xArm7) wall=351s
t4 t4 demo_1: Panda 첫 성공 110 · xArm7 첫 성공 107 · 프레임 {'src_panda': 142, 'tgt_xarm7_retarget_rotclip': 142} · ±1 클립 36스텝 · env_meta 'XARM7_COLOR=white, XARM7_DYNAMICS=panda' · task 'pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate' · 확인 15/15
t6 N=1 failed=demo_0(Panda) wall=252s
t6 t6 demo_1: Panda 첫 성공 125 · xArm7 첫 성공 120 · 프레임 {'src_panda': 137, 'tgt_xarm7_retarget_rotclip': 137} · ±1 클립 28스텝 · env_meta 'XARM7_COLOR=white, XARM7_DYNAMICS=panda' · task 'pick up the black bowl next to the cookie box and place it on the plate' · 확인 15/15
```

방법: task 층화 짝 부트스트랩 (각 task 안에서 50쌍 복원추출), 10000회, 비교마다 default_rng(0), 백분위 2.5·97.5 · McNemar 엇갈린 쌍 이항 검정 (p=0.5) 양측 정확 · ② 의 McNemar p 3개에 Holm · Cochran Q 200쌍 × 4조건 (t0 t2 t4 t6), 자유도 3 · 평균 CI Clopper–Pearson 95%.
