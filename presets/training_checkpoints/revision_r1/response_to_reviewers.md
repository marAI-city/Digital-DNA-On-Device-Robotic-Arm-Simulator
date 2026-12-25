# Response to Mock Peer-Review Critiques (Revision R1)

**Manuscript:** *Digital DNA: Sub-Kilobyte Dual-Timescale Neural Controllers for Real-Time Dexterous Robotic Manipulation*  
**Target Journal:** *Journal of Computational Design and Engineering* (JCDE, Oxford University Press)  
**Baseline Git Commit:** `4941412` (all new Revision R1 artifacts archived without overwriting legacy files under `presets/training_checkpoints/revision_r1/`)

We thank the mock reviewers for an exceptionally thorough forensic audit of our code, checkpoints, statistical tests, and manuscript framing. Every issue identified in **P0–P5** was verified directly in the source code and addressed via fresh, strictly leak-free experiments, honest weakening/retraction of unsupported claims, and complete synchronization of text, tables, figures, firmware builds, and supplementary files.

---

## 1. Master Change Summary Table (항목 | 이전 | 이후 | 근거 파일)

| 항목 | 이전 (Pre-Revision) | 이후 (Revision R1) | 근거 파일 |
|---|---|---|---|
| **P0-1 모델 선택 및 테스트 누수 제거** | `unseenNom.accuracyPct`(테스트 20시드 5001..5020/8001..8020)로 최종 체크포인트 선택, 학습 배치에 $V_{\text{val}}$ 앵커 혼입 | 런타임 중복 검사(`assertDisjointSeedPartitions`) 적용: 학습(`16001..29999`), 선택용 $V_{\text{val}}$(`41001..43020`), 시연(`31001..33500`), 새 테스트(`50001..65100`) 완전 분리 | `web/scripts/revision_r1_common_trainer.ts`, `revision_r1/p0_common_trainer_summary.json` |
| **P0-2 공정 공통 학습기 5시드 절제 (Task 1)** | `single_tau` 3시드 `60.7±42.9%`, `CTRNN` `42.3±30.2%`, `no_l2` 별도 초매개변수(`σ=0.28, lr=0.14`) | 동일 조건 5시드(3,240 rollout, $N-1$ SD, $n=100$ 새 테스트): `Linear-152` `55.0±50.8%`(선택 `99%/87%`), `Comp. MLP` `44.8±43.5%`(`96%/91%`), `CTRNN` `31.2±39.7%`(`79%/67%`), `Full DNA` `29.8±41.1%`(`82%/82%`), `No-L2` `21.8±30.0%`(`58%/57%`), `Single-τ` `15.8±35.3%`(`79%/69%`), `Comp. GRU` `0.0%` | `revision_r1/p0_common_trainer_summary.json`, `main.tex` Table 3 & Table A2 |
| **P0-2 공정 공통 학습기 5시드 절제 (Task 2)** | `single_tau` 3시드 `4.7±5.9%`(커리큘럼/롤아웃 불일치), `CTRNN` `24.3±10.8%` | 동일 조건 5시드: `Single-τ` `35.4±34.3%`(선택 `84%/77%`), `CTRNN` `35.2±26.1%`(`58%/7%`), `No-L2` `32.0±32.0%`(`88%/72%`), `Linear-152` `32.0±32.7%`(`68%/67%`), `Full DNA` `28.6±23.7%`(`66%/34%`), `Comp. MLP` `23.2±21.7%`(`30%/29%`), `Comp. GRU` `20.0±14.1%`(`39%/37%`) | `revision_r1/p0_common_trainer_summary.json`, `main.tex` Table 3 & Table A2 |
| **P0-2 공정 $L_2$ 양자화 비교 ($\lambda=0$만 변경)** | $\max|W|$ +43~82% 증가, 500 Hz MAE 1.7~2.25배 증가 주장 (불공정 설정 기인) | 동일 설정 5시드 평균: $\max|W|$ `1.56±0.20 vs 1.46±0.23`(T1), `1.74±0.18 vs 1.87±0.37`(T2); MAE `0.0052 vs 0.0043`(T1), `0.0067 vs 0.0060`(T2). 단, Task 2에서 $\lambda=0$은 가중치 분산 2배 및 W8A32 정확도 `-3.0 pp` 하락 (`λ>0`은 `+1.6 pp`) → **과장 주장 철회·축소** | `revision_r1/p0_common_trainer_summary.json`, `main.tex` Table 4B & Fig. 5B |
| **P1-1 스캐폴드 기여 분리 (`Zero/Const` & `Linear-152`)** | 미포함 | `Zero/Const` **0%/0%** (스캐폴드 단독 불가 입증); `Linear-152`(152p, 184 B INT8) Task 1 **99%/87%** (5시드 평균 55.0%), Task 2 **68%/67%** (평균 32.0%) | `revision_r1/p0_common_trainer_summary.json`, `main.tex` Sec. 5.1 & Table 3 |
| **P1-2 FSM 실패 단계 진단 및 $V_{\text{val}}$ 전용 튜닝** | 미튜닝 FSM (T1 0%, T2 20%) | T2 미튜닝(`21%`, 100/100 파지, 66/100 리프트: 순간 `alpha` 점프가 원인) → $V_{\text{val}}$ 64후보(1,280 rollout) 튜닝 후 리프트 `94/100`, 새 테스트 **36% Nom / 7% DR**. T1 60후보(1,200 rollout) 튜닝 후에도 **0%** (대향 파지·롤 탈락 20/20) | `revision_r1/p1_2_fsm_diagnosis_and_tuning.json`, `main.tex` Sec. 5.1 & Table 3 |
| **P1-3 공식 ARM Cortex-M4F/M7 크로스 컴파일 & 실측** | x86\_64 호스트 측정 + M4F 해석적 추정만 기재 | 공식 `arm-none-eabi-gcc 13.3.1` 링크 ELF(`+libm` 포함) 실측 크기: **M4F/M7 DNA W8A32 = 4,012 B Flash / 1,104 B SRAM** (10-skill 11.9 KB) vs. **MLP-256 W8A32 = 77,116 B Flash / 3,152 B SRAM** (10-skill 728.1 KB > 512 KB STM32F407 초과). **실물 보드 DWT 사이클 측정은 `TODO(미실행)`로 정직하게 표기** | `revision_r1/p1_3_arm_cross_compile.json`, `edge_c/stm32_dwt_benchmark.c`, `edge_c/BUILD_STM32.md`, `main.tex` Table 7B & Fig. 8B |
| **P1-4 클러터 Retry-Only 대조군 & 엄격 Containment** | Retry-Only 미포함; 1-Gene/2-Gene 우위 해석 불명확; 엄격 Red 비이탈률 각주 숨김 | Retry-Only(최대 4회 직접 재시도, 정리 0회) 추가 및 주 지표와 엄격 Red 비이탈률 병기: $K=6$ Retry-Only **56% / 42%** vs 1-Gene `40%/24%` ($p=0.039$) vs 2-Gene `46%/16%` (엄격 $p=0.0010$); $K=8$ Retry-Only `34%/18%` vs 2-Gene `36%/4%` (엄격 $p=0.0391$); $K=10$ Retry-Only `22%/6%` vs 1-Gene `28%/6%` vs 2-Gene `24%/2%` (W8A32 `40%/4%`) → **주장 하향·재해석** | `revision_r1/eval_partD_clutter.json`, `revision_r1/p2_statistical_audit.json`, `main.tex` Table 10B & Fig. 10B |
| **Stage-2 R1 DNA & Pareto 비열등성 ($\Delta=5\%\text{p}$)** | 96%/90% T1, 78%/87% T2 (레거시 테스트 선택 포함), "statistically comparable" 비열등성 미검정 | Stage-2 $V_{\text{val}}$ 40시드 전용 정제 후 새 테스트 $n=100$: **DNA R1 90%/84% (T1, 66.5 J) / 74%/62% (T2, 58.4 J)** [W8A32: **90%/84%**, **79%/63%**]. 사전등록 $\Delta=5\%\text{p}$ Holm 보정 비열등성: **T1 Nom 전 4종 성립** ($p_{\text{NI}}\le 0.0006$); T1 DR 3종 성립(`MLP-256` $p_{\text{NI}}=0.065$ 미성립); **T2 Nom 미성립**(Heavy 79~82% 우위 5~8 pp); T2 DR 유의차 미검출($p=1.00$). Diffusion 14 ms CPU는 T1 **63%/61%** (`-25 pp` 급락) | `revision_r1/eval_partA_main_pareto.json`, `revision_r1/p2_statistical_audit.json`, `main.tex` Table 9 & Fig. 9 |
| **현실 물리 민감도 (Combined Realistic)** | $\mu=1.0, \pm 1.5\text{ Nm}, \zeta=0.80$: 29% DNA / 37% MLP / 35% LSTM (T1) | 더 엄격한 $\mu=0.8, \pm 1.5\text{ Nm}, \zeta=0.80$, 새 테스트 $n=100$: **T1 49% DNA / 48% MLP / 47% LSTM; T2 40% DNA / 49% MLP / 61% LSTM** — 초록·결론에 명시 | `revision_r1/eval_partC_physics_and_4factor.json`, `main.tex` Abstract, Table 5, Sec. 7 |
| **P2 통계 표기 정정** | 표 4 SD가 $N$ 분모, "exact 95% Wilson" 오기, 다중비교 불명확 | 전 다중시드 표본 SD($N-1$), "95% Wilson score CI" 정정, 사전등록 $\Delta=5\%\text{p}$ 비열등성 + 4종 Heavy / 5개 $K$ 패밀리별 Holm–Bonferroni 보정 명시 | `web/scripts/revision_r1_stats.py`, `revision_r1/p2_statistical_audit.json` |
| **P3 본문 11개 지적 반영** | "unbiased upper-bound", "bare-metal verified", $\mathbb{Z}_8^{672}$, Salimans(2017) 부정확 인용, 6,945~8,687단어 | 전 11건 반영 완료: 교사 모방 한계 명시, "host-side ISO C99 verification"(i5-14500 명시), 시뮬레이션 전용 연구 및 현실 물리 저하 초록·결론 명시, "high-speed"를 Tier 3~5로 한정, $\{-127,\dots,127\}^{672}$ 정정, BIBO 제어기 상태 유계성 한정($\rho\le 1.011$), Salimans(2017) 내재차원 정정, 본문 산문 **6,559단어**(JCDE 권장 6,000~8,000단어 준수) | `overleaf_jcde_submission/main.tex` |
| **P4 선행연구 4편 추가 + 기존 33편 Crossref 검증** | 33편 | 원문 검증 후 4편 추가(총 37편): `zhang2025catch` (ICRA 2025), `huang2023dynamic` (CoRL 2023), `choromanski2018structured` (ICML 2018), `mania2018simple` (NeurIPS 2018) 및 2장 비교 서술; 기존 33편 Crossref 전수 대조(오류 0건) | `overleaf_jcde_submission/references.bib`, `main.tex` Sec. 2 |
| **P5 ORCID, LICENSE, 컴파일 검증** | LICENSE 부재 | 루트 `LICENSE` (MIT License) 추가, 저자 3인 실 ORCID 유지, `tectonic` 컴파일 오류 0 / BibTeX 경고 0 / 미정의 참조 0 / `Overfull \hbox` 0 | `LICENSE`, `overleaf_jcde_submission/main.pdf` |

---

## 2. 정직하게 약화·철회한 기존 주장 목록 (Rule 2 준수)

1. **"12–50 ms 느린 체세포 시간대역이 Task 2 처음부터 학습에 필수적이다"** → **철회**. 동일 커리큘럼·롤아웃(3,240) 공정 학습에서 `Single-tau`가 Task 2 5시드 평균 `35.4±34.3%`(선택 `84%/77%`)로 `Full DNA`(`28.6±23.7%`, 선택 `66%/34%`)를 상회함. 기존 `4.7%` 붕괴는 커리큘럼/롤아웃 불일치의 산물이었음을 본문에 명시.
2. **"표준 CTRNN은 $h_t$ 부재로 크게 붕괴한다"** → **약화**. 공정 조건에서 `CTRNN`도 5시드 명목 평균 `31.2%`(T1) / `35.2%`(T2)를 달성함(단, Task 2 DR 평균은 `18.6%`로 낮음).
3. **"$L_2$ 정규화 제거 시 $\max|W|$가 43~82% 폭증하고 500 Hz 양자화 MAE가 1.7~2.25배 증가한다"** → **철회·축소**. $\lambda=0$만 정확히 분리하자 평균 $\max|W|$ 및 MAE 차이는 미미했으며, $L_2$의 실질적 효과는 Task 2 시드 간 가중치 분산 절반 감소(`SD 0.175 vs 0.366`) 및 W8A32 명목 하락(`-3.0 pp`) 억제로 정직하게 축소 서술.
4. **"2-Gene Bin-C 정리가 밀집 클러터 신뢰도를 복원한다"** → **하향·재해석**. P1-4 `Retry-Only` 대조군 추가 결과, 주 성공률 회복의 대부분은 폐루프 다회 재시도에서 기인하며, `Retry-Only`가 $K=6, 8$에서 엄격한 Red 비이탈률을 통계적으로 유의하게 더 높게 유지함(`42% vs 16%`, $p=0.0010$; `18% vs 4%`, $p=0.0391$).
5. **"Heavy 베이스라인이 unbiased upper-bound이다"** → **철회**. Heavy 베이스라인은 Digital DNA 시연 기반 다중 조건 노이즈 모방학습(Noisy BC)으로 학습되었으므로 독립 RL 상한이 아닌 동일 인터페이스 용량 기준선임을 4장과 5.6절에 명시.
6. **"제어기 안정성(closed-loop stability)"** → **범위 한정**. Jacobian 스펙트럼 반경이 Task 2에서 일시적으로 $\rho \le 1.011$을 기록하므로, 안정성 주장을 로봇 폐루프 Lyapunov 안정성이 아닌 **신경 제어기 내부 상태 및 출력의 BIBO 유계성**으로 엄격히 한정.

---

## 3. 남은 TODO (미실행 항목 — 추정치 미기재)

- **TODO(미실행 — P1-3 실물 STM32 DWT 사이클 실측)**: 물리적 STM32F407(Cortex-M4F 168 MHz) 및 STM32H743(Cortex-M7 480 MHz) 개발 보드가 현재 환경에 없어, 공식 `arm-none-eabi-gcc 13.3.1` 크로스 컴파일 ELF 크기(`DNA W8A32 4,012 B Flash / 1,104 B SRAM` vs `MLP-256 W8A32 77,116 B Flash / 3,152 B SRAM`)까지만 실측 보고하고, DWT 사이클 카운터 기반 평균/최악 실행 시간은 논문 표 7B 및 6.2절에 `Pending HW`로 명시했습니다. 에뮬레이터 시간이나 대략적 추정치는 논문에 넣지 않았습니다. 보드 확보 시 `edge_c/stm32_dwt_benchmark.c`와 `edge_c/BUILD_STM32.md`로 즉시 측정 가능합니다.
- **TODO(향후 연구 — 실물 로봇 검증 및 독립 Heavy RL)**: 실물 UR5e + 다지 손 하드웨어 전이 및 백만 롤아웃급 독립 심층 RL 베이스라인 학습은 본 시뮬레이션 논문의 범위 밖 향후 연구로 명시했습니다.
