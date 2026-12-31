# VDSR 20-Layer NPU vs PNM vs PIM Architecture & DSE Simulator

2023년 VDSR(20계층 CNN) 프로젝트에서 확인한 메모리 병목을 바탕으로, **VDSR 전체 20계층**에 대해 **더블 버퍼링(Overlap)**, **아키텍처 대조(NPU vs PNM vs PIM)**, 그리고 **설계 공간 탐색(DSE)**을 수행한 Python 시뮬레이션 프로젝트입니다.

* **수행 기간:** 2026.12.31 (Google Colab)
* **사용 도구:** Python, NumPy, Pandas, Matplotlib

## 1. 실험 개요 및 기준 스펙
* **워크로드:** VDSR 20-layer Conv2D (`256×256`, `64ch`, `3×3`), im2col 기반 GEMM 변환
* **기준 하드웨어 (NPU Baseline):** 10 TOPS, 외부 DRAM 대역폭 68.25 GB/s (Ridge Point: 146.52 OPS/Byte)
* **비교 지표:** 지연시간(Latency), PE 활용률(PE Utilization), 총 에너지(Compute + SRAM + DRAM I/O + Leakage), EDP(Energy-Delay Product)

## 2. 단계별 핵심 결과

### Phase 1: Roofline 병목 분석 (Batch 1~8, FP32 vs INT8)
| 정밀도 / 배치 | Input AI | Mid AI | Output AI | 판정 (Ridge 146.52) |
| :--- | :---: | :---: | :---: | :--- |
| FP32 (Batch 1~8) | 3.94~3.95 | 28.77~28.80 | 0.50 | 전 계층 **Memory-bound** |
| INT8 (Batch 1~8) | 15.78 | 115.10~115.19 | 2.00 | 전 계층 **Memory-bound** |

* `256×256` 해상도 유지 구조로 인해 배치를 8배 키워도 활성화 데이터 비중이 커서 산술 강도(AI)가 거의 오르지 않음.

### Phase 2: 더블 버퍼링(Double Buffering) 기반 연산-메모리 중첩
| 정밀도 | 총 연산 시간 | 총 메모리 시간 | 직렬 → 중첩 지연시간 | 평균 PE 활용률 | 메모리 병목 계층 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| FP32 (Batch=1) | 8.713 ms | 46.784 ms | 55.495 → 46.784 ms | 18.62% | 20/20 |
| INT8 (Batch=1) | 8.713 ms | 11.696 ms | 20.409 → 11.696 ms | 74.49% | 20/20 |

* INT8 기준 중첩으로 시간을 약 42.7% 줄였으나, 여전히 전 계층이 메모리 병목이며 `Output` 계층 PE 활용률은 1.36%에 불과함.

### Phase 3: NPU vs PNM vs PIM 아키텍처 비교 (INT8, Batch=1)
| 아키텍처 | 지연시간 (ms) | PE 활용률 | 메모리 병목 계층 | DRAM 에너지 (mJ) | 총 에너지 (mJ) | EDP (mJ·ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| NPU (10T, 1xBW) | 11.696 | 74.49% | 20/20 | 127.72 | 144.27 | 1,687.40 |
| PNM (10T, 4xBW) | **8.853** | 98.41% | 2/20 | 51.09 | 66.22 | 586.29 |
| PIM (5T, 16xBW) | 17.444 | **99.89%** | **1/20** | **12.77** | **29.59** | **516.10** |

* **속도:** PNM이 가장 빠름(8.853 ms).
* **전력 및 효율:** PIM이 NPU 대비 총 에너지 약 4.88배, EDP 약 3.27배 개선.

### Phase 4: 설계 공간 탐색 (DSE) 및 파레토 최적점
* 탐색 범위: `TOPS ∈ {2, 5, 10, 20, 40}`, `BW_Mult ∈ {1, 2, 4, 8, 16}`
* 최적점: **`40T_16xBW`** (Latency `2.213 ms`, Energy `32.15 mJ`, EDP `71.15 mJ·ms`, PE Util `98.41%`)

## 3. 한계점 및 향후 과제
1. PNM·PIM의 대역폭 및 I/O 에너지 계수는 공개 연구 경향을 단순화한 가정치이며, 절대 성능이 아닌 상대적 트레이드오프 분석임.
2. DSE 모델에 실리콘 면적(Area), 발열, 제조 단가 제약이 미반영되어 최고 사양 점이 단일 파레토 해로 도출됨. 향후 면적·전력 예산(Constraint)을 추가한 고도화가 필요함.

## 4. 시각화 산출물
![Roofline Analysis](phase1_vdsr_full_roofline.png)
![Architecture Comparison](phase3_arch_comparison.png)
![DSE Pareto Frontier](phase4_dse_pareto.png)
