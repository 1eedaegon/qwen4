# Qwen4 연구 기록

2026년 12월 7일 Jetson AGX Thor 한 대에서 측정한 결과를 기준으로 한다. 이 저장소에서 새로 GPU 벤치를 돌린 기록은 아직 없다.

## 실험을 이어갈 때

Qwen4-35B-A3B NVFP4와 SGLang에 DFlash2 block 8을 적용한 구성을 우선 비교한다. 초안을 끈 Qwen4를 같은 모델의 기준으로 삼고, Qwen3.8 vLLM MTP3는 기존 작업의 속도와 정답률을 비교할 때 사용한다.

- [모델과 실행 인자](docs/analysis-assets/20261207-qwen4/settings.json)에 가중치 revision, 이미지 digest, 초안 설정과 서버별 인자를 기록했다. 중괄호로 표시한 경로는 실행 환경에 맞게 채운다.
- 서버 컨텍스트는 32,768토큰, 동시 요청은 1개다. KV와 Mamba 상태는 BF16이며 prefix 및 radix 캐시는 껐다. 텍스트 요청만 측정했다.
- 입력은 512, 4,096, 16,384토큰이다. 입력 길이마다 워밍업 2회와 측정 3회를 진행했고 출력은 256토큰으로 고정했다. 32K 전체를 채운 요청이나 동시 요청 성능은 아직 확인하지 않았다.
- Qwen4 MTP는 1회, 나머지 구성은 각각 2회 기동했다. 기동별 중앙값을 같은 비중으로 집계했다. 총 7회 기동에서 워밍업 42건과 측정 63건을 얻었다.

## 다음 실험에서 확인할 점

1. MTP를 다시 기동해서 다른 구성과 반복 횟수를 맞춘다. 각 기동의 서버 설정과 입력 토큰 해시, 첫 토큰 지연, 응답 전체 시간, 출력 해시를 함께 남긴다.
2. 16,384토큰 입력에서 DFlash2의 첫 토큰 지연은 3.47초, Qwen3.8은 5.50초였다. 스트림에서 추정한 생성 속도는 각각 55.95와 68.54 tok/s였다. 긴 입력에서는 첫 토큰이 빨리 나온 효과와 생성 구간의 속도를 구분한다.
3. 같은 입력과 seed로 재기동했을 때 Qwen4 off와 DFlash2는 각각 9쌍 중 출력 해시가 일치한 쌍이 없었다. Qwen3.8은 3쌍이 일치했다. QSA 관련 정적 경고와 출력 차이 사이의 인과관계는 확인하지 못했다.
4. HumanEval+ 재평가에서는 Python 3.11 채점 환경과 데이터 해시를 먼저 확인한다. 공식 정답 164개가 모두 통과해야 한다. Python 3.12에서 관찰한 32번 문제의 수치 차이와 처리 과정은 [채점 기록](docs/QWEN4-ACCURACY-RESULTS.md)에 있다.

## 자료 위치

| 자료 | 경로 |
|---|---|
| 성능 집계와 검증 | [comparison.json](docs/analysis-assets/20261207-qwen4/comparison.json), [validation.json](docs/analysis-assets/20261207-qwen4/validation.json) |
| 문제별 채점 결과와 검증 | [summary.json](docs/analysis-assets/20261207-qwen4-accuracy/summary.json), [validation.json](docs/analysis-assets/20261207-qwen4-accuracy/validation.json) |
| 측정과 보고서 | [qwen4_bench.py](thorbench/qwen4_bench.py), [qwen4_report.py](thorbench/qwen4_report.py) |
| 답안 생성과 채점 | [accuracy_generate.py](thorbench/accuracy_generate.py), [public_code_eval.py](thorbench/public_code_eval.py), [accuracy_report.py](thorbench/accuracy_report.py) |
| 고정 코딩 과제 | [Round 5 하네스](runs/round5-20261108-independent/coding-agent/coding_agent) |

기존 문서의 `runs/qwen4-20261207`과 `runs/qwen4-accuracy-20261207`은 원래 장비의 로컬 기록 경로다. 새 측정에는 새 출력 디렉터리를 사용한다. 원본 실행 기록은 저장소에 넣지 않고, 공유할 집계 결과만 검토한 뒤 `docs/analysis-assets/`에 추가한다.
