# Qwen4-35B-A3B와 기존 Qwen3.8: Thor 실측

측정일: 2026-12-07. 장비: NVIDIA Jetson AGX Thor Developer Kit.

환경 기록은 Linux `6.8.12-tegra` / ARM64, L4T R38.2.2, 드라이버 580.00이다. `nvpmodel`은 120W 프로필(mode 1), GPU power/control은 `on`, runtime 상태는 `active`였다. 이번 실험에서 클록·전력 설정을 바꾸지 않았다. 120W는 선택된 프로필 이름이며 측정 소비전력이 아니다. 권한 없는 `jetson_clocks` 조회가 실패했으므로 고정 클록 상태까지 확인했다고 주장하지 않는다. 실행 중 환경 기록.

기존 Qwen3.8-Flash-Next NVFP4/vLLM MTP3와 Qwen4-35B-A3B NVFP4/SGLang을 같은 Thor에서 순차 실행했다. 확인하려는 것은 두 가지다. 현재 쓰는 구성에서 Qwen4 구성으로 바꾸면 사용자가 기다리는 시간이 어떻게 달라지는가, 그리고 Qwen4 안에서 MTP나 DFlash2가 기본 디코딩보다 얼마나 빨라지는가.

**이번에 시험한 구성에서는 Qwen4 + DFlash2(block 8)가 고정 출력의 E2E 처리량과 짧은 코딩 과제 완료 시간에서 가장 빨랐다.** 기존 Qwen3.8 구성 대비 E2E 중앙값은 입력 512·4096·16384에서 각각 1.74배·1.19배·1.13배였다. 첫 토큰만 보면 512 입력에서는 Qwen4 off가 더 빨랐다. 구성별 재기동은 1~2회로 적고 편차도 있어, 모든 작업의 최적 설정이나 보장된 가속률로 확대하지 않는다.

총 7번의 서버 기동에서 고정 요청 105건(warmup 42건, 측정 63건)과 같은 코딩 세 과제를 7회 실행했다. 모든 run에서 코딩 3/3을 통과했고, 완료된 7개 run의 집계 오류는 0이다. 준비 단계 실패 두 건은 별도로 보존했다. 실험 후 기존 모델 서비스를 복구했다. [최종 집계](analysis-assets/20261207-qwen4/comparison.json), 복구 확인, [실험 계획](QWEN4-BENCHMARK-PLAN.md).

공유 파일은 [전체 실행 설정](analysis-assets/20261207-qwen4/settings.json), [검증 횟수·테스트·재기동 출력 대조](analysis-assets/20261207-qwen4/validation.json), 최종 상태로 나누었다. 설정 파일에는 이미지·revision·변형별 인자·환경·보호 상한이 있고, 비밀 값은 제외하고 로컬 경로는 자리표시자로 바꿨다. 아래 `runs/` 링크는 현재 장비에 보존한 상세 근거이며 Git ignore 대상이다.

**정확도 후속 평가:** 같은 날 HumanEval+ 전체164문항을 네 구성에서 실행했다. Plus 정답은 기존 Qwen3.8 MTP3가153/164, Qwen4 off144/164, MTP141/164, DFlash2가146/164였다. DFlash2는 답안 생성 시간이27.8% 짧았지만 기존 구성보다7문제 덜 맞췄다. 따라서 위 속도 우위를 정확도 유지나 기본 모델 교체 권고로 해석하지 않는다. 정확도 우선 선택은 기존 Qwen3.8이며, [정확도·시간 그래프와 재현 조건](QWEN4-ACCURACY-RESULTS.md)을 함께 참고한다.

## 비교 대상과 고정한 파일

| 항목 | 기존 Qwen3.8 기준 | Qwen4 후보 |
|---|---|---|
| 모델 | `nvidia/Qwen3.8-Flash-Next-FP4-Local` | `RadixArk/Qwen4-35B-A3B-NVFP4` |
| 모델 revision | `b9ce18a6887e18c089fdea8509a33e63429a3300` | `7d83fac3c8f038eebf69d6373e332853fb5001a7` |
| 이미지 참조 | `vllm/vllm-openai@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e` | `lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf` |
| 로컬 이미지 ID | `sha256:a0dfdeea1d42d4201c82d9bb44f2f4bb1ac2ef5aea196e9e0d1007a2834d2f70` | `sha256:562da78087e2b2cdd20e57c8129f716f312e404481d5f961564d5b9bbe3f93ec` |
| 기본 디코딩 설정 | MTP, `num_speculative_tokens=3` | off / NEXTN MTP / DFlash2 비교 |
| 컨텍스트 / 동시 요청 | 32768 / 1 | 32768 / 1 |
| KV / Mamba 상태 정밀도 | BF16 / BF16 | BF16 / BF16 |
| prefix cache | 비활성화 | radix cache 비활성화 |
| 서버 모델 이름 | `qwen` | `qwen` |
| 호스트 API | `http://127.0.0.1:18082/v1` | `http://127.0.0.1:18284/v1` |

DFlash2의 별도 초안 모델은 `RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`로 고정했고, 두 번의 서버 기동에서 실제 실행했다.

가중치의 파일 목록과 SHA 검증은 Qwen4 manifest, 검증 결과, DFlash2 manifest에 있다. 기존 bootstrap의 SHA256은 `1a22fc8adcc009daa79ea2fbcc89a563a8a54b397e6818db62081daafbf423cd`다. 모델 이름 `qwen`만으로 같은 가중치라고 판정하지 않는다.

## 설정을 이렇게 잡은 이유

Qwen4의 전체 실행 인자는 [공유용 settings.json](analysis-assets/20261207-qwen4/settings.json)에 있다. 로컬 candidate-config.json, 각 실행의 `launch.json`과 `server-identity.json`에는 실제 경로와 시작 식별자를 보존한다. 아래는 성능과 메모리에 직접 관련된 값이다.

| Qwen4 설정 | 값 | 목적 |
|---|---|---|
| attention, linear attention prefill/decode/verify, Mamba backend | `triton` | 이 Thor에서 검증하는 커널 경로 고정 |
| MoE runner / FP4 GEMM | `flashinfer_cutlass` / `flashinfer_cutlass` | NVFP4 실행 경로 고정 |
| QSA indexer / KV / Mamba SSM | `bfloat16` | 상태 정밀도 차이를 별도로 바꾸지 않음 |
| `mem-fraction-static` | `0.65` | 통합 메모리에 실행 여유 확보 |
| `max-total-tokens` / `max-mamba-cache-size` | `32768` / `4` | 이번 C1·32K 시험에 맞춰 예약 범위 제한 |
| `chunked-prefill-size` | `8192` | 긴 입력을 고정 크기로 나누어 처리 |
| CUDA graph | prefill `disabled`, decode `full`, decode 최대 batch `1` | C1 디코딩 경로 고정 |
| PLE embedding offload | `--no-ple-offload-embedding` | 후보 간 embedding 배치 방식 유지 |
| 캐시 보고 / 스트림 간격 | `--enable-cache-report`, `--stream-interval 1` | 캐시 증거와 응답 청크 계측 보존 |
| reasoning / tool parser | `qwen4` / `qwen4` | Qwen4의 채팅·도구 토큰 규약 사용 |
| 입력 유형 | `--disable-multimodal` | 이번 요청은 텍스트만 사용 |

컴파일 대상은 `CUTE_DSL_ARCH=sm_110a`, `TORCH_CUDA_ARCH_LIST=11.0a`, `FLASHINFER_CUDA_ARCH_LIST=11.0a`로 고정했다. 가중치를 준비한 후에는 `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`로 실행한다. 모델의 tokenizer/processor Python 파일은 import와 파일·네트워크·프로세스 부작용을 정적으로 검토한 뒤 `--trust-remote-code`로 로드했다. 별도 chat template를 덮어쓰지 않았다.

| Qwen4 변형 | 공통 설정에 더하는 인자 |
|---|---|
| off | 추측 디코딩 인자 없음 |
| MTP | `--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4` |
| DFlash2 | `--speculative-algorithm DFLASH --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification --speculative-draft-attention-backend triton`, 위 고정 초안 모델 경로·revision |

vLLM의 초안 토큰 3과 SGLang의 NEXTN steps 3/draft tokens 4는 서로 다른 엔진의 설정이다. 숫자 이름이 비슷하다는 이유로 같은 내부 연산이라고 보지 않는다. DFlash2 설정에는 NEXTN 전용 steps/draft-tokens 인자를 더하지 않는다.

모델 간 비교에는 다음 차이가 남아 있다.

- Qwen3.8과 Qwen4는 가중치·토크나이저·엔진·커널·그래프 경로가 함께 달라진다. 모델 간 차이를 SGLang이나 추측 디코딩 하나의 효과로 분해할 수 없다.
- 기준은 `--kv-cache-memory-bytes 8589934592`, 후보는 static fraction과 총 토큰 수로 메모리를 예약한다. 두 설정의 비율만 비교해서 메모리 효율을 판정하지 않는다.
- 기준의 `--language-model-only`와 후보의 `--disable-multimodal`은 같은 옵션이 아니다. 후보 체크포인트에는 vision tensor 333개, **893,142,496바이트(약 0.832GiB)**가 있고, 현재 실행 경로는 그 가중치를 제거하지 않는다. 텍스트 전용 요청이라도 후보 쪽에 이 적재 비용이 남는다. 이 수치는 safetensors header의 tensor 바이트 합이며 전체 GPU 작업 공간 측정값은 아니다.
- 입력은 각 서버의 tokenizer로 따로 준비하므로 계약상 모델 간 token ID의 동일성을 가정하지 않는다. 다만 **이번 첫 패스의 실제 기록**을 대조하니 네 구성 모두 같은 길이·index의 token 배열 15개가 정확히 일치했다. 준비 계약과 사후에 확인된 동일성은 구분하며, 이 결과를 다른 모델·문장에도 일반화하지 않는다.

## 무엇을 어떻게 쟀나

고정 길이 시험은 입력 512·4096·16384토큰, 출력 256토큰, 동시성 1이다. 각 길이에서 warmup 2회 뒤 측정 3회를 실행했다. seed는 `20261104`이며, 요청마다 정해진 salt를 넣은 합성 입력을 각 서버의 `/tokenize`로 토큰화한다. `/v1/completions`에 token ID를 보내고 `temperature=0`, `ignore_eos=true`로 출력 길이를 고정한다. 이 시험은 채팅의 thinking 설정을 비교하는 시험이 아니다.

salt는 길이마다 `qwen4-20261104-p{입력 길이}-{0..4}`로 달라지고, 구성 간에는 같은 salt 목록을 사용한다. 한 구성에서 같은 요청을 세 번 재생한 것이 아니므로 출력 결정성을 입증하는 시험도 아니다. raw completion의 EOS 무시는 reasoning 비활성화를 뜻하지 않는다. thinking off 요청과 reasoning 응답 검사는 채팅 준비 확인과 코딩 과제에 적용한다.

HTTP 200, 완결된 SSE, 서버 usage의 입력·출력 토큰 수, `finish_reason=length`를 검사한다. `cached_tokens=0`인 경우만 캐시 미사용 증거로 인정한다. cache usage 미보고를 0으로 바꾸지 않으며, 미보고·실패 결과는 속도 우열 판정에서 제외한다.

| 지표 | 정의와 해석 |
|---|---|
| TTFT | 요청 시작부터 첫 비어 있지 않은 생성 청크까지의 시간. 그림은 ms 단위다. |
| 응답 전체 시간 | 요청 시작부터 스트림 완료까지. 서버 로드·초기 컴파일·입력 토큰화 준비 시간은 이 값 밖에 있다. |
| E2E tok/s | 서버가 보고한 출력 토큰 수 ÷ 응답 전체 시간. 고정 시험에서는 `256 / elapsed_s`. |
| 스트림 decode 추정치 | `(출력 토큰 수−1) / (마지막 생성 청크 시각−첫 생성 청크 시각)`. 청크가 한 번뿐이면 결측이다. |
| 코딩 완료 시간 | 과제 도구 루프와 테스트 실행을 포함한 경과 시간. 출력 길이나 모델 요청 수가 달라질 수 있다. |

표와 그림의 E2E는 **각 요청의 `256 / elapsed_s`를 먼저 계산한 뒤 구한 중앙값**이다. 서버 기동이 여럿이면 아래 방식으로 기동별 중앙값을 다시 집계한다. 원시 summary의 `aggregate_e2e_tps = (3 × 256) / 세 요청의 elapsed_s 합`은 보조 통계량이며, 요청별 처리량 중앙값과 다른 값이다. 두 값을 같은 이름으로 섞지 않는다.

**스트림 decode 추정치는 GPU 커널 토큰 생성률이 아니다.** MTP와 DFlash2는 여러 토큰을 한 청크로 내보낼 수 있다. 첫 청크가 정확히 한 토큰이라는 가정도 보장되지 않는다. 네트워크·서버의 청크 묶음에 영향을 받으므로 TTFT·E2E와 함께 읽는다. TTFT에는 prefill뿐 아니라 서버 스케줄링, 첫 생성, 전송도 들어가므로 순수 prefill 처리량이라고 부르지 않는다.

요청 세 번은 한 서버 기동 안에서의 연속 표본이다. 독립 재기동 세 번이 아니다. `server_startup_id=<container ID>:<StartedAt>`로 같은 시작을 식별한다. 집계기는 같은 시작의 run 중앙값들을 먼저 중앙값으로 묶고, 시작별 값에 같은 가중치를 준다. 요청 원자료 전체를 합친 중앙값과는 다를 수 있다. 표본이 작은데 p95나 통계적 유의성을 제시하지 않는다. 집계기의 p95는 시작 관측 100개 미만에서 `null`이다.

첫 패스 네 구성의 저장된 산출물을 별도로 감사했다. warmup을 포함한 고정 요청 60건의 HTTP·토큰 수·finish·cache miss, 입력·출력 hash, SSE 재조합과 지표 계산을 검산했다. 코딩 요청 48건과 과제 12개는 thinking off, 실제 read/write/run_tests 실행, 최종 workspace hash와 공개·숨김 테스트 통과를 확인했다. 네 구성 모두 이 검사를 통과했다. 이후 세 번의 재기동도 고정 요청 검증과 코딩 과제를 통과한 뒤 최종 집계에 포함했다. 첫 패스 산출물 감사.

## 코딩 과제와 실행 상한

기존 R5에서 고정한 `stats-bugfix`, `korean-slug-feature`, `cart-multifile`의 세 로컬 과제를 재사용했다. 공개 테스트 12개와 숨김 테스트 15개를 검사한다. 과제 파일·정답 판정·도구 schema의 동일성은 fixture SHA256 `fdd3ee1cc244f25f00730ff907cfa1ae6837f96f54958e1bbc43469d34422516`과 각 run의 `coding-source.json`으로 확인한다.

도구는 허용된 파일을 읽고 쓰는 `read_file`, `write_file`과 공개 테스트를 실행하는 `run_tests`다. 모델이 생성한 Python은 별도 CPU 컨테이너에서 실행한다. 컨테이너는 network none, read-only rootfs, UID/GID 65534, capability 제거, no-new-privileges, CPU 1개, 메모리 256MiB, PID 64 제한을 사용한다. 이미지는 `sha256:df9f8524fe22ebab73129d3f29314933cdbd25595dacadb5b61eb58ad2e4a6a3`로 고정했다.

| 제한 | 값 |
|---|---|
| 과제당 모델 턴 / 출력 누적 | 최대 8턴 / 8192토큰 |
| 모델 응답당 출력 / 도구 호출 | 최대 2048토큰 / 4회 |
| 모델 응답 / 과제 시간 | 120초 / 600초 |
| 테스트 컨테이너 실행 / 수집 출력 | 20초 / 32KiB |
| 모델 응답 수집 | 128KiB |
| 코딩 문맥 예산 | 16384토큰, 별도 여유 512; 새 메시지 크기 추정과 이전 실제 usage 사용 |
| reasoning 요청 | `chat_template_kwargs.enable_thinking=false`; reasoning 응답 발생도 검사 |

코딩 호출은 `/v1/chat/completions`의 native tools를 사용한다. 이 하네스는 `stream=false`이므로 코딩의 전체 경과 시간을 고정 길이 스트림 decode 추정치와 합치지 않는다. 한 번 실행한 세 과제 결과로 SWE-bench·HumanEval 같은 공개 벤치 점수나 일반 코딩 능력의 우열을 주장하지 않는다. `execution_complete`와 `quality_passed`도 구분한다. 시험이 끝났어도 과제에 실패할 수 있다.

## 결과 표와 그림

아래는 기동별 요청 중앙값을 같은 가중치로 합친 결과다. MTP는 한 기동만 측정했으므로 재기동 범위를 제시하지 않는다. 모든 행이 입력·출력·종료·cache miss 조건을 통과했다.

| 구성 | 서버 기동 수 | 입력 토큰 | TTFT, ms | E2E, tok/s | 스트림 decode 추정, tok/s |
|---|---:|---:|---:|---:|---:|
| Qwen3.8 vLLM MTP3 | 2 | 512 | 515.95 | 51.00 | 56.34 |
| Qwen3.8 vLLM MTP3 | 2 | 4096 | 1502.46 | 43.68 | 58.33 |
| Qwen3.8 vLLM MTP3 | 2 | 16384 | 5497.31 | 28.06 | 68.54 |
| Qwen4 SGLang off | 2 | 512 | 169.69 | 34.59 | 35.26 |
| Qwen4 SGLang off | 2 | 4096 | 897.59 | 30.82 | 34.45 |
| Qwen4 SGLang off | 2 | 16384 | 3477.99 | 25.26 | 38.50 |
| Qwen4 SGLang MTP | 1 | 512 | 173.78 | 41.82 | 42.88 |
| Qwen4 SGLang MTP | 1 | 4096 | 909.29 | 37.20 | 42.69 |
| Qwen4 SGLang MTP | 1 | 16384 | 3636.17 | 26.88 | 43.30 |
| Qwen4 SGLang DFlash2 | 2 | 512 | 194.77 | 88.51 | 95.07 |
| Qwen4 SGLang DFlash2 | 2 | 4096 | 869.18 | 52.18 | 63.80 |
| Qwen4 SGLang DFlash2 | 2 | 16384 | 3468.93 | 31.79 | 55.95 |

![입력 길이별 TTFT, 스트림 decode 추정치, E2E 처리량](analysis-assets/20261207-qwen4/fixed.svg)

수염은 확인된 기동별 중앙값의 관측 최솟값–최댓값이며 신뢰구간이 아니다. 한 기동의 요청 세 번을 독립 재기동 세 번으로 세지 않았다. [고정 길이 그림 PNG](analysis-assets/20261207-qwen4/fixed.png).

| 입력 토큰 | DFlash2 / 기존 Qwen3.8 E2E | DFlash2 / Qwen4 off E2E |
|---:|---:|---:|
| 512 | 1.735배 | 2.559배 |
| 4096 | 1.195배 | 1.693배 |
| 16384 | 1.133배 | 1.258배 |

이 비율은 표의 반올림 전 중앙값끼리 나눈 관측값이다. 특히 입력 4096의 E2E 기동별 범위는 기존 Qwen3.8이 **38.69–48.67 tok/s**, DFlash2가 **48.40–55.95 tok/s**로 일부 겹친다. n=2에서 중앙값이 높다는 사실을 항상 더 빠르다는 보장으로 바꾸지 않는다. Qwen4 off와 비교한 비율도 off의 느린 첫 기동만 분모로 삼지 않고 두 기동을 함께 사용했다.

**전체 응답이 빨라졌다고 decode도 빨라진 것은 아니다.** 입력 16384에서 DFlash2의 스트림 decode 추정치는 55.95 tok/s로 기존 구성의 68.54 tok/s보다 낮았다. 반면 TTFT는 5.497초에서 3.469초로 짧았고 E2E는 28.06에서 31.79 tok/s로 높았다. 이 차이는 TTFT와 전체 응답시간을 함께 봐야 하는 이유다. 여기서도 decode 값은 청크 기반 추정치이며 커널의 토큰별 실행 시간을 직접 측정한 값은 아니다.

| 구성 | 과제 묶음 실행 수 | 각 실행의 성공 과제 | 첫 실행 / 두 번째 실행 시간, 초 | 관측 시간 범위, 초 |
|---|---:|---|---|---|
| Qwen3.8 vLLM MTP3 | 2 | 각각 3/3 | 38.927 / 38.521 | 38.521–38.927 |
| Qwen4 SGLang off | 2 | 각각 3/3 | 65.825 / 56.506 | 56.506–65.825 |
| Qwen4 SGLang MTP | 1 | 3/3 | 40.159 / 실행 없음 | 한 번 측정 |
| Qwen4 SGLang DFlash2 | 2 | 각각 3/3 | 29.612 / 28.172 | 28.172–29.612 |

off의 첫 완료 실행은 `r1c`다. 총 21건은 **같은 세 과제를 일곱 번 실행한 횟수**이며 서로 다른 21개 문제의 품질 점수가 아니다. 모든 run의 모델 요청 수는 12회였지만 생성 길이와 도구 대화는 달랐다. 각 과제 묶음의 시간을 그대로 제시하며 세 과제를 독립적인 성능 표본이나 일반 품질의 증거로 합치지 않는다.

![실행별 로컬 코딩 과제 완료 시간과 성공 과제 수](analysis-assets/20261207-qwen4/coding.svg)

코딩 막대 하나는 한 번의 과제 묶음 실행이다. [코딩 그림 PNG](analysis-assets/20261207-qwen4/coding.png), [집계 JSON과 원자료 hash](analysis-assets/20261207-qwen4/comparison.json). JSON은 집계 방법과 오류 목록을 포함하며 공개 그래프에 원문 응답을 넣지 않았다.

### off 재기동에서 확인된 변동

`qwen4-off-r1c`와 `qwen4-off-r2`는 서버 인자가 같고, 같은 길이·sample index로 짝지은 측정 요청 9개의 생성 요청 본문과 입력 token hash도 모두 같았다. temperature 0과 seed도 같았지만 출력 hash가 일치한 쌍은 **0/9**였다. 앞서 설명한 서로 다른 세 입력을 한 서버에서 비교한 것이 아니라, 같은 입력을 두 서버 기동 사이에서 짝지어 비교한 결과다. 두 기동 모두 짧은 응답 준비 검사와 코딩 세 과제는 통과했다.

두 번째 기동의 요청별 E2E 중앙값은 첫 기동보다 입력 512에서 약 25.8%, 4096에서 24.1%, 16384에서 1.4% 높았다. 짧은 두 입력의 스트림 decode 추정치 차이는 약 26%였다. 같은 off 설정에서도 이 정도 차이가 있었으므로 빠른 기동 하나만 골라 다른 구성의 가속률을 계산하지 않았다. 위 그림에는 두 기동을 함께 넣고 관측 범위를 표시했다.

이후 같은 방식으로 비교한 DFlash2 두 기동도 출력 hash 일치가 0/9였고, 기존 Qwen3.8 두 기동은 3/9였다. 세 구성 모두 각 기동의 로컬 코딩 3/3을 통과했지만, 이 사실이 출력의 완전한 동등성이나 커널 정확성을 보장하지 않는다. 출력 차이를 DFlash2 또는 TileLang 경고 하나의 원인으로 단정하지 않는다. [재기동 출력 대조 요약](analysis-assets/20261207-qwen4/validation.json).

디코딩 구간에서 대조한 tegrastats 표본 90개는 두 기동 모두 가장 바쁜 CPU 코어가 2601MHz였다. 이 자료로 CPU 저클록을 원인이라고 단정할 수 없다. 해당 로그에는 GPU·EMC 주파수 필드가 없어 GPU DVFS는 확인할 수 없었다. 출력 차이·성능 차이·TileLang 정적 경고의 인과는 아직 밝혀지지 않았다. 이는 커널 정확성을 입증하거나 경고를 무해하다고 판정한 결과가 아니다.

준비 상태에는 관측 가능한 차이가 있었다. 같은 FlashInfer cache ID를 사용했지만 첫 기동의 autotune은 약 78초, 두 번째는 약 2초였다. 준비 비용은 고정 길이 요청의 계측 구간 밖이다. 첫 기동 직후 tactic cache 스냅샷이 없어 두 기동에서 실제 선택한 커널이 같았는지 확정할 수 없고, steady decode의 약 26% 차이를 autotune의 효과로 돌릴 수도 없다. 두 번째 로그에 정적 경고가 없었던 것도 JIT·캐시 경로 변화로 생길 수 있어 해결 증거로 사용하지 않는다. off 재기동 대조 기록.

## 준비 과정에서 실패한 것

| 실행 | 실패한 단계 | 원인과 조치 | 성능 표본 여부 |
|---|---|---|---|
| `qwen4-off-r1` | 컨테이너 실행 전 캐시 디렉터리 생성 | 기존 `qwen-data/cache/qwen4`에 쓰기 권한이 없어 실패. 전용 `qwen-data/qwen4-cache`로 경로 변경. | 아님 |
| `qwen4-off-r1b` | 서버 인자 검증 | 고정 SGLang의 `--language-model-only` 허용 목록에 `Qwen4ExpForConditionalGeneration`이 없어 거부. stock 구현을 패치하지 않고 `--disable-multimodal`로 변경. | 아님 |
| `qwen4-off-r1c` | 위 두 문제를 반영한 재실행 | 서버 준비, 고정 길이 측정과 로컬 코딩 과제 실행 완료. | 최종 집계 포함 |

이 두 준비 실패를 모델 추론 속도나 코딩 실패율에 섞지 않았다. 원인은 r1 실패 기록, r1b 실패 기록과 각 `server/server.log`에 남아 있다. 최종 집계에 포함한 기준 2회·off 2회·MTP 1회·DFlash2 2회는 모두 유효성 검사를 통과했다.

준비 상태 확인에는 별도의 시간 제한 문제도 있었다. 고정 SGLang의 `/health` 경로가 약 1초를 기다리는데 기존 실행기의 읽기 제한도 1초여서 정상 응답과 시간 제한이 경쟁할 수 있었다. 로컬 후보 드라이버에만 connect 1초·read 10초·poll 1초를 적용하고 전체 시작 deadline, 프로세스 종료 검사와 메모리 보호는 유지했다. 공유 런타임이나 모델 연산은 바꾸지 않았다. CPU fake-client 테스트 9개와 해당 클래스 coverage 100%로 확인했다. readiness 검증, 경고·준비 상태 조사.

## 메모리·디스크와 종료 처리

후보 시작 전 원본 모델 서버가 정지됐는지 검사하고, MemAvailable 96GiB 이상을 요구했다. 시작과 실행 중에는 가용 메모리 8GiB 하한을 적용한다. 벤치 실행기는 1초마다 메모리를 확인하며, 고정 요청당 600초·run당 4시간 상한을 둔다. 후보 준비 대기는 1800초, 서버 종료 대기는 60초다. 새 Xid·NV_ERR_NO_MEMORY·OOM 여부는 서버 상태와 함께 확인한다. MemAvailable만으로 GPU 드라이버의 할당 성공을 보장하지 않는다.

첫 기준 run의 최소 MemAvailable은 15.61GiB, Qwen4 off 첫 완료 run은 57.14GiB였다. 이는 CPU·GPU가 공유하는 호스트 전체의 가용 메모리 관측값이다. 가중치 크기나 전용 GPU 메모리 사용량이 아니며, 다른 예약량·파일 캐시·주변 프로세스 상태를 포함한다. 이 차이만으로 모델 구조 하나의 메모리 절감 효과를 계산하지 않는다.

API 인증은 비밀 파일에서 읽어 요청 헤더로만 전달한다. loopback의 정해진 origin만 허용하고 환경 프록시·자동 재시도를 사용하지 않는다. 산출물에서 인증 값을 지우며, 집계 `comparison.json`에는 원문 코드·응답·서버 argv를 복사하지 않는다. 재현에 필요한 인자는 별도의 `settings.json`에 비밀 제거·경로 치환 후 보존했다. 요청 취소와 서버의 실제 종료는 별개이므로 실행 소유자가 서버 종료·idle·메모리 반환을 확인한다.

처음 확보된 디스크 약 44GiB로는 Qwen4 파일 약 43.70GiB와 새 이미지를 함께 준비할 수 없었다. 원격 digest와 미사용 상태를 확인한 Docker 이미지 캐시 세 개만 제거해 준비 공간을 확보했다. 기존 가중치, 코딩 sandbox 이미지, 실행 중인 서비스 이미지는 보존했다. 삭제한 캐시의 복구 주소는 정리 manifest에 있다. 이 디스크 준비 문제를 공개 코딩 벤치의 필수 저장 공간 측정으로 해석하지 않는다.

## 같은 장비에서 다시 실행하기

아래 명령은 가중치·인증 파일·고정 R5 하네스·실행 드라이버가 준비된 **현재 로컬 작업 공간**을 기준으로 한다. `runs/`와 모델 데이터는 Git ignore 대상이므로 저장소를 새로 clone한 것만으로 이 상태가 만들어지지는 않는다. 이 장비의 시스템 Python에는 `httpx`가 없으므로 저장소의 `nix develop` 환경에서 실행한다. flake가 HTTPX·pytest·matplotlib를 함께 제공한다.

먼저 실제 작업과 모델 요청이 없는지 확인하고 원본 서비스 정지·복구 절차를 준비한다. 후보 드라이버는 원본 서비스를 자동으로 정지하지 않으며, 실행 중인 원본이 있으면 거부한다. run 이름은 이미 있는 디렉터리와 겹치지 않게 지정한다.

```bash
cd /home/benchmark/workspace/qwen3.8-vs-glm5.3
nix develop --command python runs/qwen4-20261207/serve_and_bench.py \
  --variant off --run-name qwen4-off-repeat01 --mode all
```

`--variant mtp` 또는 `--variant dflash2`와 새 run 이름으로 다른 변형을 실행한다. 드라이버는 고정 설정으로 후보 서버를 하나 띄우고, 짧은 준비 요청 뒤 벤치를 실행하고 종료한다. `--mode fixed`는 고정 길이만, `--mode coding`은 코딩 과제만 실행한다. 별도로 이미 실행 중인 서버를 측정할 때는 아래 진입점을 사용한다. 인증 변수에는 비밀 값이 아닌 **기존 비밀 파일 경로**를 넣는다.

```bash
QWEN_BENCH_KEY_FILE="$PWD/qwen-data/private-qwen4-20261207/api-key"
nix develop --command python -m thorbench.qwen4_bench \
  --url http://127.0.0.1:18284 --model qwen \
  --key-file "$QWEN_BENCH_KEY_FILE" \
  --variant qwen4-sglang-nvfp4-off \
  --mode all --out runs/qwen4-20261207/qwen4-off-existing01
```

직접 실행한 경우에는 해당 컨테이너를 inspect해서 모델 revision·이미지 ID·`StartedAt`을 담은 `server-identity.json`도 같은 run 디렉터리에 보존해야 한다. 같은 서버에서 다시 측정하면서 새로운 시작 ID를 만들면 안 된다. 종료 후 재기동한 경우에는 새 컨테이너/시작 시각으로 구분한다.

측정을 다시 하지 않고 최종 일곱 run을 재집계하는 명령은 다음과 같다. 출력 디렉터리는 새로 만들어야 하며 기존 결과를 덮어쓰지 않는다.

```bash
nix develop --command python -m thorbench.qwen4_report \
  --runs runs/qwen4-20261207/baseline-r1 \
         runs/qwen4-20261207/baseline-r2 \
         runs/qwen4-20261207/qwen4-off-r1c/bench \
         runs/qwen4-20261207/qwen4-off-r2/bench \
         runs/qwen4-20261207/qwen4-mtp-r1/bench \
         runs/qwen4-20261207/qwen4-dflash2-r1/bench \
         runs/qwen4-20261207/qwen4-dflash2-r2/bench \
  --out runs/qwen4-20261207/report-repeat01
```

보고 모듈은 `summary.json`과 같은 디렉터리의 `server-identity.json`을 읽는다. 후보 드라이버의 바깥 디렉터리 대신 `bench/`를 전달한다. 서버 식별 파일이 없으면 결과를 표시하되 속도 우열 판단에서는 제외한다. 구현은 [벤치 실행기](../thorbench/qwen4_bench.py), [집계기](../thorbench/qwen4_report.py), [집계 테스트](../tests/test_qwen4_report.py)를 참고한다.

새 벤치 실행기 40개와 집계기 33개, 총 **73개 테스트가 통과했고 합산 coverage는 94.07%**다. 아래 검사는 모형 HTTP 응답과 임시 파일을 사용하며 실제 모델이나 GPU 서버를 호출하지 않는다. 별도의 로컬 readiness 드라이버 9개 테스트도 통과했고 해당 클래스 coverage는 100%다. [검증 결과 요약](analysis-assets/20261207-qwen4/validation.json).

```bash
nix develop --command python -m pytest \
  tests/test_qwen4_bench.py tests/test_qwen4_report.py \
  --cov=thorbench.qwen4_bench --cov=thorbench.qwen4_report \
  --cov-report=term-missing --cov-fail-under=80
```

## 로컬 코딩 에이전트 연결 범위

이번에 실제 연결한 경로는 고정 코딩 하네스 → OpenAI 호환 Chat Completions → 로컬 모델 서버다. 재현하려면 위 후보 드라이버에 `--mode coding`을 사용한다. 서버는 `qwen` 모델 이름, C1·32K, API 키 인증, `qwen4` tool parser를 사용한다. 클라이언트는 `http://127.0.0.1:18284/v1`, `chat_template_kwargs.enable_thinking=false`, 응답 최대 2048토큰, 제한된 세 도구를 사용한다.

기존 `codex-local.sh`와 `claude-local.sh`는 18080의 llama.cpp 및 `/props` 검사, Responses 또는 Anthropic Messages API에 맞춰져 있다. 이번 SGLang 설정에 그대로 연결되는 것으로 안내하지 않는다. 먼저 실제 클라이언트가 요구하는 API와 인증·도구 호환을 확인해야 하며, 이번 Chat Completions 코딩 결과만으로 그 호환성을 대신하지 않는다. [기존 CLI 연결 기록](https://github.com/1eedaegon/qwen3.8-vs-glm5.3/blob/b0a7e9c1782e8311910848a28fa342b4667fb556/docs/LOCAL-CLIENTS.md).

## 최종 선택과 원본 복구 확인

이번 연구에서 다음 비교의 우선 후보는 **위 pinned Qwen4 NVFP4 + SGLang + DFlash2 block 8**이다. 공통 설정은 C1·32K, BF16 상태, Triton attention/linear attention, FlashInfer CUTLASS, radix cache off를 유지한다. 고정 출력의 세 길이에서 E2E 중앙값이 가장 높았고, 두 번의 짧은 코딩 과제 묶음도 모두 통과하면서 가장 짧게 끝났다.

실험 종료 후 **기존 Qwen3.8 vLLM MTP3 서비스를 복구했다.** 원본 컨테이너·이미지·bootstrap·모델 revision과 MTP3·32K·C1을 확인했고, 인증된 모델 조회와 healthy 상태를 확인했다. 실행·대기 요청은 모두 0이며 후보 포트는 닫혔다. 벤치 소유 모델·코딩 컨테이너는 남아 있지 않다. 새 GPU/커널 오류는 발견되지 않았고 boot ID도 바뀌지 않았다. 복구 절차 기록, 최종 상태.
