# Qwen3.8·Qwen4 공개 코딩 정확도 비교

측정일: 2026-12-07. 장비: NVIDIA Jetson AGX Thor Developer Kit.

[앞선 속도 실험](QWEN4-BENCHMARK-RESULTS.md)에서는 Qwen4 DFlash2가 시험한 구성 중 고정 출력의 E2E 처리량과 짧은 로컬 코딩 과제 완료 시간에서 가장 빨랐다. 이번에는 같은 서버 설정으로 공개 문제 164개를 풀고, 실제 실행 테스트를 통과한 문제 수와 답변 생성 시간을 함께 비교한다. 빠른 설정이 같은 문제도 잘 푸는지 확인하기 위한 후속 평가다.

**이번 조건에서 정확도를 우선하면 기존 Qwen3.8 MTP3를 유지하는 쪽이 맞다.** HumanEval+ 전체 점수는 Qwen3.8이 153/164(93.29%), Qwen4 DFlash2가 146/164(89.02%)였다. DFlash2의 생성 요청 시간 합은 27.79% 짧았지만 7문제, 4.27%p를 덜 맞혔다. 정확도를 유지하는 대체 설정이라고 권할 근거는 없다.

네 구성에서 문제당 한 번씩 총 656개 답안을 생성하고 같은 CPU 환경에서 채점했다. 생성·평가 기록은 모두 완결됐으며 공식 정답 사전 검증도 base·Plus 각각 164/164를 통과했다. [공개 집계와 문제별 판정](analysis-assets/20261207-qwen4-accuracy/summary.json), [평가 계획](QWEN4-ACCURACY-PLAN.md). 모델별 점수는 아래 고정된 프롬프트·thinking off·2048토큰 조건의 관측 결과다.

## 실제 결과

| 구성 | Base pass@1 | Plus pass@1 | 생성 요청 시간 합 | 출력 토큰 |
|---|---:|---:|---:|---:|
| Qwen3.8 MTP3 | 158/164 · 96.34% | **153/164 · 93.29%** | 655.756초 | 43,712 |
| Qwen4 off | 151/164 · 92.07% | 144/164 · 87.80% | 1,538.175초 | 59,586 |
| Qwen4 MTP | 151/164 · 92.07% | 141/164 · 85.98% | 956.588초 | 58,505 |
| Qwen4 DFlash2 | 154/164 · 93.90% | 146/164 · 89.02% | **473.536초** | 56,231 |

![전체 164문제의 구성별 Base·Plus 정확도](analysis-assets/20261207-qwen4-accuracy/scores.svg)

Qwen4 내부에서는 DFlash2가 이번 관측의 정확도와 생성 시간 양쪽에서 가장 좋았다. off보다 Plus를 2문제 더 맞혔고, 요청 시간 합은 off의 약 30.8%, MTP의 약 49.5%였다. 다만 구성별로 한 번 생성한 결과이므로, 항상 우월한 설정이나 알고리즘 자체의 정확도 향상으로 일반화하지 않는다.

DFlash2는 기준 Qwen3.8보다 출력 토큰이 약 28.6% 많으면서 요청 시간은 짧았다. 그래도 서로 다른 답안을 생성한 결과이며 prefill·생성·스트림 전송이 함께 들어간 시간이므로, 이 비율을 순수 디코딩 가속률이라고 부르지 않는다. 앞선 고정 길이 속도 시험은 [별도 결과](QWEN4-BENCHMARK-RESULTS.md)로 보존한다.

![164개 요청의 생성 시간 합과 출력 토큰 수](analysis-assets/20261207-qwen4-accuracy/generation.svg)

총점만 보면 놓치는 변화도 있다. 아래는 **Plus 전체 164문제**에서 같은 문제의 판정이 어떻게 달라졌는지 센 것이다. 후보만 통과한 수에서 기준만 통과한 수를 빼면 총점 차이가 된다.

| 비교 | 후보만 통과 | 기준만 통과 | 순변화 |
|---|---:|---:|---:|
| Qwen4 MTP ↔ Qwen4 off | 2 | 5 | −3문제 |
| Qwen4 DFlash2 ↔ Qwen4 off | 4 | 2 | +2문제 |
| Qwen4 DFlash2 ↔ Qwen3.8 MTP3 | 3 | 10 | −7문제 |

off 대비 DFlash2만 통과한 문제는 `HumanEval/69, 75, 93, 103`, off만 통과한 문제는 `101, 134`였다. MTP는 off와 Base 총점이 151개로 같았지만 서로 다른 2문제씩을 맞혔고, Plus에서는 2개를 얻고 5개를 잃었다. 따라서 “속도 옵션만 바꿨으니 같은 답을 낸다”거나 “전체 정답수가 같으니 품질도 같다”고 해석할 수 없다. [공개 paired 판정](analysis-assets/20261207-qwen4-accuracy/summary.json), 기준 모델까지 포함한 원자료 대조.

![Qwen4 off 대비 MTP·DFlash2의 문제별 통과 변화](analysis-assets/20261207-qwen4-accuracy/paired.svg)

빈 응답과 reasoning 누출은 네 구성 모두 0건이었다. 2048토큰에서 잘린 답은 기준의 `HumanEval/129`, off의 `132`, MTP의 `113`에 각각 1건 있었고 모두 base·Plus를 통과하지 못했다. DFlash2에는 잘림이 없었다. 잘림만이 실패의 원인이라고 단정하거나 출력 예산을 바꾸어 처음 점수를 덮어쓰지는 않았다.

`HumanEval/32`는 네 구성 모두 base 통과·Plus 실패였다. 이를 제외한 보조 진단은 기준 153/163(93.87%), off 144/163(88.34%), MTP 141/163(86.50%), DFlash2 146/163(89.57%)로 순위가 같다. 위 표의 주 점수는 문제를 제외하지 않은 공식 164문제 기준이다.

656개 원문 SSE의 HTTP 상태·종료 표시·usage·토큰 상한·hash·캐시 보고를 독립 대조했다. 캐시 사용 토큰은 모두 0이었고, 원문 답안과 채점 입력·worker 결과·집계 점수가 일치했다. 생성기·채점기·집계기 테스트는 **114개 통과, 합산 coverage 95.48%**다. [공개 검증 기록과 코드·그림 해시](analysis-assets/20261207-qwen4-accuracy/validation.json), 실제 결과 감사. 이는 측정·집계 코드의 검증이며 모델 정답률이나 테스트 오라클의 완전성을 뜻하지 않는다.

## 비교 대상

모델·이미지·서버 인자는 앞선 속도 시험에서 사용한 것을 그대로 가져왔다. 새 모델 가중치는 받지 않았다. 모델의 외부 API 이름은 모두 `qwen`이지만 실제 체크포인트는 아래 revision으로 구분한다.

| 구성 | 가중치 | 디코딩 설정 |
|---|---|---|
| Qwen3.8 기준 | `nvidia/Qwen3.8-Flash-Next-FP4-Local` | 기존 vLLM MTP, 초안 토큰 3 |
| Qwen4 off | `RadixArk/Qwen4-35B-A3B-NVFP4` | 추측 디코딩 없음 |
| Qwen4 MTP | 위 Qwen4와 같음 | SGLang NEXTN, steps 3 / top-k 1 / draft tokens 4 |
| Qwen4 DFlash2 | 위 Qwen4와 같음 | DFlash2 block 8, draft KV BF16, block verification |

고정 revision은 다음과 같다.

| 파일 묶음 | revision |
|---|---|
| Qwen3.8 기준 모델 | `b9ce18a6887e18c089fdea8509a33e63429a3300` |
| Qwen4 대상 모델 | `7d83fac3c8f038eebf69d6373e332853fb5001a7` |
| `RadixArk/Qwen4-35B-A3B-Dflash2` 초안 모델 | `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` |
| EvalPlus 평가 코드 | `26d6d00bb1fd0fa37f39c99d5290da67891d1c5e` |

모델 서버 이미지는 기준이 `vllm/vllm-openai@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e`, Qwen4 세 구성이 `lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf`다. 기준 bootstrap과 후보의 전체 인자·환경은 [공유된 속도 실험 설정](analysis-assets/20261207-qwen4/settings.json)에 있다. 후보 드라이버는 off·MTP·DFlash2 각각의 이전 `server-identity.json`에 기록된 인자를 읽어 실행한다.

모두 컨텍스트 32768, 동시 요청 1, KV·Mamba 상태 BF16이며 prefix/radix cache를 비활성화한다. Qwen4는 Triton attention·Mamba 경로, FlashInfer CUTLASS MoE·FP4 GEMM, static memory fraction 0.65를 유지한다. vLLM의 초안 토큰 3과 SGLang NEXTN의 steps 3은 서로 다른 엔진의 옵션이므로 같은 연산량으로 간주하지 않는다.

## 문제와 요청 형식

데이터는 [HumanEval+ v0.1.10 공식 배포본](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10) 전체다. 문제는 164개, base 입력은 1,570개, 추가 Plus 입력은 122,683개로 총 124,253개다. 이것은 입력 사례 수이며 서로 독립적인 정확도 표본 124,253개라는 뜻은 아니다. 점수의 분모는 문제 164개다.

원본 JSONL의 SHA256은 `42526ec0e7d5f3ee0b06d6ced98f8c8bae3d76519151bfb3d36f79010645bd7f`다. 생성기는 이 해시와 `HumanEval/0`부터 `HumanEval/163`까지의 중복 없는 목록을 확인한다. 데이터와 EvalPlus의 라이선스는 upstream에서 Apache-2.0으로 선언하며, 원본 라이선스·다운로드 주소·파일별 해시는 로컬 vendor manifest에 보존했다.

각 문제에서 모델에 전달하는 것은 `prompt`뿐이다. 정답 구현, 테스트 입력·출력, 추가 contract는 보내지 않는다. [고정 EvalPlus의 공식 채팅 지시문](https://github.com/evalplus/evalplus/blob/26d6d00bb1fd0fa37f39c99d5290da67891d1c5e/evalplus/codegen.py#L222)을 사용한다.

```text
Please provide a self-contained Python script that solves the following problem in a markdown code block:
```

그 뒤에 `prompt.strip()`을 Python 코드 블록으로 붙여 user 메시지 하나를 만든다. 별도 system 메시지는 없다. 서버의 native chat template를 사용하며, 다른 모델의 template를 덮어쓰지 않는다. 네 구성에는 같은 문제 문자열과 생성 옵션을 전달하지만 서버 내부의 토큰화·채팅 제어 토큰까지 동일하다고 가정하지 않는다.

| 생성 조건 | 값 |
|---|---|
| 요청 API | loopback `/v1/chat/completions`, SSE |
| 문제별 생성 횟수 / 동시성 | 1회 / 1 |
| temperature / seed | `0` / `20261104` |
| thinking 요청 | `chat_template_kwargs.enable_thinking=false` |
| 최대 출력 | 2048토큰 |
| EOS | 정상 종료 허용; 고정 길이 시험의 `ignore_eos`를 사용하지 않음 |
| 요청 순서 | `HumanEval/0`부터 `HumanEval/163` |
| 재시도 | 없음; 정답·테스트 피드백을 보고 다시 풀지 않음 |

`top_p`는 별도로 보내지 않는다. 이는 모든 옵션을 공식 OpenAI provider와 똑같이 복제했다는 주장이 아니라, 공식 지시문과 정규화를 가져와 위 요청 계약을 고정했다는 뜻이다. 원문 응답·SSE·토큰 usage·종료 이유를 기록하고, 빈 답변·2048토큰에 걸린 답변·reasoning 출력도 숨기지 않는다. 토큰 usage나 스트림 계약이 깨진 요청은 인프라 오류로 구분하며, 남은 문제를 생략한 채 164문제 점수로 게시하지 않는다.

답변은 완성된 Python 코드로 취급한다. 원문 assistant content에 문제 prompt를 다시 붙이지 않고, CPU 컨테이너 안에서 공식 `sanitize(solution, entrypoint=...)`를 적용한다. 이 과정은 모델 답안을 사람이 수정하거나 정답 구현으로 바꾸는 단계가 아니다.

## 점수와 시간의 뜻

Base pass@1은 EvalPlus에 포함된 base 테스트를 모두 통과한 문제 수를 164로 나눈 값이다. Plus pass@1은 같은 답안이 base와 추가 Plus 테스트를 모두 통과한 문제 수를 164로 나눈 값이다. 한 문제에서 일부 입력만 맞았다고 부분 점수를 주지 않는다. 출력 문자열이나 코드 hash가 같은지는 정답률의 대용으로 사용하지 않는다.

공식 `untrusted_check`의 `fast_check=True`를 사용하므로 실패한 테스트 묶음은 첫 실패에서 멈춘다. 위124,253개는 데이터에 들어 있는 입력 수이며 모든 모델이 그 수만큼의 입력을 끝까지 실행했다는 뜻은 아니다.

Qwen4 off와 MTP·DFlash2는 같은 문제별로 대조한다. 가속 구성만 맞춘 문제, off만 맞춘 문제, 둘 다 맞춘 문제, 둘 다 틀린 문제를 분리한다. 총점이 같아도 맞춘 문제가 같다는 뜻은 아니다. 각 문제에 답안이 하나뿐이므로 seed 반복이나 서버 재기동에 따른 정확도 분산까지 측정한 결과는 아니다.

생성 시간은 **164개 HTTP 요청의 `elapsed_s` 합**이다. 각 요청의 prefill·생성·스트림 완료를 포함하고, 서버 시작·모델 적재·별도 준비 요청·CPU 채점 시간은 제외한다. 파일 저장과 요청 사이의 간격까지 포함한 캠페인 전체 경과 시간과도 다르다. 응답 길이는 모델마다 달라질 수 있으므로 총 생성 시간이 짧다는 이유만으로 디코딩 속도가 빨라졌다고 판단하지 않는다. 출력 토큰 수와 정답률을 함께 본다.

기준 Qwen3.8은 이미 준비된 서버를 사용한다. 새로 시작하는 Qwen4 후보에는 `2+2`에 `4`로 답하는 짧은 준비 요청이 먼저 있다. 따라서 이 결과는 서버 시작부터의 체감 시간을 비교하는 cold-start 시험이 아니다. 같은 구성을 반복 재기동한 독립 표본 여러 개로 해석하지도 않는다.

32번 문제를 제외한 `Plus / 163`은 환경 진단에 따른 보조 민감도 분석이다. 아래 사전 검증을 통과한 **공식 전체 164문제 점수**를 대신하지 않는다.

## 평가기를 먼저 검증한 이유

첫 CPU 환경은 Python3.12.3이었다. 공식 정답 164개를 그대로 넣었는데 base는 164/164, Plus는 163/164였다. `HumanEval/32`의 공식 Newton 반복 구현이 추가 입력 788개 중 7개에서 공식 polynomial 잔차 조건을 만족하지 못했다. 시간 제한이나 메모리 부족으로 생긴 실패는 아니었다. 독립적인 고정밀 수치 구현도 공식 오라클의 float 계산을 거치면 일부 입력에서 실패했다. 원본 진단, 고정밀 진단.

[공개 이슈 #334](https://github.com/evalplus/evalplus/issues/334)에도 같은 입력 일부에 대한 보고가 있다. 다만 외부 신고를 곧바로 확정된 원인으로 취급하지 않았다. 또한 해당 이슈가 함께 지적하는 옛 v0.3.1의 결과 기록 버그는 이번 고정 revision에서 이미 수정돼 있어, 우리가 관찰한 수치 문제와 구분한다.

[고정 EvalPlus Dockerfile](https://github.com/evalplus/evalplus/blob/26d6d00bb1fd0fa37f39c99d5290da67891d1c5e/Dockerfile)은 Python3.11을 사용한다. 이에 맞춰 Python3.11.18 ARM64에서 다시 검사했더니 **원본 정답의 base·Plus가 각각 164/164를 통과했고, 틀린 구현과 무한루프는 거부됐다.** 이 환경을 모델 생성·점수 확인 전에 최종 채점 환경으로 고정했다. 전체 검증, 검증 gate.

Python3.12는 float `sum()`을 대부분의 빌드에서 더 정확하게 계산하도록 [알고리즘을 변경했다](https://docs.python.org/3.12/library/functions.html#sum). 이번 결과는 Python3.12가 부정확하다는 뜻이 아니다. 수치 계산, 정답 구현의 수렴, 잔차 판정이 실행 환경에 민감하다는 것을 확인한 것이다. Python 버전뿐 아니라 컨테이너의 시스템 라이브러리도 달라지므로 모든 차이를 `sum()` 하나의 인과 효과로 단정하지 않는다. 문제·테스트 입력·오라클·허용 오차·정답 구현은 바꾸지 않았다.

Python3.11에서 공식 정답이 모두 통과했다는 것은 이 환경에서 정답 구현과 평가기가 일관되게 동작했다는 확인이다. 모든 가능한 정답을 오라클이 정확히 구별한다거나, 문제·테스트에 더는 결함이 없다는 증명은 아니다. 특히32번은 네 모델 모두 Plus를 통과하지 못했으므로 원문 답안과 환경 진단을 보존했다.

## 코드 실행과 운영 상한

생성 코드와 공식 정답 코드는 호스트에서 실행하지 않는다. 채점 이미지와 의존성을 고정한 CPU Docker 컨테이너 안에서 공식 `trusted_exec`·`untrusted_check`를 사용한다. 정답 코드의 실행 시간도 같은 컨테이너에서 구해 시간 제한의 기준으로 삼는다. 테스트별 제한은 `max(4초, 정답 실행 시간×4)`이며, upstream의 작업별 watchdog 기본값 60초를 유지한다. 전체 CPU worker에는 3600초 상한을 둔다. 시간 제한에 걸린 입력이 upstream에서 `fail`로 기록될 수 있어 모든 `fail`을 논리적 오답으로 단정하지 않는다.

| CPU 채점 보호 | 설정 |
|---|---|
| 이미지 | `python@sha256:0c62af2243181e03e0725d7e69b09e5509fdf843d7d84d88b53b4617945ab02a` |
| Python / 이미지 ID | `3.11.18` / `sha256:58145caec316fb5cec5f429064bb41a42a5e3984f19d048ab76c834949153076` |
| 실행 권한·네트워크 | UID/GID 65534, `runc`, network none, capability 전부 제거, no-new-privileges |
| CPU / 메모리 | CPU 1개, 메모리·memory-swap 상한 각각 4GiB |
| 프로세스·파일 | PID 64, 열린 파일 128, 파일당 1MiB 제한 |
| 파일시스템 | 루트·입력 mount 읽기 전용, `/tmp` 64MiB tmpfs·noexec·nosuid·nodev |
| GPU / 모델 인증정보 | GPU 미노출, 모델 API 키를 worker에 전달하지 않음 |

채점기는 데이터 해시, EvalPlus 전체 파일, CPU 의존성 파일 해시를 검사하고 기록되지 않은 추가 파일도 거부한다. Python3.11용 의존성은 37개이며 의존성 manifest의 SHA256은 `b463d700aa4fe446d339c8e3a457254a1570dfe518222110d7e09f22d5b692f7`다. 평가 결과가 완결된 164개인지, worker가 정상 종료했는지, 컨테이너 정리가 확인됐는지도 따로 검사한다.

모델 요청에는 600초 제한, 응답 wire에는 4MiB 제한, 생성 run에는 4시간 제한을 둔다. 캠페인 계획의 전체 시간 예산도 4시간이지만 run 제한과 캠페인 예산은 같은 타이머가 아니다. 호스트 MemAvailable이 8GiB 미만이면 중단한다. 후보 기동 전에는 원본 모델의 정지와 MemAvailable 96GiB 이상을 요구한다. 요청 취소가 GPU 서버 종료를 보장하지 않으므로, 실행 소유자가 후보 종료 후 소유 컨테이너가 남지 않았는지와 메모리 반환을 확인한 뒤 다음 서버를 시작한다. 원본 서비스의 정지·복구는 생성기 밖의 운영 절차다.

모델 인증정보는 파일에서 읽어 loopback origin의 요청 헤더에만 넣는다. 환경 프록시·리다이렉트·자동 재시도를 사용하지 않으며 저장 결과에서는 키를 지운다. 원문 답안과 실행 자료는 Git ignore 대상 `runs/`에 보존한다. 공개 집계에는 정답률·시간·문제 ID·해시를 내보내고 원문 코드·프롬프트·비밀 값을 복사하지 않는다.

## 공개 벤치에 필요한 디스크

이번 데이터는 압축 925,932바이트, JSONL 7,714,666바이트, 각각 약 0.88MiB·7.36MiB다. HumanEval+ 문제 자체 때문에 수십 GiB가 필요한 것은 아니다.

처음 준비한 Python3.12용 자료와 의존성은 약 285MiB였다. 수치 환경 진단을 보존하고 Python3.11용 의존성까지 추가한 현재 vendor 전체는 약 **659.20MiB의 디스크 할당량**이다. 원본 압축 파일·전개 파일·두 환경의 의존성·manifest를 모두 포함한다. 새 Python3.11 이미지의 Docker `.Size`는 150,240,964바이트, 약 **143.28MiB**다. 기존의 큰 CPU/GPU 이미지는 이번에 다시 다운로드한 공간이 아니다.

Docker `.Size`에는 공유 layer가 포함될 수 있으므로 vendor 크기와 더한 값을 디스크의 고유 증가량이라고 부르지 않는다. 원문 생성 결과와 평가 로그는 이 vendor 수치에 포함하지 않는다. 바이트 단위 기록.

이번 평가를 바로 시작하지 못한 이유는 데이터 용량보다 공식 정답을 같은 조건에서 통과시키는 평가 환경 검증과 CPU 의존성 준비였다. 앞선 모델 다운로드 때의 수십 GiB 공간 문제와 공개 코딩 문제의 저장 비용을 구분해야 한다.

## 같은 작업 공간에서 재현하기

아래 명령은 가중치·비밀 파일·vendor manifest와 고정 source snapshot이 준비된 현재 장비를 기준으로 한다. `runs/`의 준비 스크립트, 후보 서버 드라이버, 고정 R5 sandbox helper도 필요하다. 이 파일들과 가중치는 Git ignore 대상이므로 **새로 clone한 저장소에서 명령 하나로 모든 준비가 끝나는 형태는 아니다.** 소스 준비에는 `vendor/prepare-deps.py`, `vendor/prepare-deps-py311.py`와 원본 dataset/source manifest를 사용했고, 호스트에 해당 패키지를 설치하지 않고 검증한 파일을 별도 디렉터리에 전개했다.

시스템 Python에는 필요한 HTTP 클라이언트가 없으므로 `nix develop` 환경을 사용한다. 출력 디렉터리가 이미 있으면 실행기가 거부한다. 재실행할 때는 새 run 경로를 사용하고, 기존 결과를 덮어쓰지 않는다.

```bash
cd /home/benchmark/workspace/qwen3.8-vs-glm5.3
nix develop
```

이미 준비된 Qwen4 off 서버에 문제 164개를 보내는 예다. 변수에는 API 키 값이 아니라 비밀 파일 경로를 넣는다. 이 CLI는 외부 서버를 시작하거나 종료하지 않는다.

```bash
QWEN_ACCURACY_KEY_FILE="$PWD/qwen-data/private-qwen4-20261207/api-key"
python -m thorbench.accuracy_generate \
  --url http://127.0.0.1:18284 --model qwen \
  --key-file "$QWEN_ACCURACY_KEY_FILE" \
  --dataset runs/qwen4-accuracy-20261207/vendor/HumanEvalPlus-v0.1.10.jsonl \
  --variant qwen4-sglang-nvfp4-off \
  --out runs/qwen4-accuracy-20261207/off-recheck01/generation
```

기준 서버는 `http://127.0.0.1:18082`, 구성 이름은 `qwen38-vllm-mtp3`다. 기준 서버의 비밀 파일 경로를 사용해야 한다. `--task-ids`는 사전 smoke test용 부분집합이며 전체 164문제 점수로 집계하지 않는다.

후보 서버 시작부터 함께 실행하려면 원본 서비스가 idle인지 확인하고 별도의 정지·복구 절차를 준비한 뒤 다음 드라이버를 사용한다. `--variant`는 `off`, `mtp`, `dflash2` 중 하나다. 드라이버는 이미 실행 중인 원본 서버를 자동으로 멈추지 않는다.

```bash
PYTHONPATH="$PWD" python runs/qwen4-accuracy-20261207/serve_and_generate.py \
  --variant off --run-name off-recheck02
```

생성이 끝나면 다음 Python API로 공식 정규화와 채점을 실행한다. `samples.jsonl`은 완결된 164문제 답안이어야 한다. 호출 호스트는 파일 검증과 Docker 관리를 맡고 답안 실행은 컨테이너에서 한다.

```bash
python - <<'PY'
import asyncio
from pathlib import Path
from thorbench.public_code_eval import evaluate_samples

root = Path('runs/qwen4-accuracy-20261207')
vendor = root / 'vendor'
result = asyncio.run(evaluate_samples(
    samples_path=root / 'off-recheck01/generation/samples.jsonl',
    dataset_path=vendor / 'HumanEvalPlus-v0.1.10.jsonl',
    evalplus_root=vendor / 'evalplus-26d6d00bb1fd0fa37f39c99d5290da67891d1c5e',
    out=root / 'off-recheck01/evaluation',
))
print({k: result.get(k) for k in ('valid', 'base_passed', 'plus_passed')})
PY
```

공식 정답을 다시 검증하려면 같은 API에 `samples_path=None`, `canonical=True`, 새 `out` 경로를 전달한다. `canonical_gate_passed`가 true인지 확인해야 한다. 이 API 호출만으로 캠페인의 `canonical-gate.json`을 새로 만들지는 않는다. 현재 gate에는 사전 검증 결과·평가기 환경·계획 파일의 해시를 묶어 보존했다.

완료된 이번 네 run은 다음 명령으로 원자료를 다시 검증하고 JSON·SVG·PNG를 만들 수 있다. 집계기는 아래 네 run 이름과 디렉터리 구조를 요구한다. 위 단독 재실행 예시를 그대로 추가해 다섯 번째 구성으로 집계하는 명령은 아니다.

```bash
python -m thorbench.accuracy_report \
  --runs runs/qwen4-accuracy-20261207/baseline \
         runs/qwen4-accuracy-20261207/qwen4-off-r1 \
         runs/qwen4-accuracy-20261207/qwen4-mtp-r1 \
         runs/qwen4-accuracy-20261207/qwen4-dflash2-r1 \
  --out runs/qwen4-accuracy-20261207/report-recheck01
```

집계 파일은 `summary.json`, 그림은 `scores`, `generation`, `paired`의 SVG·PNG다. 서로 다른 dataset·생성 설정·평가기 환경, 누락된 문제, 불일치하는 원문과 채점 파일, 실패한 worker는 정상 비교 자료로 묶지 않는다.

## 이 결과로 알 수 있는 것과 남는 것

공개된 오래된 문제이므로 학습 데이터 노출 여부를 이 실험만으로 확인할 수 없다. 문제 164개와 답안 한 개씩의 결과를 일반 지식·장기 작업·다른 프로그래밍 언어의 정확도로 확대하지 않는다. 같은 seed와 temperature 0도 서로 다른 엔진·커널이나 재기동에서 완전히 같은 출력을 보장하지 않는다.

이 점수는 thinking off·2048토큰 상한을 포함한 현재 로컬 설정의 결과다. 제조사가 다른 프롬프트·추론 예산·샘플링으로 발표한 점수와 직접 대조해 모델의 성능 저하라고 판단하지 않는다.

두 모델 계열 사이에는 가중치·엔진·토크나이저·커널이 함께 달라진다. 정확도 차이가 생겨도 그 원인을 RadixArk 스택이나 추측 디코딩 하나로 분리할 수 없다. 같은 Qwen4의 off·MTP·DFlash2 비교가 그보다 좁은 질문에 답하지만, 단 한 번의 응답 차이로 알고리즘 일반의 품질 손실을 확정하지 않는다. BF16 원본 가중치를 함께 평가하지 않았으므로 NVFP4 양자화의 정확도 손실을 증명하거나 부정하는 실험도 아니다.

앞선 Qwen4 실행에서 관찰한 TileLang 정적 race 경고는 별도 조사 대상이다. 공개 함수 테스트를 통과하더라도 모든 커널 경계 조건과 동시성 오류가 없음을 보장하지 않는다. 정확도·속도·운영 안정성을 각각 확인한 범위 안에서 최종 설정을 선택한다.

## 다음 공개 코딩 에이전트 평가

실제 저장소를 고치는 능력은 별도로 측정해야 한다. 다음 목표는 공개 mini-SWE-agent와 **SWE-bench Lite의 공식 dev23문제**로 환경·도구 연결을 검증한 뒤 test300문제로 확장하는 것이다. dev 결과는 개발용 파일럿이고 정식 test 점수가 아니다. 현재 디스크 여유 약22GiB에서23개가 모두 실행된다고 보장할 수 없으며, task별 ARM64 빌드·gold patch·디스크 사용량부터 확인해야 한다. SWE-bench는 여유120GB·RAM16GB·CPU8코어와 x86_64를 권장하고 ARM64는 실험적 지원으로 안내한다. [Lite 범위](https://www.swebench.com/lite.html), [공식 실행 조건](https://github.com/SWE-bench/SWE-bench/blob/02e7a74ffd0b707aab73d203fe87bdc7c76afc8e/README.md).

공간을 늘리기 전에 공개 편집·테스트 피드백 평가를 더하려면 **Aider polyglot의 Python34문제 전체**가 작은 후보가 된다. 전체 polyglot은 여섯 언어225문제이며 Python 부분집합을 그 전체 점수나 실제 GitHub issue 해결률로 표시하면 안 된다. 공식 최소 디스크 수치는 확인하지 못했으므로 언어 환경과 Aider 의존성의 실제 용량을 먼저 재야 한다. Aider의 첫 시도와 테스트 피드백 뒤 재시도 점수도 이번 단일 생성 pass@1과 구분한다. [고정 문제 목록](https://github.com/Aider-AI/polyglot-benchmark/tree/7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f/python/exercises/practice), [공식 benchmark 방법](https://github.com/Aider-AI/aider/blob/5dc9490bb35f9729ef2c95d00a19ccd30c26339c/benchmark/README.md).
