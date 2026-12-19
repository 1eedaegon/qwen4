# Qwen4-35B-A3B Thor 비교 — 2026-12-07

## 목적과 범위

현재 Qwen3.8-Flash-Next NVFP4/vLLM MTP3와 새 Qwen4-35B-A3B의
단일 사용자 추론 성능 및 제한된 코딩 에이전트 과제 수행을 실제 측정한다.

## 구성과 선택 이유

- 후보: `RadixArk/Qwen4-35B-A3B-NVFP4` revision
  `7d83fac3c8f038eebf69d6373e332853fb5001a7`.
- 후보 런타임: `lmsysorg/sglang` ARM64 manifest
  `sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf`.
- 이 NVFP4 체크포인트의 문서화된 실행 경로가 SGLang이다. vLLM의 공식
  Qwen4 recipe는 FP8 가중치이며, NVFP4 KV cache와 NVFP4 가중치는 별개다.
- Qwen4용 tokenizer, tool parser, MTP 및 SM110 커널 호환을 먼저 검증한다.
  기존 Qwen4Exp 모델 패치를 새 Qwen4에 그대로 적용하지 않는다.
- context32768, C1, text only, prefix/radix cache off. 후보는 off→MTP 순서.
  off/MTP가 통과하고 자원이 남으면 DFlash2를 추가한다.
- 모델과 엔진이 함께 달라지므로 결과는 구성 전체의 비교다.

## 측정 계약

- 고정 길이: 입력512/4096/16384, 출력256, C1. 길이별 warmup2 + 측정3.
- 각 모델의 tokenizer로 같은 합성 원문을 토큰화하고 목표 길이로 자른다.
  입력 토큰 수는 같지만 모델 간 token ID와 잘린 문자열은 같다고 하지 않는다.
- `/v1/completions`에 token ID를 전달한다. 이 시험은 채팅의 추론 모드 평가가 아니다.
- HTTP200, 완료 SSE, 입력/출력 usage, finish_reason=length, cache miss를 검증한다.
- TTFT, 전체 응답시간, e2e tok/s, 스트림 기반 decode 추정치, 메모리 최솟값을 기록한다.
  MTP의 청크 묶음을 고려해 스트림 추정치를 순수 커널 성능으로 부르지 않는다.
- 코딩: 기존 고정 R5의 stats/slug/cart 3과제, 공개12·숨김15개 테스트.
  과제별 최대8턴, 응답2048토큰, 누적8192토큰,600초. 두 모델 모두 thinking off.
  테스트 실행은 network none, CPU1,256MiB의 기존 sandbox에서 한다.
- 첫 탐색은 한 서버 기동 안의 반복이다. 정상 후보의 선택 결과를 추가 기동으로
  확인하고, 시간/자원 문제로 불가능하면 독립 재기동 검증 미완료를 명시한다.
- 탐색 예산: 후보 최대3설정(off/MTP/DFlash2), 통합측정 최대4시간(다운로드 제외),
  유료 API 없음. 실패 시 로그와 원인을 보존하고 불완전 표본은 순위에서 제외한다.

## 실행 구조와 복구

기존 `aligned_bench.stream_request`, `aligned_suite`와 고정 코딩 하네스를 재사용한다.
API 인증은 비밀 파일에서 메모리로만 읽고 헤더를 산출물에 저장하지 않는다.
실행별 revision, 이미지 digest, argv, 코드 hash, 요청/응답, 메모리, 커널 오류를
`runs/qwen4-20261207/`에 보존한다. 공개 문서는 집계값과 재현 설정만 포함한다.

실제 작업이 없는지 확인한 뒤 모델 서버를 하나씩 교체한다. 다른 앱의 활성 작업을
중단하지 않는다. 실 가용 메모리8GiB 하한과 요청·프로세스 시간 제한을 적용한다.
가중치를 보존하고 끝에 원본 모델 서비스의 복구와 idle 상태를 확인한다.

현재 디스크 여유44GiB는 후보 가중치43.70GiB와 이미지에 부족하다. 원격 digest를
확인한 미사용 Docker 이미지 캐시만 정리하고 복구 주소를 기록한다. 기존 모델,
코딩 sandbox 이미지, 실행 중 서비스 이미지는 보존한다.

## 작업 목록과 검증

1. 환경·디스크·이미지·모델 인벤토리 저장 및 제한된 캐시 정리.
2. pinned 이미지/가중치 준비, 새 실행기 변경분의 테스트와 코드/보안 검토.
3. 기존 모델 기준 측정, Qwen4 off 기동·정상 출력·동일 벤치.
4. MTP 및 가능한 DFlash2 비교, 코딩 과제, 선택 설정 재확인.
5. 그래프·설정·실패 원인·해석 한계 문서화, 기준 서비스 복구.

## 근거

- https://huggingface.co/Qwen/Qwen4-35B-A3B
- https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4
- https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B
- https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B

GitHub 검색으로 공개 벤치 재사용을 확인했고, 이 저장소의 기존 고정 길이 계측과
코딩 과제 하네스를 재사용한다. 새 구현은 인증·설정·산출물 집계를 잇는 범위로 제한한다.

## 실행 완료

2026-12-07에 기준 구성과 후보의 서로 다른 7개 서버 기동을 측정했다.
고정 길이 요청105건 중 warmup42건을 제외한63건을 집계했고, 같은 코딩3과제를
각 기동에서 모두 통과했다. 캐시 경로와 language-model-only 허용 목록 때문에
실패한 준비2건도 원인과 수정 내용을 보존했다.

시험한 설정 중 E2E 처리량과 코딩 완료시간의 우선 후보는 Qwen4 NVFP4/SGLang의
DFlash2 block8이었다. off·DFlash2·기존 기준은 각각2기동, MTP는1기동이다.
출력 재현성, 기동 간 편차, QSA 정적 경고는 해결되지 않은 항목으로 남겼다.

[최종 수치·그래프·설정·해석](QWEN4-BENCHMARK-RESULTS.md),
[검증 집계](analysis-assets/20261207-qwen4/validation.json),
복구 상태.
