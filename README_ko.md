<div align="center">

<p>
  <img src="assets/banner.svg" alt="ampere-turbo" width="760">
</p>

<p>
  <strong>NVIDIA Ampere (<code>sm_86</code>) 전용 하이브리드 GGUF 추론 엔진 — <a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a> 위에 <a href="https://github.com/NevermindNilas/glimmer-turbo">glimmer-turbo</a>, <a href="https://github.com/Artiik373/amperite">Amperite</a>, <a href="https://github.com/jesdga95/basalt">Basalt</a>를 결합했습니다.</strong>
</p>

<p>
  <a href="LICENSE"><img src="assets/badge-license.svg" alt="License: MIT"></a>
  <a href="#요구-사항"><img src="assets/badge-cuda.svg" alt="CUDA 13.x"></a>
  <a href="#요구-사항"><img src="assets/badge-arch.svg" alt="Arch: Ampere sm_86"></a>
  <a href="#빠른-시작"><img src="assets/badge-os.svg" alt="OS: Windows x64"></a>
</p>

<p>
  <a href="#빠른-시작">빠른 시작</a> ·
  <a href="#벤치마크">벤치마크</a> ·
  <a href="#아키텍처-및-패치-스택">패치 스택</a> ·
  <a href="#웹-대시보드-및-프록시">웹 대시보드</a> ·
  <a href="#환경-변수-튜닝">튜닝 옵션</a> ·
  <a href="#출처-및-라이선스">출처 및 라이선스</a>
</p>

<p>
  <a href="README.md">English</a> · <strong>한국어</strong>
</p>

</div>

---

> **참고:** 단일 24 GB NVIDIA Ampere GPU(`sm_86`, RTX 3090 / 3090 Ti / A6000)에서 **Muse-Glimmer-1.5-30B**(Unsloth `UD-Q4_K_XL` 및 Meta 공식 `INT4-Q4_K`)를 256K `q8_0` KV 캐시, DFlash-2 투기적 디코딩(Speculative Decoding), 이미지 및 비디오 멀티모달 입력(비디오는 FFmpeg 필요)과 함께 최고 속도로 구동하도록 설계·튜닝되었습니다.

## 왜 Ampere Turbo인가?

- **디코드와 프리필 각각의 최고 경로 결합:** 디코드 구간(`ncol <= 32`)은 `glimmer-turbo`의 저지연 경로(`Q4_U`/`Q4_US` INT4 Tensor Core `mma.sync.aligned.m16n8k64`, L2 가중치 프리페치, DFlash-2 32노드 적응형 드래프트 트리, `smallops` 퓨전)를 그대로 유지하고, 프리필 구간(`ncol >= 64`)은 `Amperite`에서 이식한 공유 메모리 타일링 W4A4/W4A8 GEMM(`ampere_prefill_mul_mat`)으로 라우팅합니다.
- **초장문 프리필 대폭 가속:** `INT4-Q4_K (W4A4)` 기준 16K 프리필 **2,917.4 t/s**(`5.75초` TTFT), 240K 프리필 **1,308.9 t/s**(`184.2초` TTFT)를 달성했으며, **100% 정확한 Dense `W4A8`(`AMPERE_SPARSE_PREFILL=0`)**에서도 2-stage `cp.async`, `smallops` 프리필 활성화 퓨전, `W=8` `-INFINITY` 마스크 스킵 FlashAttention으로 **2,062.4–2,063.8 t/s**를 돌파했습니다. 정확도(NIAH 5/5, Vision OCR 4/4, 최저 **1.99초**)도 그대로 유지됩니다.
- **Basalt 스타일 웹 대시보드 & 프록시 내장 (`serve/`):** 외부 패키지 설치 없이 Python 표준 라이브러리만으로 동작하며, 모델 전환·로드/언로드, 실시간 Decode/Prefill 스파크라인, GPU/CPU 텔레메트리, OpenAI 호환 프록시, 요청·추론·툴콜 모니터(`/api-monitor`), 내장 채팅 드로어를 지원합니다.
- **깔끔한 패치 레이어 구조:** 고정된 `llama.cpp` 최신 커밋(`4d2408ea`) 위에 독립 패치 레이어로 구성되어 추적과 유지보수가 쉽습니다.

---

## 벤치마크

단일 **RTX 3090 (24 GB)**, 전력 제한 **245 W**, Windows 11 x64, CUDA 13.2, 256K 컨텍스트(`q8_0` KV 캐시), `Muse-Glimmer-1.5-30B` + DFlash-2 32-노드 적응형 트리 + Vision `mmproj`, **최신 `llama.cpp @ 4d2408ea`** 기준 실측 결과입니다(LoRA 미적용):

<p align="center">
  <img src="assets/bench-overview.png" alt="Ampere Turbo Benchmark Overview" width="900">
</p>
<p align="center">
  <img src="assets/bench-rankings.png" alt="Ampere Turbo Workload and Prefill Speed Rankings" width="900">
</p>

### 3개 모델 양자화별 속도 매트릭스 (`ampere-turbo @ 4d2408ea`, 9-패치 엔진, 245 W)

| 모델 / 모드 | 단문 평균 | 16K PP / Dec | 32K PP / Dec | 64K PP / Dec | 120K PP / Dec | 240K PP / Dec | 240K TTFT | Vision OCR | 피크 VRAM / 로드 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`INT4-Q4_K` (W4A4)** | 176.2 t/s | **2,917.4** / 258.1 | **2,667.3** / **319.3** | **2,301.4** / 247.8 | **1,866.7** / 277.6 | **1,308.9** / 227.7 | **184.2 초** | 4/4 (2.01 초) | 22,895 MiB / 19.87 초 |
| **`INT4-Q4_K` (W4A8)** | 180.9 t/s | 2,063.8 / 231.2 | 1,939.7 / 251.5 | 1,735.0 / 250.5 | 1,476.8 / 267.7 | 1,103.1 / 223.2 | 218.4 초 | 4/4 (2.31 초) | 22,918 MiB / **13.30 초** |
| **`UD-Q4_K_XL` (W4A4)** | 177.2 t/s | 2,891.5 / 256.9 | 2,634.2 / 278.9 | 2,285.7 / 271.2 | 1,858.1 / **312.0** | 1,304.3 / 252.8 | 185.0 초 | **4/4 (1.99 초)** | 23,018 MiB / 18.92 초 |
| **`UD-Q4_K_XL` (W4A8)** | **181.5 t/s** | 2,062.4 / **265.8** | 1,937.5 / 264.9 | 1,735.0 / **286.2** | 1,478.3 / 274.5 | 1,105.7 / **275.6** | 217.9 초 | 4/4 (2.27 초) | 23,038 MiB / 16.96 초 |
| **`GSQ-RCO-IQ3_XXS` (W4A8)** | 117.0 t/s | 1,747.4 / 233.3 | 1,660.0 / 189.9 | 1,513.4 / 188.7 | 1,314.1 / 223.5 | 1,009.6 / 195.9 | 238.7 초 | 4/4 (2.52 초) | **22,082 MiB** / 18.99 초 |

### 단문 5종 워크로드 세부 속도 (`tok/s`, `temp=0.0`, `seed=42`)

| 모델 / 모드 | 한국어 대화 | Python 코드 | 구조화 JSON | 영문 산문 | 한국어 추론 | 단문 평균 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`INT4-Q4_K` (W4A4)** | 93.4 | 174.5 | 287.0 | 159.5 | 166.7 | 176.2 |
| **`INT4-Q4_K` (W4A8)** | 95.2 | 186.4 | 286.1 | 157.7 | 179.3 | 180.9 |
| **`UD-Q4_K_XL` (W4A4)** | **98.9** | **188.4** | 283.3 | 155.7 | 159.8 | 177.2 |
| **`UD-Q4_K_XL` (W4A8)** | 92.1 | 178.8 | **293.6** | **161.9** | **181.1** | **181.5** |
| **`GSQ-RCO-IQ3_XXS` (W4A8)** | 66.3 | 126.3 | 193.4 | 89.9 | 109.0 | 117.0 |

- **최고 프리필 속도 (`W4A4`):** `INT4-Q4_K (W4A4)`가 16K(**2,917.4 t/s**, TTFT `5.75초`)부터 240K(**1,308.9 t/s**, TTFT **184.2초**)까지 전 구간 1위를 기록했으며, `INT4-Q4_K (W4A8)` 대비 16K **+41.4%**, 240K **+18.7%** 빠릅니다. `UD-Q4_K_XL (W4A4)`도 16K **2,891.5 t/s(8-패치 대비 +13.5%)**, 240K **1,304.3 t/s(+26.4%, TTFT -48.4초)**로 바짝 따라붙었으며 Vision OCR **1.99초**를 기록했습니다.
- **Dense `W4A8` 2,000+ t/s 돌파:** `patches/ampere-prefill-v2.patch`(2-stage `cp.async`, `smallops` 프리필 활성화 퓨전, `W=8` `-INFINITY` 마스크 스킵 FlashAttention, wave-quantization chunking, `AMPERE_SPARSE_PREFILL=0`) 적용으로 `INT4-Q4_K (W4A8)`와 `UD-Q4_K_XL (W4A8)` 모두 16K **2,063.8 / 2,062.4 t/s(+7.0% / +8.2%)**, 240K **1,103.1 / 1,105.7 t/s(+9.3% / +7.3%)**를 달성했으며 단문 평균에서도 **180.9 / 181.5 t/s**로 1–2위를 차지했습니다.
- **`GSQ-RCO-IQ3_XXS (W4A8)`:** 16K 프리필 **1,747.4 t/s(v2 `W8A8` 대비 +41.1%)**, 240K 프리필 **1,009.6 t/s(+30.6%, TTFT `311.5초 -> 238.7초`로 72.8초 단축, `INT4-Q4_K W4A8`의 약 92%)**, 단문 평균 **117.0 t/s(스톡 대비 +31.2%)**, Vision OCR **4/4 (2.52초)**를 기록했으며 디스크 용량 **11.76 GB** 및 최저 피크 VRAM(**22,082 MiB**)을 유지합니다.
- **정확도·결정론 및 발열 안정성:** 5개 구성 전부가 Cold-Prefix NIAH **5/5(총 25/25)**, Vision OCR **4/4(총 20/20)**, 엄격 JSON **3/3(총 15/15)**을 통과했으며 평균 **235.9–239.4 W** · 피크 **75 °C**로 안정 완주했습니다. 128토큰 KV-cached teacher-forced 검증(`UD-Q4_K_XL`, `ctx=8192`, 공통 타깃 121/128)에서 9-패치 `W4A8` 엔진은 **100.00% 결정론**(`on_r1` vs `on_r2`: `ΔPPL = +0.00000`, Top-1 `128/128`, `max|Δlp| = 0.000000`)을 달성했고, `off_b8`(`ΔPPL = -0.00372`, Top-1 `128/128`) 및 12비트 `off_b0`(`ΔPPL = +0.00460`, Top-1 `126/128`) 대비 정밀도를 유지했습니다. `IQ3_XXS W4A8`은 스톡(`5.87729`) 대비 `ΔPPL = +0.05931`, Top-1 **93.0%**입니다.

---

## 아키텍처 및 패치 스택

엔진 변경 사항은 모두 `patches/`에 있으며, 고정된 `llama.cpp` 커밋 `4d2408eae12dd2c937c6ee5d3325f2fcbcd9b009` 위에 순서대로 적용됩니다([`versions.env`](versions.env) 참고).

| 순서 | 패치 파일 | 역할 |
| --- | --- | --- |
| 1 | `patches/glimmer-turbo.patch` | 업스트림 `Q4_U` INT4 Tensor Core 커널, DFlash-2 적응형 드래프트 트리, `smallops` 퓨전 |
| 2 | `patches/glimmer-w8-attn.patch` | 장문 컨텍스트용 선택적 `W=8` 어텐션 스케줄링 (`GLIMMER_ATTN_W8=1`) |
| 3 | `patches/q4-us.patch` | `GGML_TYPE_Q4_US` (`UD-Q4_K_XL` / `Q4_K_M`, 134 B/block) 및 DFlash-2·노름 퓨전 |
| 4 | `patches/ampere-prefill.patch` | Amperite에서 이식한 `sm_86` 공유 메모리 타일링 W4A4/W4A8 프리필 GEMM (256스레드 블록당 `128 × 64`, Q+K+V 및 SwiGLU 퓨전) |
| 5 | `patches/prism-explicit-post.patch` | 회전 양자화 모델용 `explicit-post` Hadamard 부호 모드 지원 |
| 6 | `patches/t2-ternary-sm86.patch` | `sm_86`용 선택적 `GGML_TYPE_T2` (`T2G128_F16S`) 무손실 `TQ1_0` 삼진 리팩 |
| 7 | `patches/iq3-u4.patch` | 11모드 `GSQ-RCO-IQ3_XXS` 엔진 v2+(디코드 커널, per-256 인레지스터 INT8 스케일 폴딩, LDC-free FP32 역수 ALU, `Q80_U4`, `IQ4X_U4` shortlist, `smallops` 퓨전) 및 1-shot `IQ3_U4 -> Q4_U` (136 B/256) 임시 풀 언팩 기반 568 TOPS `m16n8k64.s4` 프리필 GEMM + SwiGLU 퓨전 (`AMPERE_IQ3_PREFILL_BITS=4\|8\|0`, 기본값 `4`) |
| 8 | `patches/ampere-longctx.patch` | `NoPE + SWA` 동적 Block-KV 캐시 재조립(`AMPERE_BLOCK_KV=1`) 및 `smallops` 내장 `O(1)` 근사 스파스 글로벌 어텐션(`AMPERE_SPARSE_DECODE=160`, `AMPERE_SPARSE_PREFILL=0`) |
| 9 | `patches/ampere-prefill-v2.patch` | 2-stage `cp.async.cg.L2::128B` `ampere_prefill_mul_mat` 파이프라인, `smallops` 프리필 활성화 퓨전(`AMPERE_PREFILL_SO_FUSE=1`), 무스필 `W=8` `-INFINITY` 마스크 스킵 FlashAttention(`GLIMMER_ATTN_W8=1`), wave-quantization chunking(`AMPERE_ATTN_WAVE_CHUNKS=1`) |

---

## 빠른 시작

### 요구 사항
- **GPU:** 24 GB VRAM NVIDIA Ampere `sm_86` (RTX 3090 / 3090 Ti / RTX A6000)
- **OS 및 빌드 도구:** Windows 10/11 x64 · NVIDIA CUDA Toolkit 13.x · Visual Studio 2022(C++ 데스크톱 개발 워크로드, CMake 및 Ninja 포함) · Git · Python 3.10 이상 (표준 라이브러리만 사용, 추가 패키지 불필요)

### 1. 저장소 클론 및 `llama.cpp` 패치 적용
```powershell
git clone --recursive https://github.com/sonic240612/ampere-turbo.git
cd ampere-turbo

# --recursive 없이 클론했다면 먼저 서브모듈을 초기화하세요:
# git submodule update --init

cd llama.cpp
git apply ..\patches\glimmer-turbo.patch
git apply ..\patches\glimmer-w8-attn.patch
git apply ..\patches\q4-us.patch
git apply ..\patches\ampere-prefill.patch
git apply ..\patches\prism-explicit-post.patch
git apply ..\patches\t2-ternary-sm86.patch
git apply ..\patches\iq3-u4.patch
git apply ..\patches\ampere-longctx.patch
git apply ..\patches\ampere-prefill-v2.patch
cd ..
```

### 2. `llama-server.exe` 빌드
```cmd
build-ninja.bat
```
`CMAKE_CUDA_ARCHITECTURES=86` 및 MSVC `/Z7` 옵션으로 Ninja 빌드를 수행하며, 결과물은 `llama.cpp\build-z7\bin\llama-server.exe`에 생성됩니다.

### 3. 모델 파일 다운로드
GGUF 모델, DFlash-2 드래프터, 선택 사항인 비전 프로젝터(`mmproj`)를 `models/` 및 `mmproj/` 폴더(또는 `ampere_config.json`에 지정한 경로)에 배치합니다.

- **Unsloth `UD-Q4_K_XL` 프리셋 (`ud`, 권장)** — Hugging Face 저장소 `unsloth/Muse-Glimmer-1.5-30B-GGUF`:
  - `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`
  - `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`
  - `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` *(비전 사용 시)*
- **Meta 공식 `INT4-Q4_K` 프리셋 (`int4`)** — Hugging Face 저장소 `meta-models/Muse-Glimmer-1.5-30B-GGUF` (SHA256 체크섬은 [`versions.env`](versions.env) 참고):
  - `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`
  - `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`
- **ISTA-DASLab `GSQ-RCO-IQ3_XXS` 프리셋 (`iq3_xxs`)**:
  - `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf`
  - `dflash-Muse-Glimmer-1.5-30B-GSQ-Q4_K.gguf`
  - `mmproj-Muse-Glimmer-1.5-30B-GSQ-Q8_0.gguf` *(비전/비디오 사용 시)*

### 4. 설정 및 실행
예시 설정 파일을 복사한 뒤 모델 경로를 환경에 맞게 수정하고 실행합니다.
```cmd
copy ampere_config.example.json ampere_config.json
run-dashboard.bat
```
브라우저에서 `http://127.0.0.1:8080`에 접속하거나 OpenAI 호환 API로 바로 호출할 수 있습니다.
```powershell
$body = '{"model":"muse-glimmer-1.5-ampere-turbo-ud","messages":[{"role":"user","content":"ready라고만 답해줘."}],"max_tokens":32}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

---

## 웹 대시보드 및 프록시

`serve/server.py`는 외부 의존성 없이 `llama-server.exe`를 감싸는 HTTP/SSE 프록시 및 Basalt 스타일 콘솔 서버입니다.

| 실행 스크립트 / 명령어 | 동작 모드 |
| --- | --- |
| `run-dashboard.bat` | 대시보드(`127.0.0.1:8080`) 실행 + 기본 모델 자동 로드 + 브라우저 자동 오픈 |
| `run-dashboard-lazy.bat` | 대시보드만 먼저 실행, 상단바에서 원하는 모델을 선택해 수동 로드 |
| `run.bat` | Python 대시보드 없이 `llama-server.exe` 직접 실행 |
| `python serve\server.py --attach http://127.0.0.1:8081` | 이미 실행 중인 `llama-server`에 대시보드만 연결 |

**주요 기능:**
- **실시간 콘솔:** 실시간 Decode/Prefill `tok/s` 스파크라인, VRAM 가중치 상주 맵, Slots / Stats / Hardware / Logs 탭, 내장 Chat 드로어, 누적 토큰 집계.
- **API 모니터 (`/api-monitor`):** 스트리밍 지연 없이 프롬프트, 추론(`reasoning_content`), 응답, 툴콜, TTFT, KV 캐시 적중률을 실시간 확인.
- **하드웨어 텔레메트리:** 1초 주기로 `nvidia-smi` 및 Windows 시스템 API를 읽어 GPU 사용률·온도·전력·VRAM·클럭과 CPU/RAM 그래프 표시.
- **안전한 프로세스 종료 및 로깅:** Windows **Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`)**를 연결해 cmd 창을 X 버튼으로 닫아도 `llama-server.exe`가 즉시 종료되고 VRAM이 해제되며, 터미널 실시간 로그 및 `ampere_dashboard.log` 파일 기록(`faulthandler` 포함)을 지원합니다.

---

## 환경 변수 튜닝

| 변수명 | 기본값 | 설명 |
| --- | --- | --- |
| `AMPERE_PREFILL_BITS` | `4` | 프리필 활성화 비트 정밀도: `4` (W4A4, 최고 속도), `8` (W4A8, 고정밀), `0` (기본 12비트) |
| `AMPERE_PREFILL_MIN_N` | `64` | 타일링 프리필 GEMM 활성화 최소 토큰 수 `ncol` (디코드 `<= 32`는 `glimmer-turbo` 경로 유지) |
| `LLAMA_ARG_BATCH` / `LLAMA_ARG_UBATCH` | `2048` / `1024` | 논리 배치 / 물리 마이크로배치 크기 |
| `CTX` | `262144` | 컨텍스트 길이 (`q8_0` KV 캐시) |
| `SPEC_TREE_N` / `SPEC_TREE_GROW` | `32` / `0.01,0.25,0.5` | DFlash-2 적응형 투기적 드래프트 트리 크기 및 확장 임계값 |
| `GGML_CUDA_U4_PREFETCH` | `2048` | 디코드 시 L2 가중치 프리페치 예산 (KiB) |
| `LLAMA_IQ3_FOLD` | `1` | `IQ3_U4` v2 인레지스터 INT8 스케일 폴딩 (`1` = v2 기본 고속 경로, `0` = Phase 1 무손실 폴백) |
| `LLAMA_IQ3_DEC_P256` | `1` | `IQ3_U4` v2 per-256 폴딩 디코드 경로 (`LLAMA_IQ3_FOLD=1` 필요) |
| `AMPERE_IQ3_PREFILL_BITS` | `4` | `IQ3_XXS` 프리필 모드: `4` (`W4A4` + SwiGLU, 568 TOPS), `8` (`W4A8` + SwiGLU, 284 TOPS), `0` (기존 `W8A8` `s8`) |
| `AMPERE_IQ3_PREFILL_MIN_N` | `64` | `IQ3_XXS` 타일링 `s4` 프리필 활성화 최소 토큰 수 `ncol` |
| `AMPERE_BLOCK_KV` | `1` | `NoPE + SWA` 동적 Block-KV 캐시 재조립 (`4,096` 토큰 블록, 호스트 RAM LRU `8 GiB`) |
| `AMPERE_SPARSE_DECODE` | `160` | 디코드 시 `O(1)` 근사 스파스 글로벌 어텐션 블록 예산 (`0` = Dense) |
| `AMPERE_SPARSE_PREFILL` | `0` | 프리필 시 `O(1)` 근사 스파스 글로벌 어텐션 블록 예산 (선택 활성, 예: `64`) |
| `AMPERE_SPARSE_MIN_KV` | `24576` | 스파스 어텐션 활성화 최소 KV 길이 (미만 구간은 100% Dense) |
| `GLIMMER_ATTN_W8` | `1` | 장문 및 프리필용 `W=8` FlashAttention 스케줄링 (`n_rows >= 256`; `0` 설정 시 `W=4`) |
| `AMPERE_PREFILL_SO_FUSE` | `1` | `smallops` 내 프리필 `RMSNorm -> u4_act` 및 `attn_combine -> u4_act` 퓨전 (`0` = 비활성) |
| `AMPERE_ATTN_WAVE_CHUNKS` | `1` | Dense 프리필 FlashAttention wave-quantization chunking (`1–4` 청크, 최대 `96 MiB` 스크래치) |
| `MODELS` / `MMPROJ_DIR` | `./models` / `./mmproj` | `run.bat`에서 사용할 모델 및 비전 프로젝터 폴더 경로 지정 |
| `VIDEO_FPS` | `2.0` | 비디오 프레임 샘플링 주기(`--video-fps`); `video_url`, `input_video`, Anthropic `video`, 로컬 경로(루프백 전용) 지원 |
| `LLAMA_ARG_VIDEO_FFMPEG_DIR` / `VIDEO_FFMPEG_DIR` | *(자동 감지)* | `ffmpeg` 및 `ffprobe`가 모두 들어 있는 폴더 경로 (미지정 시 `PATH` 자동 탐색) |

### 비디오 입력

`mmproj_file`이 설정되어 있고 `ffmpeg`/`ffprobe`가 감지되면 Muse Glimmer 1.5 네이티브 비디오 입력(`MTMD_VIDEO=ON`, temporal patch `2`)이 자동으로 활성화됩니다. 프록시(`serve/server.py`)는 OpenAI `video_url`, `input_video`, Anthropic `video` (`base64` / `url`), 루프백 클라이언트의 로컬 비디오 경로를 자동 정규화하며 `/api-monitor`에는 base64 원본 대신 용량 요약만 표시합니다:

```json
{
  "model": "muse-glimmer-1.5-ampere-turbo-ud",
  "messages": [{
    "role": "user",
    "content": [
      { "type": "video_url", "video_url": { "url": "data:video/mp4;base64,..." } },
      { "type": "text", "text": "이 영상에서 어떤 일이 일어나는지 설명해줘." }
    ]
  }]
}
```

---

## 장문 컨텍스트 최적화 (`patches/ampere-longctx.patch`)

`DS_SM86` 설계를 참고하여 `Q8_0` KV 캐시(`DKQ=128, DV=128, GQA 16:1`)를 사용하는 `NoPE + SWA` 하이브리드 모델용 장문 최적화를 적용했습니다.

1. **동적 Block-KV 캐시 재조립 (`AMPERE_BLOCK_KV`, 기본값 `1`):**
   - 위치 독립적인 Global NoPE KV 블록(`4,096` 토큰, `27.62 MiB/block`, 호스트 RAM LRU 상한 `8 GiB`, `4,096` 토큰 이상 프롬프트 완료 전까지 점유 `0 B`)을 저장합니다.
   - 문서 순서 변경이나 시스템 프롬프트 수정 등 접두사 미스 상황에서도 64토큰 롤링 앵커 인덱스와 전체 토큰 일치 검증으로 블록을 재조립하며, 마지막 `max(n_swa, 2048)` 토큰 이상은 기존 프리필 경로로 처리해 SWA 및 DFlash-2 상태를 정확히 채웁니다.
   - `Muse-Glimmer-1.5-30B-INT4-Q4_K`(`-c 98304`, DFlash-2 활성) 실측 결과:
     - Cold `A+B+C` (57,868 tok): `28.98 s -> 28.93 s` (`extract=79.0 ms`, 오버헤드 `0.27%`), `3/3` 회상, 출력 완전 일치.
     - 순서 변경 `C+A+B` (LCP=0): `29.04 s -> 5.32 s` (**`5.46x`**, 블록 정렬 시 `9.48x`), `3/3` 회상, 출력 완전 일치.
     - 시스템 프롬프트 수정 + `B+C` (LCP=0): `17.51 s -> 3.52 s` (**`4.98x`**, 블록 정렬 시 `5.97x`), `2/2` 회상, 출력 완전 일치.
2. **`O(1)` 근사 스파스 글로벌 어텐션 (`AMPERE_SPARSE_DECODE`, 기본값 `160` / `AMPERE_SPARSE_PREFILL`, 기본값 `0`, 선택 활성 `64`):**
   - `smallops.cu` / `smallops-fattn.cuh` 내부에 직접 통합하여 `m16n8k32.s8` / `m16n8k16.f16` Tensor Core, `cp.async`, Hadamard V 회전, sigmoid 게이트, `Q4_U`/`IQ3_U4` `out_proj` 퓨전을 그대로 유지합니다.
   - SWA 레이어와 `AMPERE_SPARSE_MIN_KV`(기본값 `24576`) 미만 컨텍스트는 자동으로 제외되어 24K 미만에서는 기존 Dense 경로와 동일하게 동작합니다.
   - CUDA Graph 안전한 증분 `k_mean`/`k_rad` 바운즈(64토큰 블록), 싱크 `[0..4)`, 최근 32블록 고정, 2패스 히스토그램 및 인접 블록(`±1`) 확장, 헤드별 라운드 로빈 선택을 사용합니다.
   - `AMPERE_SPARSE_PREFILL`은 복잡한 다중 교차참조 프롬프트의 안전성을 위해 기본값 `0`으로 유지하며, `AMPERE_SPARSE_PREFILL=64` 설정 시 64K–224K 구간에서 거의 일정한 `O(1)` 프리필 속도를 얻을 수 있습니다.

| 모델 | 컨텍스트 | Dense (`d0_p0`) PP / Dec | Sparse Dec (`d160_p0`) PP / Dec | Sparse Both (`d160_p64`) PP / Dec | NIAH / SP3 (64K, 120K) |
|---|---|---|---|---|---|
| `GSQ-RCO-IQ3_XXS` | 64K | 1,099.1 / 79.2 | 1,134.5 / 82.1 | **1,295.2 / 98.0** (+17.8% / +23.7%) | 4/4 / 3/3, 3/3 |
| `GSQ-RCO-IQ3_XXS` | 120K | 976.4 / 72.0 | 1,003.0 / 92.2 (+28.1%) | **1,298.7 / 106.5** (+33.0% / +47.9%) | 4/4 / 3/3, 3/3 |
| `GSQ-RCO-IQ3_XXS` | 224K | 796.5 / 57.4 | 835.1 / **94.1** (+63.9%) | **1,290.7** / 86.6 (+62.0% / +50.9%) | 4/4 / 3/3, 3/3 |
| `INT4-Q4_K` | 64K | 2,054.9 / 128.4 | 2,063.8 / 130.0 | **2,502.4 / 131.8** (+21.8% / +2.6%) | 3/3 / 3/3, 3/3 |
| `INT4-Q4_K` | 120K | 1,664.8 / 98.6 | 1,668.8 / 111.2 (+12.8%) | **2,521.4 / 130.7** (+51.5% / +32.6%) | 3/3 / 3/3, 3/3 |

---

## `GSQ-RCO-IQ3_XXS` 568 TOPS 프리필 및 SwiGLU 퓨전 (`AMPERE_IQ3_PREFILL_BITS`)

<p align="center">
  <img src="assets/bench-iq3-longctx.png" alt="GSQ-RCO-IQ3_XXS 568 TOPS Prefill and Long-Context Acceleration" width="900">
</p>

프리필(`ncol >= AMPERE_IQ3_PREFILL_MIN_N`, 기본값 `64`, LoRA 미사용)에서 압축 가중치(모드 0–9)를 매트릭스당 **1회** 임시 `ctx.pool()` 스크래치에 `Q4_U` A-fragment 포맷(`136 B / 256` 원소, 영구 가중치 VRAM 증가 `0 MiB`)으로 언팩한 뒤, 단일 통합 `mma.sync.aligned.m16n8k64.s4` GEMM(`iq3u4_q4u_prefill_kernel<P, swiglu>`, 총 4개 커널 인스턴스, 18개 커널 전부 `STACK:0 LOCAL:0`)으로 `gate + up + SiLU`를 퓨전 실행합니다. 디코드 커널과 `MODE 10`(`Q8_0` `attn_k`/`attn_v`)은 기존 무손실 경로를 그대로 유지합니다.

- `AMPERE_IQ3_PREFILL_BITS=4` (기본값): `W4A4` (`P=1`, 568 TOPS 피크, 최고 프리필 속도)
- `AMPERE_IQ3_PREFILL_BITS=8`: `W4A8` (`P=2`, 284 TOPS 피크, 높은 활성화 정밀도)
- `AMPERE_IQ3_PREFILL_BITS=0`: 기존 `W8A8` `m16n8k32.s8` 프리필 (SwiGLU 비퓨전)

RTX 3090(245 W, `ctx=245,760`, DFlash-2, `-ctk q8_0 -ctv q8_0`, `AMPERE_SPARSE_DECODE=160`) 실측 결과:

| 모드 | 2K PP | 16K PP | 64K PP | 120K PP | 224K PP (TTFT) | 128토큰 PPL (스톡 `5.87729` 대비) | Top-1 | NIAH | SP3 (64K, 120K) | Vision OCR | 피크 VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BITS=0` (v2 `W8A8`) | 1,262.5 | 1,199.1 | 1,074.8 | 950.1 | 779.8 (294.23 s) | 5.89009 (+0.01280) | 96.9% | 5/5 | 3/3, 3/3 | 4/4 (2.93 s) | 18,038 MiB |
| `BITS=8` (`W4A8` + SwiGLU) | 1,680.0 | 1,681.5 | 1,456.5 | 1,248.2 | 950.5 (241.40 s) | 5.93660 (+0.05931) | 93.0% | 5/5 | 3/3, 3/3 | 4/4 (2.72 s) | 18,201 MiB |
| **`BITS=4` (`W4A4` + SwiGLU)** | **2,161.8** | **2,136.0** | **1,684.4** | **1,384.4** | **1,081.0** (212.26 s) | 6.11092 (+0.23363) | 85.2% | **5/5** | **3/3, 3/3** | **4/4 (2.48 s)** | 18,238 MiB |
| `BITS=8` + `SP64` | — | — | 1,678.6 | 1,683.8 | 1,666.7 (137.66 s) | — | — | 3/3 | 3/3, 3/3 | — | 18,202 MiB |
| **`BITS=4` + `SP64`** | — | — | **2,197.7** | **2,208.5** | **2,176.3** (105.43 s) | — | — | **3/3** | **3/3, 3/3** | — | 18,183 MiB |

`INT4-Q4_K` 비회귀 점검: `16K PP = 2,315.2 t/s`, `Dec = 215.7 t/s`, `NIAH = True`.

---

## 저장소 구조

```text
ampere-turbo/
├── llama.cpp/                   # ggml-org/llama.cpp @ 4d2408ea 고정 Git 서브모듈
├── .gitmodules                  # 서브모듈 설정 (로컬 패치용 ignore = dirty)
├── assets/
│   ├── bench-overview.png       # 5개 구성 종합 벤치마크 차트 (245 W)
│   ├── bench-rankings.png       # 워크로드·프리필 순위별 차트 (245 W)
│   └── bench-iq3-longctx.png    # IQ3_XXS 568 TOPS 프리필·스파스 어텐션·Block-KV 차트
├── patches/
│   ├── glimmer-turbo.patch      # Q4_U INT4 Tensor Core 디코드 + DFlash-2 + smallops
│   ├── glimmer-w8-attn.patch    # 선택적 W=8 장문 어텐션 패치
│   ├── q4-us.patch              # Q4_US (UD-Q4_K_XL / Q4_K_M) 지원
│   ├── ampere-prefill.patch     # Amperite 이식 sm_86 W4A4/W4A8 타일링 프리필 GEMM
│   ├── prism-explicit-post.patch # explicit-post Hadamard 부호 모드
│   ├── t2-ternary-sm86.patch    # sm_86용 선택적 GGML_TYPE_T2 삼진 리팩
│   ├── iq3-u4.patch             # GSQ-RCO-IQ3_XXS용 IQ3_U4 v2 + 568 TOPS 프리필 및 SwiGLU 퓨전
│   └── ampere-longctx.patch     # NoPE+SWA Block-KV 재조립 및 Q8_0 스파스 어텐션
│   └── ampere-prefill-v2.patch  # 2-stage cp.async, smallops 프리필 퓨전 및 exact W=8 FA
├── serve/
│   ├── server.py                # 무의존성 웹 대시보드 및 OpenAI 프록시 서버
│   └── web/                     # Basalt 기반 콘솔 UI, 다국어(i18n), marked.js, Geist 폰트
├── ampere_config.example.json   # 배포용 대시보드 설정 템플릿
├── versions.env                 # 고정된 llama.cpp 커밋 및 모델 정보
├── build-ninja.bat              # Windows CUDA sm_86 Ninja 빌드 스크립트
├── run.bat                      # llama-server 직접 실행 스크립트
├── run-dashboard.bat            # 대시보드 + 기본 모델 자동 로드 실행
├── run-dashboard-lazy.bat       # 대시보드 Lazy 로드 실행
├── LICENSE                      # MIT 라이선스
├── LICENSE.llama.cpp            # 업스트림 llama.cpp MIT 라이선스
├── THIRD_PARTY_LICENSES.md      # 서드파티 출처 및 라이선스 상세 내역
├── README.md                    # 영문 문서
└── README_ko.md                 # 한국어 문서
```

---

## 출처 및 라이선스

`ampere-turbo`는 **MIT 라이선스**로 배포됩니다([`LICENSE`](LICENSE)).

본 프로젝트는 아래의 오픈소스 프로젝트들을 기반으로 제작되었습니다.
- **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT) — 핵심 추론 런타임 및 CUDA 백엔드 ([`LICENSE.llama.cpp`](LICENSE.llama.cpp)).
- **[NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo)** (MIT) — `Q4_U` INT4 Tensor Core 디코드 커널, DFlash-2 드래프트 트리, `smallops` 퓨전.
- **[Artiik373/amperite](https://github.com/Artiik373/amperite)** (MIT) — `patches/ampere-prefill.patch`에 이식된 `sm_86` 공유 메모리 타일링 INT4 프리필 GEMM 설계.
- **[jesdga95/basalt](https://github.com/jesdga95/basalt)** (MIT) — 웹 콘솔 UI 디자인, 프론트엔드 에셋 및 대시보드 프록시 아키텍처.
- **[marked](https://github.com/markedjs/marked)** (MIT) & **[Geist Font](https://github.com/vercel/geist-font)** (SIL OFL 1.1) — 웹 채팅 UI 마크다운 렌더러 및 폰트.

상세한 저작권 고지 및 라이선스 전문은 [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)를 참고해 주세요.
