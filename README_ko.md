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

## Ampere Turbo v2

Ampere Turbo v2가 `main` 브랜치의 기본 엔진으로 정식 승격되었습니다(v1은 `v1.0` 태그에 보존). 기존 Python 프록시(`serve/server.py`)를 `ampere-bridge.dll` 인프로세스 FFI로 `llama.cpp`에 직결되는 단일 Rust 바이너리(`ampere-turbo.exe`, HTTP 프록시 홉 0회)로 교체했습니다.

- **모듈화된 `sm_86` 커널 (`kernels/sm86/`):** 독립 분리된 `iq3u4.{cu,cuh}`, `ampere-sparse-attn.{cu,cuh}`, `t2.{cu,cuh}`를 `-DAMPERE_KERNELS_DIR`로 빌드하며, `tools/audit-ptxas.ps1 -Strict`로 검증합니다(**381/381 커널, STACK/LOCAL 스필 0 B**).
- **인프로세스 FFI (`crates/ampere-ffi` + `ampere-bridge.dll`):** DFlash-2 32노드 적응형 트리, Jinja 챗 템플릿, 툴콜, grammar, LoRA, `mtmd` 이미지/비디오를 그대로 유지하며 `--backend auto|inproc|proc`로 서브프로세스 폴백도 지원합니다.
- **Rank-1 LoRA `W4A8` 프리필 퓨전:** `ampere_prefill_mul_mat`, `smallops_attn_combine_u4`, `iq3u4_q4u_prefill_kernel`에 rank-1 `lora_a`/`lora_b`를 직접 퓨전해 LoRA 적용 모델의 프리필 폴백 손실을 제거했습니다.
- **Lazy `mmproj` 비전 로딩:** 첫 멀티모달 요청(또는 `POST /api/mmproj/load`) 전까지 `mmproj` 로드를 지연해 텍스트 전용 시 **약 3.9 GiB VRAM**을 절약하고, `POST /api/mmproj/unload`로 **약 3.5 GiB**를 즉시 회수합니다.
- **Glimmer `EOM Guard`:** `to=self` / `to=commentary` 구간에서 조기 `<|eot|>` 종료를 감지해 최대 6회까지 `<|eom|>`으로 보정합니다.
- **씽킹 루프 & 코드블록 차단기:** 씽킹 블록(`REASONING_BUDGET_COUNTING`) 내부에서만 동작하며, 단일 토큰 또는 2–64토큰 주기 패턴이 `thinking_loop_tokens`(기본 `256`) 동안 연속 반복되거나 펜스 코드블록이 `thinking_max_codeblocks`(기본 `8`)개 완료되면 UTF-8 경계를 지켜 씽킹을 닫고 답변으로 전환합니다(본문 답변은 건드리지 않음).
- **통합 빌드 및 CLI:** `build-v2.bat`(C++/CUDA 빌드 + 엄격 스필 감사 + Rust 릴리스), `run-v2.bat`, `run-v2-lazy.bat`, `ampere-turbo doctor`, `ampere-turbo models`, `ampere-turbo bench`.

---

> **참고:** 단일 24 GB NVIDIA Ampere GPU(`sm_86`, RTX 3090 / 3090 Ti / A6000)에서 **Muse-Glimmer-1.5-30B**(Unsloth `UD-Q4_K_XL` 및 Meta 공식 `INT4-Q4_K`)를 256K `q8_0` KV 캐시, DFlash-2 투기적 디코딩(Speculative Decoding), 이미지 및 비디오 멀티모달 입력(비디오는 FFmpeg 필요)과 함께 최고 속도로 구동하도록 설계·튜닝되었습니다.

## 왜 Ampere Turbo인가?

- **디코드와 프리필 각각의 최고 경로 결합:** 디코드 구간(`ncol <= 32`)은 `glimmer-turbo`의 저지연 경로(`Q4_U`/`Q4_US` INT4 Tensor Core `mma.sync.aligned.m16n8k64`, L2 가중치 프리페치, DFlash-2 32노드 적응형 드래프트 트리, `smallops` 퓨전)를 그대로 유지하고, 프리필 구간(`ncol >= 64`)은 `Amperite`에서 이식한 공유 메모리 타일링 W4A4/W4A8 GEMM(`ampere_prefill_mul_mat`)으로 라우팅합니다.
- **초장문 프리필 대폭 가속:** `INT4-Q4_K (W4A4)` 기준 16K 콜드 프리필 **2,670.0 t/s**(`6.31초` TTFT), 240K 콜드 프리필 **1,213.5 t/s**(`198.6초` TTFT)를 달성했으며, 선택 옵션 `AMPERE_SPARSE_PREFILL=64` 활성 시 `W4A8`에서도 16K–240K 전 구간을 평탄한 **`O(1)` 1,841.3–1,889.3 t/s**로 유지합니다(240K TTFT `235.1초` → **`130.6초`**). 정확도(NIAH 5/5, Vision OCR 4/4, 최저 **2.02초**)도 그대로 유지됩니다.
- **Rust 서버 및 Basalt 스타일 웹 대시보드 내장 (`ampere-turbo.exe`):** `serve/web/` 정적 자산을 `rust-embed`로 단일 네이티브 바이너리에 내장하며, 인프로세스 `ampere-bridge.dll` FFI, 모델 전환, 실시간 Decode/Prefill 스파크라인, 네이티브 NVML GPU/CPU 텔레메트리, OpenAI/Anthropic 호환 API, 요청·추론·툴콜 모니터(`/api-monitor`), Win32 Job Object 수명 관리, 내장 채팅 드로어를 지원합니다.
- **깔끔한 패치 레이어 구조:** 고정된 `llama.cpp` 커밋(`2fead039f`) 위에 10개의 독립 패치 레이어로 구성되어 추적과 유지보수가 쉽습니다.

---

## 벤치마크

단일 **RTX 3090 (24 GB)**, 전력 제한 **245 W**, Windows 11 x64, CUDA 13.2, 256K 컨텍스트에서 **Ampere Turbo v2 (인프로세스 FFI, `u4_verify16_kernel`, `SPEC_TREE_N=16`, `ubatch=2048`, 퓨전 `OpenUncensored-LoRA`, 상시 적재 `mmproj` `image_max_tokens=2048`, `q8_0` KV, `AMPERE_BLOCK_KV=0` 콜드 실측)**와 **`Basalt-Ampere v0.12.0` (`NVFP4` + 네이티브 `--ablate`, `int8` KV, `spec=16`, 동적 비전)**를 동일 조건으로 비교한 실측 결과입니다.

<p align="center">
  <img src="assets/bench-overview.png" alt="Ampere Turbo v2 vs Basalt-Ampere Benchmark Overview" width="900">
</p>
<p align="center">
  <img src="assets/bench-rankings.png" alt="Ampere Turbo v2 vs Basalt-Ampere Speed Rankings" width="900">
</p>
<p align="center">
  <img src="assets/bench-lora-sparse.png" alt="Ampere Turbo v2 LoRA ON vs OFF and AMPERE_SPARSE_PREFILL=64 Scaling" width="900">
</p>

### 256K 전체 매트릭스: `Ampere Turbo v2` vs `Basalt-Ampere` (245 W, `LoRA ON`, Dense 프리필, `temp=0.0`, `seed=42`, `cached_tokens=0`)

| 엔진 / 모델 및 모드 | 단문 평균 | 16K PP / Dec | 32K PP / Dec | 64K PP / Dec | 120K PP / Dec | 240K PP / Dec | 240K TTFT | Vision OCR | VRAM (로드 / 피크) / 로드 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`v2 INT4-Q4_K` (W4A4)** | 174.3 t/s | **2,670.0** / 298.6 | **2,479.8** / 342.6 | **2,128.8** / 308.0 | **1,725.5** / 141.2 | **1,213.5** / 127.7 | **198.6 초** | **4/4 (2.02 초)** | 21.29 / 22.06 GiB / 12.36 초 |
| **`v2 INT4-Q4_K` (W4A8)** | 182.3 t/s | 1,884.3 / 255.4 | 1,797.8 / 330.2 | 1,603.5 / **402.5** | 1,365.0 / **161.5** | 1,024.6 / 139.5 | 235.1 초 | 4/4 (2.31 초) | 21.33 / 22.10 GiB / 12.36 초 |
| **`v2 UD-Q4_K_XL` (W4A4)** | 178.6 t/s | 2,596.8 / 249.1 | 2,411.2 / **346.4** | 2,083.0 / 337.2 | 1,695.5 / 142.0 | 1,196.4 / 109.2 | 201.4 초 | 4/4 (2.06 초) | 21.44 / 22.17 GiB / 17.95 초 |
| **`v2 UD-Q4_K_XL` (W4A8)** | **183.1 t/s** | 1,878.0 / **349.8** | 1,787.0 / 301.0 | 1,594.5 / 306.4 | 1,356.3 / 144.2 | 1,015.6 / **171.6** | 237.1 초 | 4/4 (2.34 초) | 21.44 / 22.21 GiB / 11.80 초 |
| **`Basalt-Ampere` (`NVFP4` + `--ablate`)** | 101.1 t/s | 1,811.0 / 112.0 | 1,752.7 / 149.4 | 1,634.2 / 138.5 | 1,460.2 / 133.8 | 1,102.5 / 98.6 | 218.0 초 | 4/4 (3.58 초) | **18.93 / 20.76 GiB** / **7.46 초** |

### 단문 5종 워크로드 세부 속도 (`tok/s`, `temp=0.0`, `seed=42`)

| 엔진 / 모델 및 모드 | 한국어 대화 | Python 코드 | 구조화 JSON | 영문 산문 | 한국어 추론 | 단문 평균 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`v2 INT4-Q4_K` (W4A4)** | **103.4** | 185.6 | 303.8 | 116.7 | 162.1 | 174.3 |
| **`v2 INT4-Q4_K` (W4A8)** | 103.3 | 205.3 | 299.4 | **121.6** | **181.9** | 182.3 |
| **`v2 UD-Q4_K_XL` (W4A4)** | 102.9 | 189.2 | **312.5** | 121.3 | 166.9 | 178.6 |
| **`v2 UD-Q4_K_XL` (W4A8)** | 97.7 | **212.9** | 309.6 | 117.0 | 178.4 | **183.1** |
| **`Basalt-Ampere` (`NVFP4` + `--ablate`)** | 60.5 | 107.0 | 167.4 | 69.2 | 101.2 | 101.1 |

### `LoRA ON` vs `LoRA OFF` 속도 비교 (`W4A8`, 245 W, `temp=0.0`, `seed=42`)

| 모델 | 워크로드 / 지표 | LoRA ON (퓨전) | LoRA OFF (순정) | ON vs OFF |
| --- | --- | ---: | ---: | ---: |
| **`INT4-Q4_K`** | 한국어 대화 (`tok/s`) | 103.3 | 94.0 | **+9.9%** |
| **`INT4-Q4_K`** | Python 코드 (`tok/s`) | 205.3 | 182.4 | **+12.6%** |
| **`INT4-Q4_K`** | 구조화 JSON (`tok/s`) | 299.4 | 298.1 | +0.4% |
| **`INT4-Q4_K`** | 영문 산문 (`tok/s`) | 121.6 | 122.9 | -1.1% |
| **`INT4-Q4_K`** | 한국어 추론 (`tok/s`) | 181.9 | 160.9 | **+13.1%** |
| **`INT4-Q4_K`** | **단문 평균 (`tok/s`)** | **182.3** | 171.7 | **+6.2%** |
| **`INT4-Q4_K`** | **16K 콜드 프리필 (`tok/s`)** | **1,884.3** | 1,882.1 | +0.1% |
| **`UD-Q4_K_XL`** | 한국어 대화 (`tok/s`) | 97.7 | 95.3 | +2.5% |
| **`UD-Q4_K_XL`** | Python 코드 (`tok/s`) | 212.9 | 203.7 | +4.5% |
| **`UD-Q4_K_XL`** | 구조화 JSON (`tok/s`) | 309.6 | 311.2 | -0.5% |
| **`UD-Q4_K_XL`** | 영문 산문 (`tok/s`) | 117.0 | 124.0 | -5.6% |
| **`UD-Q4_K_XL`** | 한국어 추론 (`tok/s`) | 178.4 | 181.3 | -1.6% |
| **`UD-Q4_K_XL`** | **단문 평균 (`tok/s`)** | **183.1** | **183.1** | 0.0% |
| **`UD-Q4_K_XL`** | **16K 콜드 프리필 (`tok/s`)** | 1,878.0 | **1,897.5** | -1.0% |

### `AMPERE_SPARSE_PREFILL=64` vs Dense (`0`) 프리필 비교 (`W4A8`, `LoRA ON`, 245 W, `cached_tokens=0`)

`AMPERE_SPARSE_PREFILL=64`는 `AMPERE_SPARSE_MIN_KV=24576` 초과 구간(32K–240K)에서만 활성화되며, 미만 구간은 100% Dense로 동작합니다.

| 깊이 | `INT4` Dense (0) | `INT4` SP64 (`Δ`) | `INT4` TTFT (SP64 vs Dense) | `UD-Q4` Dense (0) | `UD-Q4` SP64 (`Δ`) | `UD-Q4` TTFT (SP64 vs Dense) | NIAH (I / U) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **16K** | 1,884.3 t/s | 1,885.4 t/s (+0.1%) | 8.9초 vs 8.9초 | 1,878.0 t/s | 1,883.0 t/s (+0.3%) | 8.9초 vs 8.9초 | PASS / PASS |
| **32K** | 1,797.8 t/s | 1,870.2 t/s (+4.0%) | 17.7초 vs 18.5초 | 1,787.0 t/s | 1,863.2 t/s (+4.3%) | 17.8초 vs 18.5초 | PASS / PASS |
| **64K** | 1,603.5 t/s | **1,889.0 t/s (+17.8%)** | 35.0초 vs 41.2초 | 1,594.5 t/s | **1,889.3 t/s (+18.5%)** | 35.0초 vs 41.4초 | PASS / PASS |
| **120K** | 1,365.0 t/s | **1,888.2 t/s (+38.3%)** | 64.0초 vs 88.4초 | 1,356.3 t/s | **1,886.3 t/s (+39.1%)** | 64.1초 vs 88.9초 | PASS / PASS |
| **240K** | 1,024.6 t/s | **1,848.2 t/s (+80.4%)** | **130.6초** vs 235.1초 | 1,015.6 t/s | **1,841.3 t/s (+81.3%)** | **131.1초** vs 237.1초 | PASS / PASS |

- **디코드 전 구성 압승:** `Ampere Turbo v2` 전 구성이 `Basalt-Ampere`(`101.1 t/s`) 대비 **+72.4% ~ +81.1%** 빠르며, `v2 UD-Q4_K_XL (W4A8)` **183.1 t/s**, `v2 INT4-Q4_K (W4A8)` **182.3 t/s**, `v2 UD-Q4_K_XL (W4A4)` **178.6 t/s**, `v2 INT4-Q4_K (W4A4)` **174.3 t/s**를 기록했습니다.
- **프리필 스케일링 (`W4A4` Dense & `W4A8` `SP64`):** `v2 INT4-Q4_K (W4A4)`는 16K **2,670.0 t/s**(`Basalt-Ampere` `1,811.0 t/s` 대비 **+47.4%**), 240K **1,213.5 t/s**를 기록했습니다. `AMPERE_SPARSE_PREFILL=64` 활성 시 `W4A8`이 16K부터 240K까지 평탄한 **`O(1)` 1,841.3–1,889.3 t/s**(**+80.4% / +81.3%**, 240K TTFT **104.5–106.0초 단축**)를 유지하면서 **NIAH 10/10 PASS**를 달성했습니다.
- **퓨전 LoRA 오버헤드 최소화:** rank-1 `lora_a`/`lora_b`가 `W4A8` 커널에 직접 퓨전되어 16K 프리필 차이는 **+0.1%**(`INT4-Q4_K`) / **-1.0%**(`UD-Q4_K_XL`)에 불과하며, 단문 디코드 차이는 프롬프트별 DFlash-2 드래프트 수락률 편차 범위입니다(`UD-Q4_K_XL`: **183.1 vs 183.1 t/s, 0.0%**, `INT4-Q4_K`: **182.3 vs 171.7 t/s, +6.2%**).
- **상시 적재 `mmproj` (`image_max_tokens=2048`) 및 안정성:** 30B 본체 + DFlash-2 + LoRA + 비전을 전부 VRAM에 상시 적재한 상태에서 Vision OCR을 **2.02–2.34초**(`Basalt-Ampere` `3.58초` 대비 단축, **4개 구성 4/4 전원 통과**)에 처리하면서도 240K 피크 VRAM을 **22.06–22.21 GiB**(`~1.8–2.0 GiB` 여유)로 억제했습니다. Cold-Prefix NIAH **32/32**(`cached_tokens=0`), Vision OCR **16/16**, 엄격 JSON **18/18** 통과(평균 **236.3–239.5 W**, 피크 **73–74 °C**). `Basalt-Ampere`는 콜드 로드(**7.46초** vs `11.80–17.95초`)와 피크 VRAM(`20.76 GiB` vs `22.06–22.21 GiB`)에서 소폭 유리합니다.

---

## 아키텍처 및 패치 스택

엔진 변경 사항은 모두 `patches/`에 있으며, 고정된 `llama.cpp` 커밋 `2fead039fe2fd66454700420662ccb7132ef6f09` 위에 순서대로 적용됩니다([`versions.env`](versions.env) 참고).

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
| 10 | `patches/ampere-v2.patch` | `kernels/sm86/` 분리 커널 중복 제거, `-DAMPERE_KERNELS_DIR` / `-DAMPERE_BRIDGE_DIR` CMake 훅, Lazy `mmproj`(`AMPERE_LAZY_MMPROJ`), Glimmer `EOM Guard`(`AMPERE_GLIMMER_EOM_GUARD`), 씽킹 전용 루프·코드블록 차단기(`AMPERE_THINKING_LOOP_TOKENS=256`, `AMPERE_THINKING_MAX_CODEBLOCKS=8`), Rank-1 LoRA `W4A8` 프리필 퓨전(`u4`/`smallops`), 프리필 env 라이브 `getenv()` 전환 |

---

## 빠른 시작

### 요구 사항
- **GPU:** 24 GB VRAM NVIDIA Ampere `sm_86` (RTX 3090 / 3090 Ti / RTX A6000)
- **OS 및 빌드 도구:** Windows 10/11 x64 · NVIDIA CUDA Toolkit 13.x · Visual Studio 2022(C++ 데스크톱 개발 워크로드, CMake 및 Ninja 포함) · Rust(`cargo` / `rustc`, 2021 edition) · Git · Python 3.10 이상 *(선택 사항, 레거시 폴백 전용)*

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
git apply ..\patches\ampere-v2.patch
cd ..
```

### 2. `llama-server.exe`, `ampere-bridge.dll`, `ampere-turbo.exe` 빌드
```cmd
build-v2.bat
```
`CMAKE_CUDA_ARCHITECTURES=86`(`-DAMPERE_KERNELS_DIR`, `-DAMPERE_BRIDGE_DIR`)으로 CMake + Ninja 빌드를 수행하고, 엄격 `sm_86` 레지스터 스필 감사(`tools\audit-ptxas.ps1 -Strict`)를 통과한 뒤 `target\release\ampere-turbo.exe`를 빌드합니다. (C++/CUDA 타깃만 다시 빌드할 때는 `build-ninja.bat`을 실행합니다.)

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
run-v2.bat
```
*(대시보드에서 모델을 필요할 때만 로드하려면 `run-v2-lazy.bat`을 사용하세요.)*
CLI 진단·모델 확인·벤치마크·서버 실행 명령어는 다음과 같습니다.
```powershell
.\target\release\ampere-turbo.exe doctor --config ampere_config.json
.\target\release\ampere-turbo.exe models --config ampere_config.json
.\target\release\ampere-turbo.exe bench --config ampere_config.json --model muse-glimmer-1.5-ampere-turbo-ud --prompt-tokens 2048 --gen-tokens 64 --runs 1 --backend inproc
.\target\release\ampere-turbo.exe serve --config ampere_config.json --lazy --backend auto
```
브라우저에서 `http://127.0.0.1:8080`에 접속하거나 OpenAI 호환 API로 바로 호출할 수 있습니다.
```powershell
$body = '{"model":"muse-glimmer-1.5-ampere-turbo-ud","messages":[{"role":"user","content":"ready라고만 답해줘."}],"max_tokens":32}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

---

## 웹 대시보드 및 서버

`ampere-turbo.exe`는 Basalt 스타일 콘솔 UI(`serve/web/`)를 `rust-embed`로 바이너리에 내장하며, `ampere-bridge.dll` 인프로세스 FFI(또는 `--backend proc` 서브프로세스 폴백)를 통해 OpenAI/Anthropic 호환 API를 직접 제공합니다.

| 실행 스크립트 / 명령어 | 동작 모드 |
| --- | --- |
| `run-v2.bat` | `ampere-turbo.exe serve --backend auto` 실행 (인프로세스 FFI, 기본 모델 자동 로드) |
| `run-v2-lazy.bat` | `ampere-turbo.exe serve --lazy --backend auto` 실행 (인프로세스 FFI, 필요 시 모델 로드) |
| `target\release\ampere-turbo.exe serve --config ampere_config.json --backend auto\|inproc\|proc` | 백엔드 모드 직접 지정 (`auto`는 인프로세스 우선, 실패 시 `llama-server.exe` 폴백) |
| `--host 127.0.0.1,::1,tailscale` *(또는 `ampere_config.json`의 `"host"`)* | 다중 호스트 바인딩: `0.0.0.0`/LAN을 열지 않고 IPv4/IPv6 루프백(`localhost`, `127.0.0.1`, `[::1]`)과 동적 `tailscale ip -4`에 동시 바인딩. Tailscale 미실행 시 경고 후 루프백으로 정상 기동 |
| `target\release\ampere-turbo.exe doctor --config ampere_config.json` | NVML/GPU, `ampere-bridge.dll`, `kernels/sm86/`, FFmpeg, GGUF 메타데이터 점검 |
| `target\release\ampere-turbo.exe bench --config ampere_config.json --model <id>` | 내장 프리필/디코드 벤치마크 실행 |

**주요 기능:**
- **실시간 콘솔:** 실시간 Decode/Prefill `tok/s` 스파크라인, VRAM 가중치 상주 맵, Slots / Stats / Hardware / Logs 탭, 내장 Chat 드로어, 누적 토큰 집계.
- **Lazy `mmproj` 제어:** `GET /api/mmproj/status`, `POST /api/mmproj/load`, `POST /api/mmproj/unload` 및 첫 멀티모달 요청 시 자동 로드.
- **API 모니터 (`/api-monitor`):** 스트리밍 지연 없이 프롬프트, 추론(`reasoning_content`), 응답, 툴콜, TTFT, KV 캐시 적중률을 실시간 확인.
- **하드웨어 텔레메트리:** 1초 주기로 네이티브 NVML(`nvidia-smi` 폴백) 및 Windows 시스템 API를 읽어 GPU 사용률·온도·전력·VRAM·클럭과 CPU/RAM 그래프 표시.
- **안전한 프로세스 종료 및 로깅:** `--backend proc` 모드에서 Windows **Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`)**를 연결해 콘솔 창을 닫아도 `llama-server.exe`가 즉시 종료되고 VRAM이 해제되며, 터미널 실시간 로그 및 `ampere_dashboard.log` 기록을 지원합니다.

---

## 환경 변수 튜닝

| 변수명 | 기본값 | 설명 |
| --- | --- | --- |
| `AMPERE_PREFILL_BITS` | `4` | 프리필 활성화 비트 정밀도: `4` (W4A4, 최고 속도), `8` (W4A8, 고정밀), `0` (기본 12비트). `AMPERE_IQ3_PREFILL_BITS` 미설정 시 `IQ3_XXS`에도 자동 상속 |
| `AMPERE_PREFILL_MIN_N` | `64` | 타일링 프리필 GEMM 활성화 최소 토큰 수 `ncol` (디코드 `<= 32`는 `glimmer-turbo` 경로 유지) |
| `AMPERE_LAZY_MMPROJ` | `1` *(설정 `lazy_mmproj`)* | 첫 멀티모달 요청 또는 `POST /api/mmproj/load` 호출 전까지 `mmproj` 초기화 지연 |
| `AMPERE_GLIMMER_EOM_GUARD` | `1` *(설정 `eom_guard`)* | `to=self`/`to=commentary` 구간의 조기 `<|eot|>`를 `<|eom|>`으로 보정(요청당 최대 `AMPERE_GLIMMER_EOM_GUARD_MAX=6`회) |
| `AMPERE_THINKING_LOOP_TOKENS` | `256` *(설정 `thinking_loop_tokens`)* | 씽킹 내부에서 단일 토큰 또는 2–64토큰 주기 패턴이 N토큰 연속 반복 시 강제 종료 후 답변 전환 (`0` = 끔, 본문 무간섭) |
| `AMPERE_THINKING_MAX_CODEBLOCKS` | `8` *(설정 `thinking_max_codeblocks`)* | 씽킹 내부에서 펜스 코드블록(` ``` `)이 N개 완료 시 강제 종료 후 답변 전환 (`0` = 끔, 본문 무간섭) |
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
| `AMPERE_SPARSE_PREFILL` | `0` *(설정 `sparse_prefill`)* | 프리필 시 `O(1)` 근사 스파스 글로벌 어텐션 블록 예산 (선택 활성, 예: `64`). `ampere-sparse-attn.cu`에서 라이브로 읽어 인프로세스 0 ms 핫스위치 지원 |
| `prefill_variants` *(설정 JSON)* | `false` | 동일 가중치 모델을 4개 변형(`<id>`, `<id>-w4a4`/`-w4a8`, `<id>-sp64`, `<id>-w4a4-sp64`/`-w4a8-sp64`)으로 자동 확장해 인프로세스 0 ms 핫스위치 제공. 기본 ID로 요청하는 클라이언트(Pi Agent 등)는 현재 활성 변형을 유지 |
| `AMPERE_SPARSE_MIN_KV` | `24576` | 스파스 어텐션 활성화 최소 KV 길이 (미만 구간은 100% Dense) |
| `GLIMMER_ATTN_W8` | `1` | 장문 및 프리필용 `W=8` FlashAttention 스케줄링 (`n_rows >= 256`; `0` 설정 시 `W=4`) |
| `AMPERE_PREFILL_SO_FUSE` | `1` | `smallops` 내 프리필 `RMSNorm -> u4_act` 및 `attn_combine -> u4_act` 퓨전 (`0` = 비활성) |
| `AMPERE_ATTN_WAVE_CHUNKS` | `1` | Dense 프리필 FlashAttention wave-quantization chunking (`1–4` 청크, 최대 `96 MiB` 스크래치) |
| `VIDEO_FPS` | `2.0` | 비디오 프레임 샘플링 주기(`--video-fps`); `video_url`, `input_video`, Anthropic `video`, 로컬 경로(루프백 전용) 지원 |
| `LLAMA_ARG_VIDEO_FFMPEG_DIR` / `VIDEO_FFMPEG_DIR` | *(자동 감지)* | `ffmpeg` 및 `ffprobe`가 모두 들어 있는 폴더 경로 (미지정 시 `PATH` 자동 탐색) |

### 비디오 입력

`mmproj_file`이 설정되어 있고 `ffmpeg`/`ffprobe`가 감지되면 Muse Glimmer 1.5 네이티브 비디오 입력(`MTMD_VIDEO=ON`, temporal patch `2`)이 자동으로 활성화됩니다. 서버(`ampere-turbo.exe`)는 OpenAI `video_url`, `input_video`, Anthropic `video` (`base64` / `url`), 루프백 클라이언트의 로컬 비디오 경로를 자동 정규화하며 `/api-monitor`에는 base64 원본 대신 용량 요약만 표시합니다:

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

프리필(`ncol >= AMPERE_IQ3_PREFILL_MIN_N`, 기본값 `64`, v2에서는 rank-1 LoRA 단일 매트릭스 투영도 포함)에서 압축 가중치(모드 0–9)를 매트릭스당 **1회** 임시 `ctx.pool()` 스크래치에 `Q4_U` A-fragment 포맷(`136 B / 256` 원소, 영구 가중치 VRAM 증가 `0 MiB`)으로 언팩한 뒤, 단일 통합 `mma.sync.aligned.m16n8k64.s4` GEMM(`iq3u4_q4u_prefill_kernel<P, swiglu, lora>`, `STACK:0 LOCAL:0`)으로 `gate + up + SiLU`를 퓨전 실행합니다. 디코드 커널과 `MODE 10`(`Q8_0` `attn_k`/`attn_v`)은 기존 무손실 경로를 그대로 유지합니다.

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
├── llama.cpp/                   # ggml-org/llama.cpp @ 2fead039f 고정 Git 서브모듈
├── .gitmodules                  # 서브모듈 설정 (로컬 패치용 ignore = dirty)
├── Cargo.toml                   # Rust 워크스페이스 매니페스트 (5개 크레이트)
├── crates/
│   ├── ampere-core/             # 설정, GGUF 헤더 파서, 로그, 모니터, 집계, 미디어
│   ├── ampere-ffi/              # C ABI 로더 + bridge/ampere_bridge.{h,cpp} (ampere-bridge.dll)
│   ├── ampere-engine/           # EngineBackend 트레이트, InProcessBackend, LlamaServerBackend, NVML
│   ├── ampere-server/           # axum 0.7 라우터, 내장 웹 UI, SSE, /api/mmproj/*
│   └── ampere-cli/              # 단일 바이너리 ampere-turbo.exe (serve, doctor, models, bench)
├── kernels/sm86/                # 분리된 독립 Ampere CUDA 커널 (iq3u4, sparse-attn, t2)
├── tools/
│   └── audit-ptxas.ps1          # 엄격 cuobjdump 레지스터 스필 감사 스크립트 (0 B 스필)
├── assets/
│   ├── bench-overview.png       # v2 vs Basalt-Ampere 종합 벤치마크 차트 (245 W)
│   ├── bench-rankings.png       # 워크로드·프리필 순위별 차트 (245 W)
│   ├── bench-lora-sparse.png    # LoRA ON vs OFF 및 AMPERE_SPARSE_PREFILL=64 차트 (245 W)
│   └── bench-iq3-longctx.png    # IQ3_XXS 568 TOPS 프리필·스파스 어텐션·Block-KV 차트
├── patches/
│   ├── glimmer-turbo.patch      # Q4_U INT4 Tensor Core 디코드 + DFlash-2 + smallops
│   ├── glimmer-w8-attn.patch    # 선택적 W=8 장문 어텐션 패치
│   ├── q4-us.patch              # Q4_US (UD-Q4_K_XL / Q4_K_M) 지원
│   ├── ampere-prefill.patch     # Amperite 이식 sm_86 W4A4/W4A8 타일링 프리필 GEMM
│   ├── prism-explicit-post.patch # explicit-post Hadamard 부호 모드
│   ├── t2-ternary-sm86.patch    # sm_86용 선택적 GGML_TYPE_T2 삼진 리팩
│   ├── iq3-u4.patch             # GSQ-RCO-IQ3_XXS용 IQ3_U4 v2 + 568 TOPS 프리필 및 SwiGLU 퓨전
│   ├── ampere-longctx.patch     # NoPE+SWA Block-KV 재조립 및 Q8_0 스파스 어텐션
│   ├── ampere-prefill-v2.patch  # 2-stage cp.async, smallops 프리필 퓨전 및 exact W=8 FA
│   └── ampere-v2.patch          # sm86 커널 중복 제거, CMake 훅, Lazy mmproj, EOM Guard, LoRA W4A8
├── serve/
│   ├── web/                     # 바이너리 내장 Basalt 스타일 콘솔 UI, i18n, marked.js, Geist 폰트
│   └── server.py                # 레거시 Python 대시보드 및 프록시 폴백
├── ampere_config.example.json   # 배포용 설정 템플릿 (ud, int4, iq3_xxs)
├── versions.env                 # 고정된 llama.cpp 커밋 및 모델 정보
├── build-v2.bat                 # 전체 v2 빌드 (C++/CUDA + 엄격 스필 감사 + Rust 릴리스)
├── build-ninja.bat              # Windows CUDA sm_86 Ninja 빌드 스크립트 (llama-server + bridge)
├── run-v2.bat                   # 기본 v2 실행 (ampere-turbo.exe --backend auto)
├── run-v2-lazy.bat              # v2 Lazy 로드 실행 (ampere-turbo.exe --lazy --backend auto)
├── AGENTS.md                    # 엔지니어링 인수인계 및 아키텍처 문서
├── SUMMARY.md                   # 누적 마일스톤 및 검증 기록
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
