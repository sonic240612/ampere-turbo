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

> **참고:** 단일 24 GB NVIDIA Ampere GPU(`sm_86`, RTX 3090 / 3090 Ti / A6000)에서 **Muse-Glimmer-1.5-30B**(Unsloth `UD-Q4_K_XL` 및 Meta 공식 `INT4-Q4_K`)를 256K `q8_0` KV 캐시, DFlash-2 투기적 디코딩(Speculative Decoding), 비전(Vision) 입력과 함께 최고 속도로 구동하도록 설계·튜닝되었습니다.

## 왜 Ampere Turbo인가?

- **디코드와 프리필 각각의 최고 경로 결합:** 디코드 구간(`ncol <= 32`)은 `glimmer-turbo`의 저지연 경로(`Q4_U`/`Q4_US` INT4 Tensor Core `mma.sync.aligned.m16n8k64`, L2 가중치 프리페치, DFlash-2 32노드 적응형 드래프트 트리, `smallops` 퓨전)를 그대로 유지하고, 프리필 구간(`ncol >= 64`)은 `Amperite`에서 이식한 공유 메모리 타일링 W4A4/W4A8 GEMM(`ampere_prefill_mul_mat`)으로 라우팅합니다.
- **초장문 프리필 대폭 가속:** 기존 `Q4_US` 디코드 전용 빌드 대비 16K 프리필 **1.79배(`2,623.8 t/s`)**, 240K 프리필 **+38.1%(`1,203.9 t/s`)** 빨라졌으며 240K TTFT를 **76초 단축**했습니다. 정확도(NIAH 5/5, Vision OCR 4/4)도 그대로 유지됩니다.
- **Basalt 스타일 웹 대시보드 & 프록시 내장 (`serve/`):** 외부 패키지 설치 없이 Python 표준 라이브러리만으로 동작하며, 모델 전환·로드/언로드, 실시간 Decode/Prefill 스파크라인, GPU/CPU 텔레메트리, OpenAI 호환 프록시, 요청·추론·툴콜 모니터(`/api-monitor`), 내장 채팅 드로어, Tailscale 원격 모드를 지원합니다.
- **깔끔한 패치 레이어 구조:** 고정된 `llama.cpp` 커밋(`e922afc`) 위에 4개의 독립 패치로 구성되어 추적과 유지보수가 쉽습니다.

---

## 벤치마크

단일 **RTX 3090 (24 GB)**, 전력 제한 **245 W**, Windows x64, CUDA 13, 256K 컨텍스트(GGUF 빌드 `q8_0` KV 캐시), `Muse-Glimmer-1.5-30B-UD-Q4_K_XL` + DFlash-2 드래프터 + Vision `mmproj` 기준 실측 결과입니다.

| 측정 항목 | **Ampere Turbo (W4A4)** | Q4_US (`glimmer-turbo`, 245W) | Amperite NVFP4 (245W) | Amperite INT8 (245W) |
| --- | ---: | ---: | ---: | ---: |
| **단문 5종 평균 Decode** | **175.7 t/s** | 179.5 t/s | 146.8 t/s | 107.0 t/s |
| **16K Prefill / Decode** | **2,623.8** / **328.6 t/s** | 1,462.7 / 265.3 t/s | 2,228.4 / 189.1 t/s | 1,727.1 / 146.4 t/s |
| **32K Prefill / Decode** | **2,439.3** / 238.3 t/s | 1,397.3 / 255.9 t/s | 1,946.2 / 123.7 t/s | 1,587.9 / 140.5 t/s |
| **64K Prefill / Decode** | **2,108.5** / **269.8 t/s** | 1,277.9 / 234.7 t/s | 1,635.1 / 143.2 t/s | 1,381.3 / 79.2 t/s |
| **120K Prefill / Decode** | **1,715.2** / **244.5 t/s** | 1,116.6 / 182.3 t/s | 945.5 / 66.8 t/s | 1,129.8 / 87.9 t/s |
| **240K Prefill / Decode** | **1,203.9** / **197.3 t/s** | 871.8 / 147.8 t/s | 602.7 / 44.0 t/s | 807.0 / 60.0 t/s |
| **240K TTFT** | **200.2 초** | 276.2 초 | 398.9 초 | 297.9 초 |
| **Vision OCR (4/4)** | **2.03 초** | 2.58 초 | 2.41 초 | 3.02 초 |
| **피크 VRAM / 로드 시간** | 22,374 MiB / 12.78 초 | 22,421 MiB / 13.22 초 | 19,319 MiB / 3.58 초 | 19,861 MiB / 3.54 초 |

- **전 구간(16K~240K) Prefill 최고 속도:** `Q4_US` 대비 16K **1.79배**, 240K **+38.1%** 빠르며 240K TTFT를 276.2초에서 **200.2초**로 단축했습니다.
- **장문 Decode 및 정확도 유지:** 16K~240K Cold-Prefix NIAH **5/5 통과**, Vision OCR **4/4(2.03초)** 달성, 240K Decode **197.3 t/s**(`Q4_US` 대비 +33.5%)를 기록했습니다.
- **전력 및 발열 안정성:** 벤치마크 전 구간 평균 전력 **237.8 W**(피크 247.2 W), 피크 온도 **73 °C**, 피크 VRAM **22,374 MiB**로 안정 완주했습니다.

---

## 아키텍처 및 패치 스택

엔진 변경 사항은 모두 `patches/`에 있으며, 고정된 `llama.cpp` 커밋 `e922afc6eaafefa3aafe1ef5a806643171b46841` 위에 순서대로 적용됩니다([`versions.env`](versions.env) 참고).

| 순서 | 패치 파일 | 역할 |
| --- | --- | --- |
| 1 | `patches/glimmer-turbo.patch` | 업스트림 `Q4_U` INT4 Tensor Core 커널, DFlash-2 적응형 드래프트 트리, `smallops` 퓨전 |
| 2 | `patches/glimmer-w8-attn.patch` | 장문 컨텍스트용 선택적 `W=8` 어텐션 스케줄링 (`GLIMMER_ATTN_W8=1`) |
| 3 | `patches/q4-us.patch` | `GGML_TYPE_Q4_US` (`UD-Q4_K_XL` / `Q4_K_M`, 134 B/block) 및 DFlash-2·노름 퓨전 |
| 4 | `patches/ampere-prefill.patch` | Amperite에서 이식한 `sm_86` 공유 메모리 타일링 W4A4/W4A8 프리필 GEMM (256스레드 블록당 `128 × 64`, Q+K+V 및 SwiGLU 퓨전) |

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
| `run-dashboard-tailscale.bat` | `tailscale ip -4`로 Tailscale IP를 자동 감지해 원격 접속용으로 바인딩 |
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
| `GLIMMER_ATTN_W8` | `0` | `1` 설정 시 장문용 `W=8` FlashAttention 스케줄링 활성화 |
| `MODELS` / `MMPROJ_DIR` | `./models` / `./mmproj` | `run.bat`에서 사용할 모델 및 비전 프로젝터 폴더 경로 지정 |

---

## 저장소 구조

```text
ampere-turbo/
├── llama.cpp/                   # ggml-org/llama.cpp @ e922afc 고정 Git 서브모듈
├── .gitmodules                  # 서브모듈 설정 (로컬 패치용 ignore = dirty)
├── patches/
│   ├── glimmer-turbo.patch      # Q4_U INT4 Tensor Core 디코드 + DFlash-2 + smallops
│   ├── glimmer-w8-attn.patch    # 선택적 W=8 장문 어텐션 패치
│   ├── q4-us.patch              # Q4_US (UD-Q4_K_XL / Q4_K_M) 지원
│   └── ampere-prefill.patch     # Amperite 이식 sm_86 W4A4/W4A8 타일링 프리필 GEMM
├── serve/
│   ├── server.py                # 무의존성 웹 대시보드 및 OpenAI 프록시 서버
│   └── web/                     # Basalt 기반 콘솔 UI, 다국어(i18n), marked.js, Geist 폰트
├── ampere_config.example.json   # 배포용 대시보드 설정 템플릿
├── versions.env                 # 고정된 llama.cpp 커밋 및 모델 정보
├── build-ninja.bat              # Windows CUDA sm_86 Ninja 빌드 스크립트
├── run.bat                      # llama-server 직접 실행 스크립트
├── run-dashboard.bat            # 대시보드 + 기본 모델 자동 로드 실행
├── run-dashboard-lazy.bat       # 대시보드 Lazy 로드 실행
├── run-dashboard-tailscale.bat  # Tailscale 원격 대시보드 실행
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
