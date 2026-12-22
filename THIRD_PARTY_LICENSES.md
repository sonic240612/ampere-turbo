# Third-Party Licenses & Attributions

`ampere-turbo` builds upon and incorporates code, kernel designs, and web assets from the following open-source projects. All original copyright notices and license terms are preserved.

---

## 1. llama.cpp / ggml
- **Repository:** https://github.com/ggml-org/llama.cpp
- **Pinned Commit:** `e922afc6eaafefa3aafe1ef5a806643171b46841`
- **Role in ampere-turbo:** Core C/C++ and CUDA inference runtime (`llama-server`, GGUF loader, FlashAttention, speculative decoding framework).
- **License:** MIT License — Copyright (c) 2023–2026 The ggml authors (full text in [`LICENSE.llama.cpp`](LICENSE.llama.cpp)).

## 2. glimmer-turbo
- **Repository:** https://github.com/NevermindNilas/glimmer-turbo
- **Role in ampere-turbo:** Base patch stack (`patches/glimmer-turbo.patch`), `Q4_U` INT4 Tensor Core decode kernels (`mma.sync.aligned.m16n8k64`), L2 weight prefetching, DFlash-2 adaptive draft tree, and `smallops` norm/attention fusion.
- **License:** MIT License — Copyright (c) 2026 The glimmer-turbo authors (see [`LICENSE`](LICENSE)).

## 3. Amperite
- **Repository:** https://github.com/Artiik373/amperite
- **Role in ampere-turbo:** `sm_86` shared-memory tiled INT4 Tensor Core prefill GEMM architecture (`ampere_prefill_mul_mat`) adapted into `patches/ampere-prefill.patch` for `Q4_U` and `Q4_US` GGUF weights.
- **License:** MIT License — Copyright (c) 2026 Jesús Gulfo and Amperite contributors (`Artiik373` et al.).

## 4. Basalt
- **Repository:** https://github.com/jesdga95/basalt
- **Role in ampere-turbo:** Web console UI design, frontend assets (`serve/web/`), i18n bundles, and OpenAI-compatible dashboard/proxy architecture adapted in `serve/server.py`.
- **License:** MIT License — Copyright (c) 2026 Jesús Gulfo.

## 5. marked
- **Repository:** https://github.com/markedjs/marked
- **Version / File:** v18.4.1 (`serve/web/marked.js`)
- **Role in ampere-turbo:** Client-side Markdown renderer for the built-in web chat drawer.
- **License:** MIT License — Copyright (c) 2018–2026 MarkedJS; Copyright (c) 2011–2018 Christopher Jeffrey.

## 6. Geist & Geist Mono Fonts
- **Repository:** https://github.com/vercel/geist-font
- **Files:** `serve/web/fonts/geist-latin-wght.woff2`, `serve/web/fonts/geist-mono-latin-wght.woff2`
- **Role in ampere-turbo:** Typography for the web dashboard UI.
- **License:** SIL Open Font License, Version 1.1 — Copyright 2024 The Geist Project Authors (full text in [`serve/web/fonts/OFL.txt`](serve/web/fonts/OFL.txt)).
