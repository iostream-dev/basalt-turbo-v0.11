# Basalt Turbo v0.11 — Architecture, Findings & Benchmarks

**`basalt-turbo-v0.11`** is a community performance fork of **[`jesdga95/basalt`](https://github.com/jesdga95/basalt)** (MIT License, based on `v0.11.0` + `upstream/main` @ `cc4911507`), combining forward-ported `sm_120` Blackwell optimizations from **[`huimengya/basalt-5060ti-turbo`](https://github.com/huimengya/basalt-5060ti-turbo)** (MIT License), upstream PRs `#4610` & `#4568`, and new engineering for **64-row tool-grammar speculative copying**, **multi-SM Blackwell generalization**, and **on-demand elastic KV RAM homing**.

> **Quick links:** [All-GPUs Compatibility & Tuning Guide](docs/GPU-GUIDE.md) · [Credits & Attribution](CREDITS.md)

---

## Summary of What This Fork Adds

### 1. 64-Row Linear Copy Verifier — Now Working Under Active Tool Grammars
- **64-row independent linear copy path (`linear_rows = 64`)** for `Qwen4-35B-A3B` (`qwen4exp`) on single-GPU Blackwell (`sm_120`/`sm_121`):
  - Two-tile GDN recurrence carry & fused 1..64-row `gdn_commit_linear` (`gdn_window.cu` / `gdn_commit.cuh`).
  - 512-entry device-planned MoE routing (`dec_moe`) and 64-query live-block QSA scoring.
  - 64-row `i8p`-native INT8 MMA LM head (`w8a8_vhead_full`) with exact-logit skip on wide redraws.
  - Single-grid dual shared-expert INT8 tiling (`I8Pair`, `native_i8row_tiles`).
  - Prompt-edit resumption, continuation splicing, quadratic numeric series drafting (both greedy `temp=0` and sampled), and `solo_prompt_tail` folding.
- **New: Tool-Grammar Wide Copies (`src/program/serve/slot_window.cpp`):**
  - Previously, both upstream Basalt and `basalt-5060ti-turbo` disabled 16/32/64-row copies whenever a grammar was active — blocking wide copies on tool-calling agent sessions (where a JSON/tool grammar remains active for the whole reply).
  - This fork validates wide copies and splices against `Guard::refine_drafts(..., allow_append=false, allow_extend=false)` and rounds any pruned length down to a legal tile width via `SuffixDrafter::copy_tile()` (`64 -> 32 -> 16 -> fallback`), unlocking **2,000+ tok/s** directly inside structured `write_file` / file-edit tool calls while staying **100% bit-exact** with `--spec 0`.
- **New: `script-filter: "auto"` Wide-Copy Support:**
  - Removed the gate that blocked 64-row copies when `script-filter: "auto"` was active; the post-window `ScriptGuard` check & `resample_row` path works cleanly on rows `0..63`.

### 2. Generalized Blackwell `sm_120` Kernels (Every RTX 50-Series SM Count)
- **Bit-exact double-buffered TMA `mid_chain` (`OUT_DB`, `cch1_loc = cch0 ^ 2`)** generalized beyond hardcoded `sms == 36` (RTX 5060 Ti) so **every Blackwell SM count** (RTX 5060, 5060 Ti, 5070, 5070 Ti, 5080, 5090, RTX PRO Blackwell) gets full `qkv-first` and `OUT_DB` scheduling.
- **PR `#4610` Window GEMM upgrade:** Faster 25–32 row NVFP4 64-row block kernels and MXFP8 planes support.
- **DFlash 2 On-Load NVFP4 Repacking + 81K Solo Draft Vocab:** Repacks DFlash 2 `Q8_0` projections to `NVFP4_PLANES` on load, reclaiming **`~112.5 MiB` of VRAM** (~67 extra resident GPU experts on 16 GB cards) while doubling the solo draft vocabulary from 40K to 81,920 tokens.
- **Async Pipeline Overlap:** 1-round-earlier RAM->GPU adaptive prefetch, `rank_ahead()` overlapped behind DFlash 2, async pinned `d_hist` staging, and single-byte BPE fast-path tokenization.

### 3. System RAM & Windows WDDM Memory Engineering
- **`--prompt-lend-ram-mib N` / `--no-prompt-lend-ram`:** Bounds how much system RAM is pinned to mirror GPU expert slots borrowed during long prefills — preventing 32 GB machines from exhausting Windows WDDM's non-local host VMM budget or thrashing the OS pagefile.
- **On-Demand Elastic KV-Tail RAM Homes (`kv.cpp`, `memory.cpp`, `expert_source_homes.cpp`):**
  - Instead of pre-pinning `2.75 GiB` of RAM at startup for the 1,670 GPU slots only evicted near 200K–400K context, evicted GPU experts are copied GPU->RAM **on demand** right before elastic KV shrinks the cache (gracefully falling back to file reads if RAM is tight, never failing KV growth) and automatically released/reclaimed (`cudaFreeHost`) when context shrinks.
- **Reuse-Adaptive RAM Eviction (PR `#4568`):** Protects repeatedly hit experts from thrashing out of RAM under tight budgets.

### 4. Serve Reliability & Zero-Overhead Diagnostics
- **O(1) Rolling N-Gram Thinking-Loop Breaker (`--thinking-loop-ngram` / `--thinking-loop-ngram-repeats`):** Breaks verbatim repetitive reasoning loops (`32` tokens x `4` repeats recommended) without false-tripping on code paths, JSON, or disassembly.
- **Qwen4 `reasoning_ban` (`<think>`):** Prevents reopening a thinking block after forced wrap-up.
- **Auto Cold-Prompt Continuation Logger (`request_restore.cpp`):** Automatically logs `prompt continuation` (shared ID prefix length vs eligible held tokens) whenever a prompt `>= 8,192` tokens reuses `< 50%`, making client cache-busting bugs immediately visible.
- **Sync Loan Refill Diagnostics (`prompt_read.cpp`):** Logs refill duration, SSD-read slot count, and why async background return was skipped whenever synchronous prompt-loan refill takes `>= 20 ms` or reads from SSD.

---

## Verified Benchmarks

All benchmarks below were measured on an **RTX 5070 Ti (16 GB VRAM) with 32 GB system RAM**, running `Qwen4-35B-A3B-NVFP4` (`kv=nvfp4`, `spec=32`, `max-context=409600`, `script-filter=auto`, `prompt-lend-ram-mib=3072`, single slot).

### Headline Edit & Tool-Call Throughput

| Workload | Stock `v0.11.0` (`nvfp4`, `spec=32`) | `basalt-turbo-v0.11` | Speedup |
|---|---:|---:|---:|
| **Tool-Call `write_file` Edit (40 functions, 3,857 tok, active JSON tool grammar)** | *~700 t/s cap (8-row)* | **`1,789 t/s` cold / `2,437.6 t/s` warm** | **~3.5x** |
| **Plain File Surgical Edit (`CODE_EDIT_40`, 3,825 tok, `script-filter=auto`)** | *~780 t/s* | **`2,135.5 t/s` sustained (`2,789 t/s` peak)** | **~2.7x** |
| **Multi-turn 10-Page Next.js + TS + JSON Build (~27,500 tok @ 58K–87K ctx)** | — | **87s total** (`306–335 t/s` prose JSON, `485 t/s` TS, **`554.8 t/s`** across 10 routes, `0.0–0.1s` TTFT) | — |

### 12-Task Suite vs Stock `v0.11.0` (`kv=nvfp4`, `spec=32`, 400K ctx)

| Task | `v0.11.0` Decode | `turbo-v0.11` Decode | Decode Delta | `v0.11.0` TTFT | `turbo-v0.11` TTFT | Free RAM (`v0.11` -> `turbo`) |
|---|---:|---:|---:|---:|---:|---:|
| `code-edit-copy` | `783.4 t/s` | **`1,193.3–1,257.3 t/s`** | **+52% to +60%** | `0.21s` | **`0.18s`** | `4.89 -> 6.50 GB` |
| `prose` | `247.6 t/s` | **`275.4 t/s`** | **+11.2%** | `0.10s` | **`0.08s`** | `4.88 -> 6.56 GB` |
| `code-ts` | `451.9 t/s` | **`485.3–510.5 t/s`** | **+7.4% to +13.0%** | `0.11s` | **`0.09s`** | `4.88 -> 6.55 GB` |
| `ctx-16k` (Needle PASS) | `329.0 t/s` | `313.4 t/s` | `-4.7%` | `0.94s` | **`0.88s`** *(async!)* | `4.84 -> 6.45 GB` |
| `ctx-38k` (Needle PASS) | `354.8 t/s` | **`366.3 t/s`** | **+3.2%** | `2.01s` | `2.51s` | `4.75 -> 3.72 GB` |
| `ctx-64k` (Needle PASS) | `328.2 t/s` | **`395.6 t/s`** | **+20.5%** | `3.58s` | `3.61s` | `3.27 -> 1.64 GB` |
| `ctx-128k` (Needle PASS) | `319.9 t/s` | **`367.1 t/s`** | **+14.8%** | `6.51s` | `6.66s` | `3.16 -> 3.23 GB` |
| `ctx-200k` (Needle PASS) | `307.6 t/s` | **`329.6 t/s`** | **+7.2%** | `10.71s` | `11.44s` | `1.93 -> 3.63 GB` |

*Long-context Needle retrieval: **5/5 PASS** across 16K, 38K, 64K, 128K, and 200K (`97.7–98.9%` GPU expert cache hit rate).*

---

## Key Engineering Findings

1. **Why real coding-agent tool sessions missed 64-row copies before:**
   In tool-enabled chat completions, a grammar (`sl.guard`) stays active for the entire reply (including thinking, prose, and `<parameter=...>` file bodies). Guarding wide copies with `!sl.guard` disabled wide copies on ~97% of real tool-calling traffic. Validating prepared wide copies with `Guard::refine_drafts` + `SuffixDrafter::copy_tile` fixes this cleanly and stays bit-exact.
2. **SM-count generalization is mandatory for 5070 / 5070 Ti / 5080 / 5090:**
   Hardcoding `sms == 36` in `mid_chain` excluded every Blackwell GPU except the RTX 5060 Ti. Removing that check and verifying grid sizes `16..70+` unlocks full `OUT_DB` TMA double-buffering across the entire RTX 50 lineup.
3. **Why `hc_fused` 2-CTA was dropped:**
   `Qwen4-35B-A3B-NVFP4` uses FP8 hyper-connections (`hc_fp8_mix`), so the 2-CTA `hc_fused_read_a3b` path was dead code (~540 lines) and was reverted for maintainability.
4. **Windows 32 GB RAM + 16 GB Blackwell WDDM ceiling:**
   Under Windows WDDM, total CUDA-pinned host memory is capped by the DXGI non-local budget (~11.2–14.8 GiB on a 32 GB host). Pre-pinning both a large prompt-lend mirror and a 2.75 GiB 400K KV-tail reserve exceeds the host VMM ceiling and can fail CUDA stream creation. Using on-demand KV-tail homing + `prompt-lend-ram-mib: 3072` keeps total pinned RAM at **`9.53 GiB`** (`7.30 GiB` free at idle, `3.63 GiB` free at 200K) while backing `1,816` tail slots — enough for **100% async background return on 16K cold prefills** (0 SSD reads) and zero SSD misses on KV growth up to 409K.
5. **Cold prefill latency at 38K–200K is dominated by unbacked prompt-loan refill:**
   Our `prompt_read.cpp` diagnostic measured exact synchronous refill overhead: `0 ms` blocking at 16K (async), `608 ms` at 38K (`1,584` SSD reads), `557 ms` at 64K (`2,368` SSD reads), `430 ms` at 128K (`1,893` SSD reads), and `1,173 ms` at 200K (`2,804` SSD reads). On **64 GB+ RAM** machines, leaving `prompt-lend-ram-mib` unset eliminates those SSD refills completely.
6. **VRAM tradeoff of 64-row vs 32-row verifier buffers:**
   Raising the solo copy verifier from 8 rows (`117.7 MiB`) to 64 rows (`376.2 MiB`) uses `~258 MiB` more VRAM (~150 expert slots on 16 GB cards). On workloads dominated by file edits, quoting, refactoring, and structured tool calls, 64 rows is a massive win; on 8–12 GB cards or pure creative-writing workloads, switching `o.linear_rows = 32` in `src/models/qwen4exp/load/weights.cpp` saves `~148 MiB` (~88 expert slots).

---

## Verification Matrix

| Suite | Result |
|---|---|
| `gdn_copy_parity` (GPU) | **PASS** — `gate=0` & `gate=1` T64 vs 4x16, kept rows `0..64`, max abs/rel error `0` across 30 layers |
| `linear_route_parity` (GPU) | **PASS** — 90 serial CPU plans & split GPU publications (`1..64` rows) |
| `i8p_head_parity` (GPU) | **PASS** — includes 32-row and 64-row `w8a8_vhead_full` bitwise parity vs `i8p_head` |
| `window_gemm_parity` (GPU) | **PASS** — PR `#4610` NVFP4 & MXFP8 window GEMMs |
| `mid_chain_parity --a3b-parity` (GPU) | **PASS** — 340 launches bitwise across grids `16..70` SMs (`OUT_DB` enabled) |
| SASS PDL order audit (`cuobjdump`) | **PASS** — 508 CUDA kernels scanned; 0 violations on all modified/new kernels |
| Python `serve/tests/` (`pytest`) | **97/97 PASS** (including `test_thinking_loop_ngram.py` & `test_sse_burst_drain.py`) |
| C++ host & grammar unit tests (`ctest`) | **PASS** (`grammar_tests` w/ 4 wide-copy cases, `serving_session_test`, `reply_rows_test`, `script_guard_test`, `tier_policy_test`, `loan_moves_test`) |
| `--reproducible` bit-exact (`spec=0` vs `spec=32`) | **100% BIT-EXACT** on plain 2,200-token edits (`script-filter=auto`, `dl=51.2`) **and** 3,372-token `write_file` tool calls (`dl=45.6`, `acc=97%`) |
