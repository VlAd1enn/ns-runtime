# Compressed, Paged & Prefix KV-Cache Architecture (`docs/kv-cache-compression.md`)

**Introduced:** `v0.18.0` (Phase IV, Spec §11)  
**Primary Crates:** `nc-attention` (`kv_cache.rs`, `paged_kv.rs`, `gqa.rs`), `nc-cuda` (`ptx_kv_v2.rs`), `nc-model` (`cuda_exec.rs`), `nc-runtime`, `nc-cli` (`--kv-dtype`, `--kv-recent-window`)

---

## 1. Supported KV Storage Formats (CPU + CUDA Graph Safe)

| `--kv-dtype` | Storage Layout per KV Head (`hd`) | Compression vs `F32` (`hd=64` / `hd=128`) | Quality & Recommended Use |
|---|---|---|---|
| `f32` | `hd × 4 B` | `1.00×` | Exact reference baseline. |
| `f16` *(GPU default)* | `hd × 2 B` | `2.00×` | Lossless quality across all tested models (`0.1B–7.6B`). |
| `bf16` | `hd × 2 B` | `2.00×` | Full `FP32` exponent range for high-outlier models. |
| `q8` (`Q8_0`) | `4 B f32 scale + hd × i8` | `3.76×` / `3.88×` | **Recommended high-compression mode.** Verified coherent English & Russian on `Qwen2.5-7B` (`115.5 MiB` vs `448 MiB` FP32 at `ctx=2048`, `36.3 tok/s`) and `RustAI-100M`. |
| `q4` (`Q4_0`) | `4 B f32 scale + (hd/2) × u4` | `7.11×` / `7.53×` | **Outlier-sensitive.** Verified coherent & fastest on `RustAI-100M` (`9.0 MiB` vs `64 MiB`, `1,095.6 tok/s`) and `Qwen2.5-0.5B`; **NOT recommended on `Qwen2.5-3B`/`7B`** where extreme QKV-bias Key activation outliers (`|K| > 100`) collapse 4-bit per-head dynamic range. |

## 2. Mixed-Precision Recent Window (`--kv-recent-window <N>`)

`KvCache::new_with_recent_window` maintains an optional `FP32` ring buffer of the most recent `N` positions alongside the compressed long-context store, preserving exact attention weights for recent local tokens while keeping distant history compressed.

## 3. 8-Warp Flash-Decoding GPU Attention (`ptx_kv_v2.rs`)

Both single-token decode (`nc_gqa_decode_attn_warp_typed`) and batched prefill (`nc_prefill_gqa_attn_typed`) support all 5 KV storage modes (`F32`/`F16`/`BF16`/`Q8_0`/`Q4_0`) natively inside CUDA Graphs:
- Splits the sequence timeline across **8 warps (256 threads)** per query head using online softmax `(m_w, l_w, o_w)` in registers, then merges across warps via shared memory.
- Early-exit register loops for `hd <= 64` and `hd <= 128` avoid wasted instructions.
- On `RustAI-100M Q8` (`RTX 3070M`), upgrading to 8-warp Flash-Decoding with compressed KV boosted decode throughput from `786 → 1,095.6 tok/s` (`P=32`) and `466 → 890.8 tok/s` (`P=128`, **`+91%`**).

## 4. Paged KV-Cache & Prefix Caching (`crates/nc-attention/src/paged_kv.rs`)

- **`PagedKvCache`:** Allocates fixed-size `page_size = 16` token blocks lazily on demand instead of reserving full `max_seq_len` upfront.
- **Copy-on-Write Forking (`Arc::make_mut`):** Multiple sessions sharing a system prompt share physical KV pages zero-copy until divergence, guaranteeing strict cross-session isolation.
- **`PrefixCache`:** Content-addressed prefix block store for multi-turn / shared-system-prompt reuse.
