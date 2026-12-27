# Training Data Pipeline (`docs/training-data.md`)

`crates/ns-data` implements a zero-dependency, deterministic Rust data pipeline compatible with RustAI's CPT and SFT datasets.

## Supported Dataset Formats

### 1. Memory-Mapped CPT Token Streams (`BinaryTokenDataset`)
- Opens `uint16` little-endian token stream files (`*.bin`, e.g., `pretrain_train.bin`, `ru_cpt_train.bin`) via `ns_memory::MmapFile` without loading the corpus into RAM.
- Supports causal sequence slicing (`input_ids[t] -> targets[t + 1]`), deterministic Fisher-Yates epoch shuffling (`SplitMix64`, cross-platform identical), and cursor-based resume (`DataLoaderCursor { epoch, batch_idx, seed }`).

### 2. Assistant-Only SFT JSONL (`SftJsonlDataset`)
- Zero-dependency streaming JSONL parser reading pre-tokenized records of the form `{"input_ids": [...], "labels": [...]}` (loads all `13,176` dialogs of `sft_v32_train_tok.jsonl` in `0.52 s`).
- Preserves exact `-100` ignore masks for system/user prompt tokens so loss and gradient normalization apply strictly to assistant tokens.
- Implements **Length-Bucketed Mega-Batching** matching RustAI's `BucketBatchSampler`: shuffles indices, sorts within mega-batches (`bsz * 64`) by sequence length to minimize padding waste, pads each microbatch to a configurable multiple (`pad_multiple = 8` for Tensor Core alignment), and deterministically shuffles batch order.

### 3. Background Prefetcher (`PrefetchBatchIter`)
- Runs a dedicated bounded-channel worker thread staging `TokenBatch` structs ahead of GPU consumption (`data_ms < 0.05 ms` measured during live RTX 3070M runs).

## Exact Token Accounting

Every `TokenBatch` tracks three distinct counters (Spec §05 & §13):
- `all_tokens`: `bsz * seq_len` (including padding)
- `non_pad_tokens`: non-padding input token positions
- `supervised_tokens`: active loss positions where `target != -100`
