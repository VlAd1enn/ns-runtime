//! Streaming Rust-native Training Data Pipeline (`ns-data`) for Neural Systems ML.
//!
//! Supports:
//! - [`BinaryTokenDataset`]: memory-mapped `uint16` CPT token streams (e.g. `ru_cpt_train.bin`)
//! - [`SftJsonlDataset`]: pre-tokenized JSONL SFT datasets (`{"input_ids": [...], "labels": [...]}`
//!   matching `rust-ai-5m/data/processed_v32/sft_v32_train_tok.jsonl`) with length-bucketed batching,
//!   right-padding (`PAD=0`, `ignore_index=-100`), causal next-token shifting, and exact
//!   `all_tokens` / `non_pad_tokens` / `supervised_tokens` accounting!
//! - [`PrefetchBatchIter`]: asynchronous bounded background prefetching with resumable [`DataLoaderCursor`].

use std::fmt;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::sync::mpsc;
use std::thread::{self, JoinHandle};

use ns_memory::MmapFile;

mod fingerprint;

/// Error returned by dataset loaders and batch samplers.
#[derive(Debug)]
pub enum DataError {
    Io(std::io::Error),
    Format(String),
}

impl fmt::Display for DataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "data I/O error: {e}"),
            Self::Format(m) => write!(f, "data format error: {m}"),
        }
    }
}

impl std::error::Error for DataError {}

impl From<std::io::Error> for DataError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Resumable dataloader cursor persisted inside checkpoints (`NSK1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DataLoaderCursor {
    pub epoch: u64,
    pub batch_idx: usize,
    pub seed: u64,
}

/// Collated microbatch ready for CPU or CUDA forward/backward execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenBatch {
    /// Micro-batch size (`B`).
    pub bsz: usize,
    /// Sequence length after causal shift (`S`).
    pub seq_len: usize,
    /// Flattened `[B * S]` input token IDs (`u32`).
    pub input_ids: Vec<u32>,
    /// Flattened `[B * S]` next-token target IDs (`i32`, `-100` for masked/padding positions).
    pub targets: Vec<i32>,
    /// Total token positions `B * S` (including padding).
    pub all_tokens: usize,
    /// Non-padding input token positions.
    pub non_pad_tokens: usize,
    /// Active supervised target positions (`target != -100`).
    pub supervised_tokens: usize,
}

impl TokenBatch {
    /// Validate the shape and token accounting of a training batch before
    /// using its counters for masking, gradient normalization or reporting.
    /// The training mask is `-100`; any other negative target is invalid.
    /// Vocabulary and execution-capacity checks also require model context.
    pub fn validate(&self) -> Result<(), DataError> {
        if self.bsz == 0
            || self.seq_len == 0
            || self.bsz.checked_mul(self.seq_len) != Some(self.all_tokens)
            || self.input_ids.len() != self.all_tokens
            || self.targets.len() != self.all_tokens
        {
            return Err(DataError::Format("inconsistent token batch shape".into()));
        }
        if self.non_pad_tokens > self.all_tokens || self.supervised_tokens > self.non_pad_tokens {
            return Err(DataError::Format(
                "inconsistent token batch counters".into(),
            ));
        }
        let mut supervised = 0usize;
        for (i, &target) in self.targets.iter().enumerate() {
            if target == -100 {
                continue;
            }
            if target < 0 {
                return Err(DataError::Format(format!(
                    "invalid negative target {target} at index {i}"
                )));
            }
            // Bounded by targets.len(), so the increment cannot overflow.
            supervised += 1;
        }
        if supervised != self.supervised_tokens {
            return Err(DataError::Format(format!(
                "supervised token count {} does not match {} unmasked targets",
                self.supervised_tokens, supervised
            )));
        }
        Ok(())
    }
}

/// Canonical digest of the actual prepared validation batches (after
/// padding/causal shift), independent from any source path or serialization.
/// Include all dimensions/counters, lengths and IDs/targets in batch order.
/// Useful for verifying that the exact-resume bound validation workload is
/// the same one actually passed to the trainer.
#[must_use]
pub fn token_batches_fingerprint(batches: &[TokenBatch]) -> [u8; 32] {
    let mut h = fingerprint::Sha256::new();
    h.update(b"ns-token-batches-v1\0");
    h.update(&(batches.len() as u64).to_le_bytes());
    for b in batches {
        for n in [
            b.bsz,
            b.seq_len,
            b.all_tokens,
            b.non_pad_tokens,
            b.supervised_tokens,
            b.input_ids.len(),
            b.targets.len(),
        ] {
            h.update(&(n as u64).to_le_bytes());
        }
        for id in &b.input_ids {
            h.update(&id.to_le_bytes());
        }
        for target in &b.targets {
            h.update(&target.to_le_bytes());
        }
    }
    h.finalize()
}

/// Deterministic Fisher-Yates shuffle using SplitMix64 (platform-independent!).
pub fn deterministic_shuffle<T>(slice: &mut [T], seed: u64) {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let n = slice.len();
    for i in (1..n).rev() {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let j = (z as usize) % (i + 1);
        slice.swap(i, j);
    }
}

// =========================================================================
// 1. Memory-mapped uint16 CPT Binary Token Dataset
// =========================================================================

/// Upper source-file length for opt-in deterministic owned CPT snapshots.
pub const EXACT_BINARY_MAX_BYTES: u64 = 128 * 1024 * 1024;

enum BinaryTokenSource {
    Mapped(MmapFile),
    ExactSnapshot { bytes: Box<[u8]>, digest: [u8; 32] },
}
impl fmt::Debug for BinaryTokenSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mapped(m) => f
                .debug_struct("Mapped")
                .field("bytes", &m.as_bytes().len())
                .finish(),
            Self::ExactSnapshot { bytes, digest } => f
                .debug_struct("ExactSnapshot")
                .field("bytes", &bytes.len())
                .field("sha256", &fingerprint::hex(digest))
                .finish(),
        }
    }
}

/// Little-endian uint16 CPT token stream. Both ordinary mmap and exact
/// snapshots validate all source IDs (including the unused tail) at load.
/// Ordinary mmap retains zero-copy access and requires the backing file to
/// remain unchanged while mapped. Exact owned snapshots additionally bind
/// immutable source bytes and are independent of later external file edits.
#[derive(Debug)]
pub struct BinaryTokenDataset {
    source: BinaryTokenSource,
    num_tokens: usize,
    seq_len: usize,
    vocab_size: usize,
}

impl BinaryTokenDataset {
    /// Opens a `uint16` little-endian token stream file via zero-copy mmap.
    /// Scans every source ID and rejects an out-of-vocabulary token, even in
    /// an unscheduled trailing position, without allocating a source-sized
    /// copy. Valid IDs are used verbatim, not reduced modulo the vocabulary.
    /// The caller must keep the backing file immutable while the mapping is
    /// alive; only `load_exact_snapshot` binds owned bytes for exact resume.
    pub fn open<P: AsRef<Path>>(
        path: P,
        seq_len: usize,
        vocab_size: usize,
    ) -> Result<Self, DataError> {
        let required = seq_len
            .checked_add(1)
            .filter(|_| seq_len > 0 && vocab_size > 0)
            .ok_or_else(|| {
                DataError::Format("invalid binary sequence length or vocabulary".into())
            })?;
        let mmap = MmapFile::open(path.as_ref())
            .map_err(|e| DataError::Format(format!("mmap failed: {e}")))?;
        let byte_len = mmap.as_bytes().len();
        if !byte_len.is_multiple_of(2) {
            return Err(DataError::Format(format!(
                "uint16 token file byte length {byte_len} is odd"
            )));
        }
        let num_tokens = byte_len / 2;
        if num_tokens < required {
            return Err(DataError::Format(format!(
                "token stream too short: {num_tokens} tokens < seq_len+1 ({})",
                required
            )));
        }
        Self::validate_ids(mmap.as_bytes(), vocab_size, "CPT")?;
        Ok(Self {
            source: BinaryTokenSource::Mapped(mmap),
            num_tokens,
            seq_len,
            vocab_size,
        })
    }

    /// Both loaders have already checked the byte extent and vocabulary.
    fn validate_ids(bytes: &[u8], vocab_size: usize, source: &str) -> Result<(), DataError> {
        // For a vocabulary spanning the entire u16 range there cannot be an
        // out-of-vocabulary encoded ID. Keep ordinary mmap compatible with
        // larger vocabularies, while exact snapshots retain their existing cap.
        if vocab_size >= 65_536 {
            return Ok(());
        }
        for (i, pair) in bytes.as_chunks::<2>().0.iter().enumerate() {
            let raw = usize::from(u16::from_le_bytes(*pair));
            if raw >= vocab_size {
                return Err(DataError::Format(format!(
                    "{source} token {raw} at index {i} outside vocabulary {vocab_size}"
                )));
            }
        }
        Ok(())
    }

    fn exact_extent(byte_len: u64, seq_len: usize, vocab_size: usize) -> Result<usize, DataError> {
        let required = seq_len
            .checked_add(1)
            .filter(|_| seq_len > 0 && (1..=65_536).contains(&vocab_size))
            .ok_or_else(|| {
                DataError::Format("invalid exact CPT sequence length or u16 vocabulary".into())
            })?;
        if byte_len > EXACT_BINARY_MAX_BYTES {
            return Err(DataError::Format(
                "exact CPT token snapshot exceeds 128 MiB source cap".into(),
            ));
        }
        if !byte_len.is_multiple_of(2) {
            return Err(DataError::Format(
                "exact CPT token source has odd byte length".into(),
            ));
        }
        let bytes = usize::try_from(byte_len)
            .map_err(|_| DataError::Format("exact CPT file size exceeds address space".into()))?;
        if bytes / 2 < required {
            return Err(DataError::Format(
                "exact CPT source needs at least seq_len+1 tokens".into(),
            ));
        }
        Ok(bytes)
    }

    /// Opt-in checked immutable CPT snapshot. Validate declared size before
    /// allocating; read exactly once on the same regular-file handle; refuse
    /// trailing/short/changing extent, validate *every* u16 ID (including the
    /// unused tail), and SHA-256 the actual owned bytes. No modulo remapping.
    /// Later source-file edits cannot affect a loaded snapshot. The digest is
    /// of the bytes actually read, not a claim of OS-atomic reads during
    /// concurrent external in-place writes. Refuse observed metadata changes.
    pub fn load_exact_snapshot<P: AsRef<Path>>(
        path: P,
        seq_len: usize,
        vocab_size: usize,
    ) -> Result<Self, DataError> {
        let mut file = File::open(path.as_ref())?;
        let initial = file.metadata()?;
        if !initial.is_file() {
            return Err(DataError::Format(
                "exact CPT source must be a regular file".into(),
            ));
        }
        let bytes = Self::exact_extent(initial.len(), seq_len, vocab_size)?;
        let mut data = Vec::new();
        data.try_reserve_exact(bytes).map_err(|e| {
            DataError::Format(format!("exact CPT snapshot allocation refused: {e}"))
        })?;
        data.resize(bytes, 0);
        file.read_exact(&mut data)?;
        let mut tail = [0u8; 1];
        if file.read(&mut tail)? != 0 {
            return Err(DataError::Format(
                "exact CPT source grew during snapshot".into(),
            ));
        }
        let after = file.metadata()?;
        if after.len() != initial.len()
            || matches!((initial.modified(),after.modified()),(Ok(a),Ok(b)) if a!=b)
        {
            return Err(DataError::Format(
                "exact CPT source changed during snapshot".into(),
            ));
        }
        Self::validate_ids(&data, vocab_size, "exact CPT")?;
        let num_tokens = bytes / 2;
        let mut h = fingerprint::Sha256::new();
        h.update(b"ns-cpt-dataset-v1\0");
        h.update(&(seq_len as u64).to_le_bytes());
        h.update(&(vocab_size as u64).to_le_bytes());
        h.update(&(num_tokens as u64).to_le_bytes());
        h.update(&data);
        let digest = h.finalize();
        Ok(Self {
            source: BinaryTokenSource::ExactSnapshot {
                bytes: data.into_boxed_slice(),
                digest,
            },
            num_tokens,
            seq_len,
            vocab_size,
        })
    }

    /// Canonical SHA-256 over domain tag, seq_len, vocabulary, token count
    /// (u64LE each), and all actual little-endian token bytes including tail.
    /// Only exact snapshots have a stable content identity; mmap returns None.
    #[must_use]
    pub fn content_fingerprint(&self) -> Option<[u8; 32]> {
        match &self.source {
            BinaryTokenSource::ExactSnapshot { digest, .. } => Some(*digest),
            BinaryTokenSource::Mapped(_) => None,
        }
    }
    #[must_use]
    pub fn content_fingerprint_hex(&self) -> Option<String> {
        self.content_fingerprint().map(|d| fingerprint::hex(&d))
    }
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }
    /// Incomplete trailing next-token positions discarded by complete-chunk
    /// scheduling. These IDs are validated at load, and the bytes remain
    /// part of the exact source digest.
    #[must_use]
    pub const fn remainder_tokens(&self) -> usize {
        (self.num_tokens - 1) % self.seq_len
    }

    #[must_use]
    pub const fn num_tokens(&self) -> usize {
        self.num_tokens
    }

    #[must_use]
    pub const fn num_chunks(&self) -> usize {
        (self.num_tokens - 1) / self.seq_len
    }

    #[inline]
    fn token_at(&self, idx: usize) -> u32 {
        let off = idx * 2;
        let bytes = match &self.source {
            BinaryTokenSource::Mapped(mmap) => mmap.as_bytes(),
            BinaryTokenSource::ExactSnapshot { bytes, .. } => bytes.as_ref(),
        };
        u32::from(u16::from_le_bytes([bytes[off], bytes[off + 1]]))
    }

    /// Reads a single contiguous `[seq_len]` shifted sample starting at token offset `start_tok`.
    pub fn sample_at(&self, start_tok: usize, out_in: &mut Vec<u32>, out_tgt: &mut Vec<i32>) {
        let max_start = self.num_tokens - self.seq_len - 1;
        let st = start_tok.min(max_start);
        for i in 0..self.seq_len {
            out_in.push(self.token_at(st + i));
            out_tgt.push(self.token_at(st + i + 1) as i32);
        }
    }

    /// Lazily collates deterministic shuffled microbatches starting at the
    /// checkpoint cursor. Only the shuffled chunk index is retained, not an
    /// epoch's worth of token buffers. Each successful next consumes one batch.
    #[must_use]
    pub fn iter_epoch_batches(
        &self,
        bsz: usize,
        cursor: DataLoaderCursor,
        max_batches: Option<usize>,
    ) -> BinaryEpochBatches<'_> {
        let n_chunks = self.num_chunks();
        let bsz = bsz.max(1);
        let mut order: Vec<usize> = (0..n_chunks).collect();
        deterministic_shuffle(
            &mut order,
            cursor
                .seed
                .wrapping_add(cursor.epoch.wrapping_mul(1_000_003)),
        );
        let total_batches = n_chunks / bsz;
        let start = cursor.batch_idx.min(total_batches);
        let limit = max_batches.map_or(total_batches, |m| {
            start.saturating_add(m).min(total_batches)
        });
        BinaryEpochBatches {
            dataset: self,
            order,
            bsz,
            next_batch: start,
            end: limit,
        }
    }

    /// Compatibility collector; production consumers should use the lazy iterator.
    #[must_use]
    pub fn build_epoch_batches(
        &self,
        bsz: usize,
        cursor: DataLoaderCursor,
        max_batches: Option<usize>,
    ) -> Vec<TokenBatch> {
        self.iter_epoch_batches(bsz, cursor, max_batches).collect()
    }
}

/// Exact-size lazy cursor over one deterministically shuffled binary epoch.
#[derive(Debug)]
pub struct BinaryEpochBatches<'a> {
    dataset: &'a BinaryTokenDataset,
    order: Vec<usize>,
    bsz: usize,
    next_batch: usize,
    end: usize,
}
impl BinaryEpochBatches<'_> {
    /// Allocated index payload only; not process RSS or mapped dataset size.
    #[must_use]
    pub fn index_storage_bytes(&self) -> usize {
        self.order.capacity().saturating_mul(size_of::<usize>())
    }
}
impl Iterator for BinaryEpochBatches<'_> {
    type Item = TokenBatch;
    fn next(&mut self) -> Option<Self::Item> {
        if self.next_batch == self.end {
            return None;
        }
        let bi = self.next_batch;
        self.next_batch += 1;
        let seq_len = self.dataset.seq_len;
        // This iterator only yields complete batches. bsz*seq_len cannot
        // exceed num_chunks*seq_len <= num_tokens-1; the same bound protects
        // the per-slot offsets and chunk_idx*seq_len below.
        let total = self.bsz * seq_len;
        let mut input_ids = Vec::with_capacity(total);
        let mut targets = Vec::with_capacity(total);
        for slot in 0..self.bsz {
            let chunk_idx = self.order[bi * self.bsz + slot];
            self.dataset
                .sample_at(chunk_idx * seq_len, &mut input_ids, &mut targets);
        }
        Some(TokenBatch {
            bsz: self.bsz,
            seq_len,
            input_ids,
            targets,
            all_tokens: total,
            non_pad_tokens: total,
            supervised_tokens: total,
        })
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.end - self.next_batch;
        (n, Some(n))
    }
}
impl ExactSizeIterator for BinaryEpochBatches<'_> {}
impl std::iter::FusedIterator for BinaryEpochBatches<'_> {}

// =========================================================================
// 2. Pre-tokenized SFT JSONL Dataset (Assistant-Only -100 Loss Mask + Length Bucketing)
// =========================================================================

/// Single pre-tokenized SFT dialog example (`input_ids` & assistant-only `labels` with `-100`).
#[derive(Debug, Clone)]
pub struct SftExample {
    pub input_ids: Vec<u32>,
    pub labels: Vec<i32>,
    pub supervised_tokens: usize,
}

/// Dataset of pre-tokenized SFT dialogs loaded from JSONL (zero third-party JSON crates!).
#[derive(Debug, Clone)]
pub struct SftJsonlDataset {
    pub examples: Vec<SftExample>,
    pub max_seq_len: usize,
    pub pad_id: u32,
    pub ignore_index: i32,
    pub total_tokens: usize,
    pub total_supervised_tokens: usize,
}

impl SftJsonlDataset {
    /// Parses a pre-tokenized JSONL file (`{"input_ids": [...], "labels": [...]}` per line).
    pub fn load<P: AsRef<Path>>(
        path: P,
        max_seq_len: usize,
        pad_id: u32,
        ignore_index: i32,
    ) -> Result<Self, DataError> {
        let cap = max_seq_len
            .checked_add(1)
            .filter(|_| max_seq_len > 0)
            .ok_or_else(|| DataError::Format("invalid SFT sequence length".into()))?;
        let file = File::open(path.as_ref())?;
        let reader = BufReader::with_capacity(256 * 1024, file);
        let mut examples = Vec::new();
        let mut total_tokens = 0usize;
        let mut total_supervised_tokens = 0usize;

        for (line_no, line_res) in reader.lines().enumerate() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut ids = parse_json_int_array(trimmed, "\"input_ids\"")
                .ok_or_else(|| {
                    DataError::Format(format!(
                        "line {}: missing or malformed 'input_ids' array",
                        line_no + 1
                    ))
                })?
                .into_iter()
                .map(u32::try_from)
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| {
                    DataError::Format(format!("line {}: negative input ID", line_no + 1))
                })?;
            let mut labels = parse_json_int_array(trimmed, "\"labels\"").ok_or_else(|| {
                DataError::Format(format!(
                    "line {}: missing or malformed 'labels' array",
                    line_no + 1
                ))
            })?;

            if ids.len() != labels.len() || ids.len() < 2 {
                continue;
            }
            // Truncate to `max_seq_len + 1` so after causal shift `len <= max_seq_len`
            if ids.len() > cap {
                ids.truncate(cap);
                labels.truncate(cap);
            }
            let sup = labels[1..].iter().filter(|&&t| t != ignore_index).count();
            if sup == 0 {
                continue;
            }
            total_tokens = total_tokens
                .checked_add(ids.len() - 1)
                .ok_or_else(|| DataError::Format("SFT token count overflow".into()))?;
            total_supervised_tokens = total_supervised_tokens
                .checked_add(sup)
                .ok_or_else(|| DataError::Format("SFT supervised token count overflow".into()))?;
            examples.push(SftExample {
                input_ids: ids,
                labels,
                supervised_tokens: sup,
            });
        }

        if examples.is_empty() {
            return Err(DataError::Format(
                "SFT JSONL dataset contained zero valid supervised examples".into(),
            ));
        }

        Ok(Self {
            examples,
            max_seq_len,
            pad_id,
            ignore_index,
            total_tokens,
            total_supervised_tokens,
        })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.examples.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.examples.is_empty()
    }

    /// Stable SHA-256 of the actual effective examples and collation
    /// configuration, after load-time truncation/filtering. No file reopen;
    /// formatting-only changes to the source file do not change this digest.
    /// Canonical encoding is the domain tag, then max_seq_len:u64LE,
    /// pad_id:u32LE, ignore_index:i32LE, count:u64LE, and for each row in
    /// loaded order length:u64LE, IDs:u32LE and labels:i32LE.
    #[must_use]
    pub fn content_fingerprint(&self) -> [u8; 32] {
        let mut h = fingerprint::Sha256::new();
        h.update(b"ns-sft-dataset-v1\0");
        h.update(&(self.max_seq_len as u64).to_le_bytes());
        h.update(&self.pad_id.to_le_bytes());
        h.update(&self.ignore_index.to_le_bytes());
        h.update(&(self.examples.len() as u64).to_le_bytes());
        for row in &self.examples {
            h.update(&(row.input_ids.len() as u64).to_le_bytes());
            for id in &row.input_ids {
                h.update(&id.to_le_bytes());
            }
            for label in &row.labels {
                h.update(&label.to_le_bytes());
            }
        }
        h.finalize()
    }

    #[must_use]
    pub fn content_fingerprint_hex(&self) -> String {
        fingerprint::hex(&self.content_fingerprint())
    }

    /// Lazy length-bucketed batch schedule. Stable within-mega-batch sort
    /// and shuffled group permutation exactly match the historical eager
    /// schedule. Only row indices and group IDs are allocated up front;
    /// each next materializes one collated, causally shifted microbatch.
    #[must_use]
    pub fn iter_epoch_batches(
        &self,
        bsz: usize,
        cursor: DataLoaderCursor,
        drop_last: bool,
        pad_multiple: usize,
    ) -> SftEpochBatches<'_> {
        let n = self.examples.len();
        let bsz = bsz.max(1);
        let mut indices: Vec<usize> = (0..n).collect();
        let epoch_seed = cursor
            .seed
            .wrapping_add(cursor.epoch.wrapping_mul(1_000_003));
        deterministic_shuffle(&mut indices, epoch_seed);
        let mega = bsz.saturating_mul(64);
        for chunk in indices.chunks_mut(mega) {
            chunk.sort_by_key(|&idx| self.examples[idx].input_ids.len());
        }
        let count = if drop_last { n / bsz } else { n.div_ceil(bsz) };
        // Shuffling group IDs instead of Vec<Vec<row>> preserves exact group
        // order with no allocation per group.
        let mut group_order: Vec<usize> = (0..count).collect();
        deterministic_shuffle(&mut group_order, epoch_seed.wrapping_add(77));
        let next_group = cursor.batch_idx.min(count);
        SftEpochBatches {
            dataset: self,
            indices,
            group_order,
            bsz,
            pad_multiple,
            next_group,
        }
    }

    /// Compatibility collector; production training can avoid epoch token copies
    /// by consuming the exact-size iterator one accumulation window at a time.
    #[must_use]
    pub fn build_epoch_batches(
        &self,
        bsz: usize,
        cursor: DataLoaderCursor,
        drop_last: bool,
        pad_multiple: usize,
    ) -> Vec<TokenBatch> {
        self.iter_epoch_batches(bsz, cursor, drop_last, pad_multiple)
            .collect()
    }

    /// Collates an explicit slice of example indices into a padded, causally shifted [`TokenBatch`].
    #[must_use]
    pub fn collate_group(&self, indices: &[usize], pad_multiple: usize) -> TokenBatch {
        let bsz = indices.len();
        let max_raw_seq = indices
            .iter()
            .map(|&i| self.examples[i].input_ids.len().saturating_sub(1))
            .max()
            .unwrap_or(1)
            .min(self.max_seq_len);

        let seq_len = if pad_multiple > 1 {
            max_raw_seq
                .div_ceil(pad_multiple)
                .saturating_mul(pad_multiple)
                .min(self.max_seq_len)
        } else {
            max_raw_seq
        }
        .max(1);

        let mut input_ids = vec![self.pad_id; bsz * seq_len];
        let mut targets = vec![self.ignore_index; bsz * seq_len];
        let mut non_pad = 0usize;
        let mut supervised = 0usize;

        for (b, &ex_idx) in indices.iter().enumerate() {
            let ex = &self.examples[ex_idx];
            let valid_len = (ex.input_ids.len() - 1).min(seq_len);
            let off = b * seq_len;
            for t in 0..valid_len {
                input_ids[off + t] = ex.input_ids[t];
                let lbl = ex.labels[t + 1];
                targets[off + t] = lbl;
                non_pad += 1;
                if lbl != self.ignore_index {
                    supervised += 1;
                }
            }
        }

        TokenBatch {
            bsz,
            seq_len,
            input_ids,
            targets,
            all_tokens: bsz * seq_len,
            non_pad_tokens: non_pad,
            supervised_tokens: supervised,
        }
    }
}

/// Exact-size lazy cursor over the deterministic SFT bucket schedule.
/// Dataset example storage is still eager; this avoids extra epoch-sized
/// collated token allocations and per-group Vec allocations.
#[derive(Debug)]
pub struct SftEpochBatches<'a> {
    dataset: &'a SftJsonlDataset,
    indices: Vec<usize>,
    group_order: Vec<usize>,
    bsz: usize,
    pad_multiple: usize,
    next_group: usize,
}
impl SftEpochBatches<'_> {
    /// Allocated row/group index payload (not examples or process RSS).
    #[must_use]
    pub fn index_storage_bytes(&self) -> usize {
        self.indices
            .capacity()
            .saturating_add(self.group_order.capacity())
            .saturating_mul(size_of::<usize>())
    }
}
impl Iterator for SftEpochBatches<'_> {
    type Item = TokenBatch;
    fn next(&mut self) -> Option<Self::Item> {
        let group = *self.group_order.get(self.next_group)?;
        self.next_group += 1;
        let start = group * self.bsz;
        let end = start.saturating_add(self.bsz).min(self.indices.len());
        Some(
            self.dataset
                .collate_group(&self.indices[start..end], self.pad_multiple),
        )
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.group_order.len() - self.next_group;
        (n, Some(n))
    }
}
impl ExactSizeIterator for SftEpochBatches<'_> {}
impl std::iter::FusedIterator for SftEpochBatches<'_> {}

/// Fast zero-dependency extractor for integer arrays inside a JSON object line (e.g. `"input_ids": [1, 2, ...]`).
fn parse_json_int_array(line: &str, key: &str) -> Option<Vec<i32>> {
    let key_pos = line.find(key)?;
    let rest = &line[key_pos + key.len()..];
    let lbracket = rest.find('[')?;
    let after_l = &rest[lbracket + 1..];
    let rbracket = after_l.find(']')?;
    let body = &after_l[..rbracket];

    let mut out = Vec::new();
    let bytes = body.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && !bytes[i].is_ascii_digit() && bytes[i] != b'-' {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let neg = if bytes[i] == b'-' {
            i += 1;
            true
        } else {
            false
        };
        let mut val: i32 = 0;
        let mut has_digit = false;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            val = val
                .saturating_mul(10)
                .saturating_add(i32::from(bytes[i] - b'0'));
            i += 1;
            has_digit = true;
        }
        if has_digit {
            out.push(if neg { -val } else { val });
        }
    }
    Some(out)
}

// =========================================================================
// 3. Asynchronous Bounded Background Prefetcher
// =========================================================================

/// Asynchronous bounded prefetch iterator overlapping CPU collation with GPU compute.
#[derive(Debug)]
pub struct PrefetchBatchIter {
    rx: mpsc::Receiver<TokenBatch>,
    _handle: Option<JoinHandle<()>>,
}

impl PrefetchBatchIter {
    /// Spawns a background prefetch producer pushing batches into a bounded queue of `capacity`.
    pub fn spawn<F>(capacity: usize, producer: F) -> Self
    where
        F: FnOnce(mpsc::SyncSender<TokenBatch>) + Send + 'static,
    {
        let (tx, rx) = mpsc::sync_channel(capacity.max(1));
        let handle = thread::spawn(move || {
            producer(tx);
        });
        Self {
            rx,
            _handle: Some(handle),
        }
    }
}

impl Iterator for PrefetchBatchIter {
    type Item = TokenBatch;
    fn next(&mut self) -> Option<Self::Item> {
        self.rx.recv().ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_sft(n: usize) -> SftJsonlDataset {
        let examples = (0..n)
            .map(|i| {
                let len = 5 + i % 13;
                let ids: Vec<_> = (0..len).map(|j| (1 + i * len + j) as u32).collect();
                let labels = ids
                    .iter()
                    .enumerate()
                    .map(|(j, &id)| if j < 2 { -100 } else { id as i32 })
                    .collect();
                SftExample {
                    input_ids: ids,
                    labels,
                    supervised_tokens: len - 2,
                }
            })
            .collect::<Vec<_>>();
        let total_tokens = examples.iter().map(|e| e.input_ids.len() - 1).sum();
        let total_supervised_tokens = examples.iter().map(|e| e.supervised_tokens).sum();
        SftJsonlDataset {
            examples,
            max_seq_len: 32,
            pad_id: 0,
            ignore_index: -100,
            total_tokens,
            total_supervised_tokens,
        }
    }

    #[test]
    fn lazy_sft_matches_independent_historical_bucket_schedule_and_cursor() {
        let ds = synth_sft(131);
        let cursor = DataLoaderCursor {
            epoch: 3,
            batch_idx: 0,
            seed: 42,
        };
        for drop_last in [true, false] {
            let bsz = 2;
            let mut rows: Vec<_> = (0..ds.len()).collect();
            let epoch_seed = cursor
                .seed
                .wrapping_add(cursor.epoch.wrapping_mul(1_000_003));
            deterministic_shuffle(&mut rows, epoch_seed);
            for chunk in rows.chunks_mut(bsz * 64) {
                chunk.sort_by_key(|&i| ds.examples[i].input_ids.len());
            }
            let mut old_groups = rows
                .chunks(bsz)
                .filter(|c| !drop_last || c.len() == bsz)
                .map(<[usize]>::to_vec)
                .collect::<Vec<_>>();
            deterministic_shuffle(&mut old_groups, epoch_seed.wrapping_add(77));
            let expected: Vec<_> = old_groups.iter().map(|g| ds.collate_group(g, 8)).collect();
            let mut it = ds.iter_epoch_batches(bsz, cursor, drop_last, 8);
            assert_eq!(it.len(), expected.len());
            assert!(
                it.index_storage_bytes() < expected.iter().map(|b| b.all_tokens * 8).sum::<usize>()
            );
            let first = it.next().unwrap();
            assert_eq!(first, expected[0]);
            assert_eq!(it.len(), expected.len() - 1);
            assert_eq!(it.collect::<Vec<_>>(), expected[1..]);
            let mut suffix = ds.iter_epoch_batches(
                bsz,
                DataLoaderCursor {
                    batch_idx: 11,
                    ..cursor
                },
                drop_last,
                8,
            );
            assert_eq!(suffix.len(), expected.len() - 11);
            assert_eq!(suffix.by_ref().collect::<Vec<_>>(), expected[11..]);
            assert_eq!(suffix.next(), None);
            assert_eq!(suffix.next(), None);
            assert_eq!(ds.build_epoch_batches(bsz, cursor, drop_last, 8), expected);
            assert!(
                ds.iter_epoch_batches(
                    bsz,
                    DataLoaderCursor {
                        batch_idx: usize::MAX,
                        ..cursor
                    },
                    drop_last,
                    8
                )
                .next()
                .is_none()
            );
        }
    }

    #[test]
    fn lazy_binary_matches_historical_order_and_overflow_safe_limit() {
        let path = std::env::temp_dir().join(format!(
            "ns-lazy-binary-{}-{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(
            &path,
            (1..=41u16).flat_map(u16::to_le_bytes).collect::<Vec<_>>(),
        )
        .unwrap();
        assert!(BinaryTokenDataset::open(&path, 0, 100).is_err());
        assert!(BinaryTokenDataset::open(&path, usize::MAX, 100).is_err());
        let ds = BinaryTokenDataset::open(&path, 4, 100).unwrap();
        let c = DataLoaderCursor {
            epoch: 2,
            batch_idx: 0,
            seed: 99,
        };
        let mut order: Vec<_> = (0..10).collect();
        deterministic_shuffle(&mut order, 99 + 2 * 1_000_003);
        let expected: Vec<_> = order[..9]
            .chunks(3)
            .map(|ids| {
                let mut x = Vec::new();
                let mut y = Vec::new();
                for &i in ids {
                    ds.sample_at(i * 4, &mut x, &mut y);
                }
                TokenBatch {
                    bsz: 3,
                    seq_len: 4,
                    input_ids: x,
                    targets: y,
                    all_tokens: 12,
                    non_pad_tokens: 12,
                    supervised_tokens: 12,
                }
            })
            .collect();
        let mut it = ds.iter_epoch_batches(3, c, None);
        assert_eq!(it.len(), 3);
        assert_eq!(it.next(), Some(expected[0].clone()));
        assert_eq!(it.len(), 2);
        assert_eq!(it.collect::<Vec<_>>(), expected[1..]);
        let mut resume =
            ds.iter_epoch_batches(3, DataLoaderCursor { batch_idx: 1, ..c }, Some(usize::MAX));
        assert_eq!(resume.by_ref().collect::<Vec<_>>(), expected[1..]);
        assert_eq!(resume.next(), None);
        assert_eq!(resume.next(), None);
        assert_eq!(ds.iter_epoch_batches(3, c, Some(0)).len(), 0);
        drop(ds);
        std::fs::remove_file(path).unwrap();
    }

    fn cpt_test_path(label: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "ns-exact-cpt-{label}-{}-{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    #[test]
    fn exact_cpt_snapshot_identity_includes_unused_tail_and_survives_source_change() {
        let path = cpt_test_path("snapshot");
        let mut tokens = (1..=12u16).collect::<Vec<_>>();
        let write = |v: &[u16]| {
            std::fs::write(
                &path,
                v.iter()
                    .copied()
                    .flat_map(u16::to_le_bytes)
                    .collect::<Vec<_>>(),
            )
            .unwrap()
        };
        write(&tokens);
        let snap = BinaryTokenDataset::load_exact_snapshot(&path, 4, 16).unwrap();
        assert_eq!(
            snap.content_fingerprint_hex().as_deref(),
            Some("8e53a0ea74485773198026a69fb54d7ba0b8b3ac7a1661db4a5bea41a238e1ae")
        );
        assert_eq!(
            (
                snap.seq_len(),
                snap.vocab_size(),
                snap.num_chunks(),
                snap.remainder_tokens()
            ),
            (4, 16, 2, 3)
        );
        let cursor = DataLoaderCursor {
            epoch: 3,
            batch_idx: 0,
            seed: 42,
        };
        let expected = snap.build_epoch_batches(1, cursor, None);
        let legacy = BinaryTokenDataset::open(&path, 4, 16).unwrap();
        assert!(legacy.content_fingerprint().is_none());
        assert_eq!(legacy.build_epoch_batches(1, cursor, None), expected);
        drop(legacy);
        // Change just the unused tail: identical consumed batches, different identity.
        tokens[11] = 13;
        write(&tokens);
        let tail_changed = BinaryTokenDataset::load_exact_snapshot(&path, 4, 16).unwrap();
        assert_ne!(
            tail_changed.content_fingerprint(),
            snap.content_fingerprint()
        );
        assert_eq!(tail_changed.build_epoch_batches(1, cursor, None), expected);
        // Change a consumed token, then remove the source; original owned
        // snapshot still emits exactly the old tokens and unchanged digest.
        tokens[0] = 14;
        write(&tokens);
        let changed = BinaryTokenDataset::load_exact_snapshot(&path, 4, 16).unwrap();
        assert_ne!(changed.build_epoch_batches(1, cursor, None), expected);
        std::fs::remove_file(path).unwrap();
        assert_eq!(snap.build_epoch_batches(1, cursor, None), expected);
        assert_eq!(
            snap.content_fingerprint_hex().as_deref(),
            Some("8e53a0ea74485773198026a69fb54d7ba0b8b3ac7a1661db4a5bea41a238e1ae")
        );
    }

    #[test]
    fn strict_exact_cpt_extent_and_full_token_validation() {
        assert!(BinaryTokenDataset::exact_extent(EXACT_BINARY_MAX_BYTES + 2, 4, 16).is_err());
        assert!(BinaryTokenDataset::exact_extent(11, 4, 16).is_err());
        assert!(BinaryTokenDataset::exact_extent(12, usize::MAX, 16).is_err());
        assert!(BinaryTokenDataset::exact_extent(12, 4, 0).is_err());
        assert!(BinaryTokenDataset::exact_extent(12, 4, 65_537).is_err());
        let path = cpt_test_path("invalid");
        let bad = [1u16, 2, 3, 4, 5, 16]; // ID16 in the intentionally unconsumed tail.
        std::fs::write(
            &path,
            bad.into_iter()
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        assert!(BinaryTokenDataset::load_exact_snapshot(&path, 4, 16).is_err());
        let err = BinaryTokenDataset::open(&path, 4, 16).unwrap_err();
        assert!(
            matches!(err, DataError::Format(ref m) if m.contains("token 16 at index 5 outside vocabulary 16"))
        );
        std::fs::write(&path, [0u8; 11]).unwrap();
        assert!(BinaryTokenDataset::load_exact_snapshot(&path, 4, 16).is_err());
        std::fs::write(&path, [0u8; 8]).unwrap();
        assert!(BinaryTokenDataset::load_exact_snapshot(&path, 4, 16).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn ordinary_cpt_rejects_all_oov_positions_without_changing_valid_ids() {
        let path = cpt_test_path("ordinary-vocabulary");
        let write = |v: &[u16]| {
            std::fs::write(
                &path,
                v.iter()
                    .copied()
                    .flat_map(u16::to_le_bytes)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        };
        let valid = [0u16, 15, 2, 3, 4, 0, 15];
        write(&valid);
        let mapped = BinaryTokenDataset::open(&path, 4, 16).unwrap();
        let exact = BinaryTokenDataset::load_exact_snapshot(&path, 4, 16).unwrap();
        assert_eq!(mapped.num_chunks(), 1);
        assert_eq!(mapped.remainder_tokens(), 2);
        let batch = mapped
            .iter_epoch_batches(1, DataLoaderCursor::default(), None)
            .next()
            .unwrap();
        assert_eq!(batch.input_ids, [0, 15, 2, 3]);
        assert_eq!(batch.targets, [15, 2, 3, 4]);
        batch.validate().unwrap();
        assert_eq!(
            exact.build_epoch_batches(1, DataLoaderCursor::default(), None),
            [batch],
        );
        assert!(mapped.content_fingerprint().is_none());
        drop(mapped);
        // Input, shifted target at the end of the last complete chunk, and
        // unused tail. All are subject to the same full-source vocabulary.
        for index in [0, 4, 6] {
            let mut bad = valid;
            bad[index] = 16;
            write(&bad);
            let marker = format!("token 16 at index {index} outside vocabulary 16");
            for result in [
                BinaryTokenDataset::open(&path, 4, 16),
                BinaryTokenDataset::load_exact_snapshot(&path, 4, 16),
            ] {
                assert!(matches!(result, Err(DataError::Format(m)) if m.contains(&marker)));
            }
        }
        write(&[0, u16::MAX]);
        assert!(BinaryTokenDataset::open(&path, 1, 65_535).is_err());
        for vocabulary in [65_536, 65_537] {
            let ds = BinaryTokenDataset::open(&path, 1, vocabulary).unwrap();
            let mut x = Vec::new();
            let mut y = Vec::new();
            ds.sample_at(0, &mut x, &mut y);
            assert_eq!(x, [0]);
            assert_eq!(y, [65_535]);
        }
        assert!(BinaryTokenDataset::load_exact_snapshot(&path, 1, 65_536).is_ok());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn collator_counts_real_shifted_labels_without_treating_zero_as_padding() {
        let path = cpt_test_path("real-collator");
        std::fs::write(
            &path,
            r#"{"input_ids":[0,1,2],"labels":[-100,-100,2]}
{"input_ids":[4,0],"labels":[-100,0]}"#,
        )
        .unwrap();
        let data = SftJsonlDataset::load(&path, 8, 0, -100).unwrap();
        let b = data.collate_group(&[0, 1], 4);
        b.validate().unwrap();
        assert_eq!(b.input_ids, [0, 1, 0, 0, 4, 0, 0, 0]);
        assert_eq!(b.targets, [-100, 2, -100, -100, 0, -100, -100, -100]);
        assert_eq!(
            (b.all_tokens, b.non_pad_tokens, b.supervised_tokens),
            (8, 3, 2)
        );
        std::fs::write(&path, r#"{"input_ids":[-1,2],"labels":[-100,2]}"#).unwrap();
        assert!(SftJsonlDataset::load(&path, 8, 0, -100).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn token_batch_validates_actual_supervision_and_shape() {
        let valid = TokenBatch {
            bsz: 1,
            seq_len: 4,
            // Zero is a valid ID and not by itself evidence of a padded slot.
            input_ids: vec![0, 5, 6, 0],
            targets: vec![5, -100, 4, -100],
            all_tokens: 4,
            non_pad_tokens: 3,
            supervised_tokens: 2,
        };
        valid.validate().unwrap();
        for false_count in [0, 1, 3] {
            let mut malformed = valid.clone();
            malformed.supervised_tokens = false_count;
            assert!(
                matches!(malformed.validate(), Err(DataError::Format(m)) if m.contains("unmasked targets"))
            );
        }
        let mut malformed = valid.clone();
        malformed.targets[0] = -1;
        assert!(malformed.validate().is_err());
        let mut malformed = valid.clone();
        malformed.non_pad_tokens = 1;
        assert!(malformed.validate().is_err());
        let mut malformed = valid.clone();
        malformed.non_pad_tokens = 5;
        assert!(malformed.validate().is_err());
        let mut malformed = valid.clone();
        malformed.bsz = usize::MAX;
        assert!(malformed.validate().is_err());
        let mut malformed = valid.clone();
        malformed.input_ids.pop();
        assert!(malformed.validate().is_err());
        let mut malformed = valid.clone();
        malformed.targets.pop();
        assert!(malformed.validate().is_err());
        let mut masked = valid;
        masked.targets.fill(-100);
        masked.supervised_tokens = 0;
        masked.validate().unwrap();
        masked.supervised_tokens = 1;
        assert!(masked.validate().is_err());
        let empty = TokenBatch {
            bsz: 0,
            seq_len: 1,
            input_ids: Vec::new(),
            targets: Vec::new(),
            all_tokens: 0,
            non_pad_tokens: 0,
            supervised_tokens: 0,
        };
        assert!(empty.validate().is_err());
    }

    #[test]
    fn prepared_validation_batch_fingerprint_known_answer_and_mask() {
        let b = TokenBatch {
            bsz: 1,
            seq_len: 2,
            input_ids: vec![1, 2],
            targets: vec![-100, 3],
            all_tokens: 2,
            non_pad_tokens: 2,
            supervised_tokens: 1,
        };
        let x = token_batches_fingerprint(std::slice::from_ref(&b));
        assert_eq!(
            fingerprint::hex(&x),
            "0f6b82897814527acb4c6f2a115a382ea2ebf7b08e1bc2ed91f4a60947123458"
        );
        let mut c = b.clone();
        c.targets[0] = 4;
        assert_ne!(token_batches_fingerprint(&[c]), x);
        let mut c = b.clone();
        c.non_pad_tokens = 1;
        assert_ne!(token_batches_fingerprint(&[c]), x);
        assert_ne!(token_batches_fingerprint(&[b.clone(), b]), x);
    }

    #[test]
    fn effective_dataset_fingerprint_known_answer_and_mask_order_config() {
        let ds = SftJsonlDataset {
            examples: vec![SftExample {
                input_ids: vec![1, 5, 7, 6],
                labels: vec![-100, -100, 7, 6],
                supervised_tokens: 2,
            }],
            max_seq_len: 8,
            pad_id: 0,
            ignore_index: -100,
            total_tokens: 3,
            total_supervised_tokens: 2,
        };
        assert_eq!(
            ds.content_fingerprint_hex(),
            "cb7a70c9ac6f34fa236119aa919196588ff27c62b97683bc1067aaf38e7ff51d"
        );
        let mut changed = ds.clone();
        changed.examples[0].labels[2] = -100;
        assert_ne!(changed.content_fingerprint(), ds.content_fingerprint());
        let mut changed = ds.clone();
        changed.pad_id = 1;
        assert_ne!(changed.content_fingerprint(), ds.content_fingerprint());
        let ds = synth_sft(3);
        let mut reordered = ds.clone();
        reordered.examples.swap(0, 1);
        assert_ne!(ds.content_fingerprint(), reordered.content_fingerprint());
    }

    #[test]
    fn load_real_sft_v32_and_cpt_datasets_if_present() {
        let sft_candidates = [
            Path::new("../rust-ai-5m/data/processed_v32/sft_v32_train_tok.jsonl"),
            Path::new("../../../rust-ai-5m/data/processed_v32/sft_v32_train_tok.jsonl"),
        ];
        if let Some(p) = sft_candidates.into_iter().find(|c| c.exists()) {
            let ds = SftJsonlDataset::load(p, 1024, 0, -100).unwrap();
            assert_eq!(ds.len(), 13_176);
            assert!(ds.total_supervised_tokens > 3_400_000);
            let batches = ds.build_epoch_batches(
                4,
                DataLoaderCursor {
                    epoch: 0,
                    batch_idx: 0,
                    seed: 3150,
                },
                true,
                8,
            );
            assert_eq!(batches.len(), 13_176 / 4);
            let b0 = &batches[0];
            assert_eq!(b0.bsz, 4);
            assert!(b0.seq_len.is_multiple_of(8) || b0.seq_len == 1024);
            assert!(b0.supervised_tokens > 0 && b0.supervised_tokens <= b0.non_pad_tokens);

            // Resume cursor check: starting at batch_idx=10 produces exact slice [10..]
            let resumed = ds.build_epoch_batches(
                4,
                DataLoaderCursor {
                    epoch: 0,
                    batch_idx: 10,
                    seed: 3150,
                },
                true,
                8,
            );
            assert_eq!(resumed[0], batches[10]);
        }

        let cpt_candidates = [
            Path::new("../rust-ai-5m/data/processed_v3/ru_cpt_train.bin"),
            Path::new("../../../rust-ai-5m/data/processed_v3/ru_cpt_train.bin"),
        ];
        if let Some(p) = cpt_candidates.into_iter().find(|c| c.exists()) {
            let ds = BinaryTokenDataset::open(p, 512, 8192).unwrap();
            assert!(ds.num_tokens() > 20_000_000);
            let batches = ds.build_epoch_batches(
                4,
                DataLoaderCursor {
                    epoch: 0,
                    batch_idx: 0,
                    seed: 42,
                },
                Some(3),
            );
            assert_eq!(batches.len(), 3);
            assert_eq!(batches[0].all_tokens, 2048);
        }
    }

    #[test]
    fn prefetch_iterator_delivers_batches_in_order() {
        let sample = TokenBatch {
            bsz: 2,
            seq_len: 4,
            input_ids: vec![1, 2, 3, 4, 5, 6, 7, 8],
            targets: vec![2, 3, 4, 5, -100, 7, 8, 9],
            all_tokens: 8,
            non_pad_tokens: 8,
            supervised_tokens: 7,
        };
        let expected = vec![sample.clone(), sample.clone(), sample];
        let prod_data = expected.clone();
        let iter = PrefetchBatchIter::spawn(2, move |tx| {
            for b in prod_data {
                if tx.send(b).is_err() {
                    break;
                }
            }
        });
        let got: Vec<_> = iter.collect();
        assert_eq!(got, expected);
    }
}
