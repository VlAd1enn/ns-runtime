//! Exact Greedy Speculative Decoding (`ns-runtime::speculative`, Phase IV Spec §20).
//!
//! Uses a lightweight `draft` model to propose `K` lookahead tokens and verifies them against
//! the `target` model with exact acceptance/rejection and KV-cache rollback (`Session::truncate_kv`).
//!
//! **Correctness Guarantee:** Greedy speculative decoding produces **100% bit-exact identical
//! token sequences** to standard non-speculative greedy decoding on the target model!

use std::time::Instant;

use ns_core::{GenerationConfig, RuntimeError};
use ns_memory::process_memory_info;
use ns_sampling::StopSequenceFilter;
use ns_tokenizer::{PromptMode, StreamingDetokenizer};

use crate::session::{CancellationToken, GenerationResult, GenerationStats, Session};

/// Configuration for speculative draft-and-verify decoding.
#[derive(Debug, Clone, Copy)]
pub struct SpeculativeConfig {
    /// Number of candidate tokens proposed by the draft model per verification step (`1..=16`).
    pub draft_k: usize,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self { draft_k: 4 }
    }
}

/// Detailed acceptance and verification metrics for one speculative generation call.
#[derive(Debug, Clone, Copy, Default)]
pub struct SpeculativeStats {
    pub draft_k: usize,
    pub draft_tokens_proposed: usize,
    pub draft_tokens_accepted: usize,
    pub bonus_tokens_accepted: usize,
    pub verification_rounds: usize,
    pub acceptance_rate: f64,
    pub mean_tokens_per_round: f64,
    pub draft_ms: f64,
    pub verify_ms: f64,
}

/// Output of [`SpeculativeDecoder::generate`], combining standard [`GenerationResult`] with
/// speculative acceptance telemetry.
#[derive(Debug, Clone)]
pub struct SpeculativeResult {
    pub result: GenerationResult,
    pub spec_stats: SpeculativeStats,
}

/// Stateless orchestrator driving exact greedy speculative decoding across an isolated
/// `(target, draft)` pair of [`Session`]s sharing a compatible tokenizer vocabulary.
#[derive(Debug, Default)]
pub struct SpeculativeDecoder;

impl SpeculativeDecoder {
    /// Runs exact greedy speculative decoding on a formatted text prompt.
    #[allow(clippy::too_many_arguments)]
    pub fn generate<F>(
        target: &mut Session,
        draft: &mut Session,
        prompt: &str,
        mode: PromptMode,
        system_override: Option<&str>,
        gen_cfg: &GenerationConfig,
        spec_cfg: SpeculativeConfig,
        cancel: Option<&CancellationToken>,
        mut on_chunk: F,
    ) -> Result<SpeculativeResult, RuntimeError>
    where
        F: FnMut(&str) -> bool,
    {
        let target_model = target.model().clone();
        let tok = target_model.tokenizer();
        let max_ctx = target.max_context().min(draft.max_context());
        let (prompt_ids, default_stops) = match mode {
            PromptMode::Chat => {
                let max_prompt = max_ctx
                    .saturating_sub(gen_cfg.max_tokens.min(max_ctx / 2))
                    .max(64);
                tok.build_chat_prompt(system_override, &[], prompt, max_prompt)
            }
            PromptMode::Complete => tok.build_complete_prompt(prompt),
            PromptMode::Fim => tok.build_fim_prompt(prompt, ""),
        };
        let mut stop_ids = default_stops;
        for &sid in &gen_cfg.stop_token_ids {
            if !stop_ids.contains(&sid) {
                stop_ids.push(sid);
            }
        }
        let stop_seqs = if mode == PromptMode::Chat {
            gen_cfg.stop_sequences.clone()
        } else {
            Vec::new()
        };

        Self::generate_from_token_ids(
            target,
            draft,
            &prompt_ids,
            &stop_ids,
            stop_seqs,
            gen_cfg,
            spec_cfg,
            cancel,
            &mut on_chunk,
        )
    }

    /// Exact greedy speculative decoding from pre-tokenized `prompt_ids`.
    ///
    /// Guarantees **100% exact token-ID equivalence** with standard greedy decoding on `target`!
    /// Compressed KV-caches with an FP32 recent window are rejected because
    /// speculative rollback cannot restore evicted exact values.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_from_token_ids<F>(
        target: &mut Session,
        draft: &mut Session,
        prompt_ids: &[u32],
        stop_ids: &[u32],
        stop_sequences: Vec<String>,
        gen_cfg: &GenerationConfig,
        spec_cfg: SpeculativeConfig,
        cancel: Option<&CancellationToken>,
        on_chunk: &mut F,
    ) -> Result<SpeculativeResult, RuntimeError>
    where
        F: FnMut(&str) -> bool,
    {
        if prompt_ids.is_empty() {
            return Err(RuntimeError::InvalidConfig(
                "speculative decoding requires non-empty prompt_ids".into(),
            ));
        }
        let max_ctx = target.max_context().min(draft.max_context());
        if prompt_ids.len() >= max_ctx {
            return Err(RuntimeError::InvalidConfig(format!(
                "prompt length {} exceeds shared max_ctx {max_ctx}",
                prompt_ids.len()
            )));
        }
        // A rejected lookahead can evict exact recent FP32 rows that belong
        // to the retained prefix. Truncation only clears future tags; it cannot
        // reconstruct those rows from compressed storage. Refuse this mode
        // before either session is mutated rather than promising exact greedy
        // parity after a lossy rollback.
        if [target.model(), draft.model()].iter().any(|model| {
            let rt = model.runtime_config();
            rt.kv_recent_window != 0 && rt.kv_cache_dtype != ns_core::DType::F32
        }) {
            return Err(RuntimeError::InvalidConfig(
                "speculative decoding does not support a compressed KV-cache with an FP32 recent window".into(),
            ));
        }

        let output_capacity = gen_cfg.max_tokens.min(max_ctx - prompt_ids.len());
        let mut generated: Vec<u32> = Vec::new();
        generated.try_reserve_exact(output_capacity).map_err(|_| {
            RuntimeError::InvalidConfig("cannot allocate speculative token buffer".into())
        })?;

        let k = spec_cfg.draft_k.clamp(1, 16);
        let t_total = Instant::now();

        // 1. Prefill BOTH target and draft on identical prompt tokens
        let t_prefill = Instant::now();
        let first_tok = target.prefill_prompt_greedy(prompt_ids)?;
        let _draft_first = draft.prefill_prompt_greedy(prompt_ids)?;
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        let ttft_ms = prefill_ms;

        let target_model = target.model().clone();
        let tok = target_model.tokenizer();
        let mut detok = StreamingDetokenizer::new(true);
        let mut stop_filter = StopSequenceFilter::new(stop_sequences);
        let mut eos_stopped = false;
        let mut hit_stop_seq = false;
        let mut cancelled = false;

        let mut emit_token = |tid: u32,
                              generated: &mut Vec<u32>,
                              eos_stopped: &mut bool,
                              hit_stop_seq: &mut bool,
                              cancelled: &mut bool|
         -> bool {
            if stop_ids.contains(&tid) {
                *eos_stopped = true;
                return false;
            }
            generated.push(tid);
            let piece = detok.push_token(tok, tid);
            if !piece.is_empty() {
                let (safe, hit_stop) = stop_filter.push(&piece);
                if !safe.is_empty() && !on_chunk(&safe) {
                    *cancelled = true;
                    return false;
                }
                if hit_stop {
                    *eos_stopped = true;
                    *hit_stop_seq = true;
                    return false;
                }
            }
            if cancel.is_some_and(CancellationToken::is_cancelled) {
                *cancelled = true;
                return false;
            }
            generated.len() < gen_cfg.max_tokens
        };

        let t_decode = Instant::now();
        let mut draft_ms = 0.0f64;
        let mut verify_ms = 0.0f64;
        let mut draft_proposed = 0usize;
        let mut draft_accepted = 0usize;
        let mut bonus_tokens = 0usize;
        let mut rounds = 0usize;

        let mut cur_tok = first_tok;
        let mut cur_pos = prompt_ids.len();

        if gen_cfg.max_tokens > 0
            && emit_token(
                cur_tok,
                &mut generated,
                &mut eos_stopped,
                &mut hit_stop_seq,
                &mut cancelled,
            )
        {
            while !eos_stopped && !cancelled && generated.len() < gen_cfg.max_tokens {
                let remaining_gen = gen_cfg.max_tokens - generated.len();
                let remaining_ctx = max_ctx.saturating_sub(cur_pos + 1);
                if remaining_ctx == 0 {
                    break;
                }
                // Draft proposes `step_k` candidate tokens after `cur_tok`
                let step_k = k
                    .min(remaining_gen.saturating_sub(1))
                    .min(remaining_ctx.saturating_sub(1));
                rounds += 1;

                if step_k == 0 {
                    // Only 1 token left: run single target step directly
                    let tv = Instant::now();
                    let next_t = target.step_token_greedy(cur_tok, cur_pos)?;
                    verify_ms += tv.elapsed().as_secs_f64() * 1000.0;
                    cur_tok = next_t;
                    let _ = emit_token(
                        cur_tok,
                        &mut generated,
                        &mut eos_stopped,
                        &mut hit_stop_seq,
                        &mut cancelled,
                    );
                    break;
                }

                // 2. Draft phase: speculate `step_k` tokens `[d_0 .. d_{step_k-1}]`
                let td = Instant::now();
                let mut candidates = Vec::with_capacity(step_k);
                let mut d_in = cur_tok;
                for j in 0..step_k {
                    let d_out = draft.step_token_greedy(d_in, cur_pos + j)?;
                    candidates.push(d_out);
                    d_in = d_out;
                    if stop_ids.contains(&d_out) {
                        break;
                    }
                }
                draft_ms += td.elapsed().as_secs_f64() * 1000.0;
                let actual_k = candidates.len();
                draft_proposed += actual_k;

                // 3. Target verification phase: verify `[cur_tok, candidates[0..actual_k]]`
                let mut verify_in = Vec::with_capacity(actual_k + 1);
                verify_in.push(cur_tok);
                verify_in.extend_from_slice(&candidates);

                let tv = Instant::now();
                let target_preds = target.verify_tokens_greedy(&verify_in, cur_pos)?;
                verify_ms += tv.elapsed().as_secs_f64() * 1000.0;

                // 4. Exact greedy acceptance / rejection & KV rollback
                let mut accepted_in_round = 0usize;
                let mut mismatch_token: Option<u32> = None;
                for j in 0..actual_k {
                    if target_preds[j] == candidates[j] {
                        accepted_in_round += 1;
                    } else {
                        mismatch_token = Some(target_preds[j]);
                        break;
                    }
                }
                draft_accepted += accepted_in_round;

                // Emit all accepted draft tokens
                let mut keep_going = true;
                for &tok_id in &candidates[..accepted_in_round] {
                    if !emit_token(
                        tok_id,
                        &mut generated,
                        &mut eos_stopped,
                        &mut hit_stop_seq,
                        &mut cancelled,
                    ) {
                        keep_going = false;
                        break;
                    }
                }

                if let Some(corr) = mismatch_token {
                    // Rejected at index `accepted_in_round`:
                    // Target KV is valid through `cur_pos + accepted_in_round` (inclusive of `cur_tok`
                    // plus the `accepted_in_round` accepted candidates before the mismatch).
                    let valid_kv_len = cur_pos + accepted_in_round + 1;
                    target.truncate_kv(valid_kv_len);
                    draft.truncate_kv(valid_kv_len);
                    cur_pos = valid_kv_len;
                    cur_tok = corr;
                    if keep_going {
                        let _ = emit_token(
                            cur_tok,
                            &mut generated,
                            &mut eos_stopped,
                            &mut hit_stop_seq,
                            &mut cancelled,
                        );
                    }
                } else {
                    // ALL `actual_k` draft tokens accepted! Also accept the free bonus `(k+1)`-th token!
                    let bonus = target_preds[actual_k];
                    bonus_tokens += 1;
                    let valid_kv_len = cur_pos + actual_k + 1;
                    // Advance draft by the last accepted candidate so draft KV matches target KV!
                    let td2 = Instant::now();
                    let _ =
                        draft.step_token_greedy(candidates[actual_k - 1], cur_pos + actual_k)?;
                    draft_ms += td2.elapsed().as_secs_f64() * 1000.0;
                    target.truncate_kv(valid_kv_len);
                    draft.truncate_kv(valid_kv_len);
                    cur_pos = valid_kv_len;
                    cur_tok = bonus;
                    if keep_going {
                        let _ = emit_token(
                            cur_tok,
                            &mut generated,
                            &mut eos_stopped,
                            &mut hit_stop_seq,
                            &mut cancelled,
                        );
                    }
                }
            }
        }

        if !cancelled && !hit_stop_seq {
            let tail_utf8 = detok.flush();
            if !tail_utf8.is_empty() {
                let (delta, _) = stop_filter.push(&tail_utf8);
                if !delta.is_empty() {
                    let _ = on_chunk(&delta);
                }
            }
            let rem = stop_filter.finish();
            if !rem.is_empty() {
                let _ = on_chunk(&rem);
            }
        }

        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let n_gen = generated.len();
        let decode_steps = n_gen.saturating_sub(1);
        let decode_tps = if decode_steps > 0 && decode_ms > 0.0 {
            (decode_steps as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let prefill_tps = if prefill_ms > 0.0 {
            (prompt_ids.len() as f64) / (prefill_ms / 1000.0)
        } else {
            0.0
        };
        let overall_tps = if n_gen > 0 && total_ms > 0.0 {
            (n_gen as f64) / (total_ms / 1000.0)
        } else {
            0.0
        };
        let proc_mem = process_memory_info();

        let stats = GenerationStats {
            prompt_tokens: prompt_ids.len(),
            generated_tokens: n_gen,
            prefill_ms,
            decode_ms,
            ttft_ms,
            total_ms,
            prefill_tok_per_sec: prefill_tps,
            decode_tok_per_sec: decode_tps,
            overall_tok_per_sec: overall_tps,
            kv_cache_bytes: target.kv_cache_bytes() + draft.kv_cache_bytes(),
            peak_ram_bytes: proc_mem.peak_rss_bytes,
            peak_vram_bytes: target.model().peak_vram_bytes() + draft.model().peak_vram_bytes(),
        };

        let spec_stats = SpeculativeStats {
            draft_k: k,
            draft_tokens_proposed: draft_proposed,
            draft_tokens_accepted: draft_accepted,
            bonus_tokens_accepted: bonus_tokens,
            verification_rounds: rounds,
            acceptance_rate: if draft_proposed > 0 {
                (draft_accepted as f64) / (draft_proposed as f64)
            } else {
                0.0
            },
            mean_tokens_per_round: if rounds > 0 {
                (n_gen.saturating_sub(1) as f64) / (rounds as f64)
            } else {
                0.0
            },
            draft_ms,
            verify_ms,
        };

        Ok(SpeculativeResult {
            result: GenerationResult {
                text: stop_filter.text().to_string(),
                token_ids: generated,
                logprobs: Vec::new(),
                eos_stopped,
                cancelled,
                stats,
            },
            spec_stats,
        })
    }
}
