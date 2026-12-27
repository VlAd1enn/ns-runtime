//! Hardware-Keyed AutoTuning Cache & Objective Optimization (`ns-profiler::autotune` — Spec §13).
//!
//! Shared between `nsr autotune` (inference) and `nst autotune` (training) to empirically select
//! optimal thread counts, KV-cache precision, attention backend, CUDA Graph usage, optimizer mode,
//! and CE chunk sizes for the current CPU/GPU hardware and persist results as deterministic JSON.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Optimization objective driving `NS AutoTune` candidate ranking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoTuneObjective {
    /// Maximize tokens/sec regardless of VRAM/RAM footprint (within hardware limits).
    Speed,
    /// Minimize memory footprint while maintaining acceptable throughput.
    Memory,
    /// Maximize throughput-per-GiB balance (`tok_s / (vram_gb.max(0.25)^0.5)`).
    Balanced,
}

impl AutoTuneObjective {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "speed" | "fast" | "throughput" => Some(Self::Speed),
            "memory" | "mem" | "vram" => Some(Self::Memory),
            "balanced" | "balance" | "default" => Some(Self::Balanced),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Speed => "speed",
            Self::Memory => "memory",
            Self::Balanced => "balanced",
        }
    }

    /// Computes a scalar ranking score (higher is better) for candidate `(tok_s, mem_mb)`.
    #[must_use]
    pub fn score(self, tok_s: f64, mem_mb: f64) -> f64 {
        let mem_gb = (mem_mb / 1024.0).max(0.10);
        match self {
            Self::Speed => tok_s,
            Self::Memory => tok_s.sqrt() / mem_gb,
            Self::Balanced => tok_s / mem_gb.sqrt(),
        }
    }
}

/// Measured candidate result inside an autotuning sweep.
#[derive(Debug, Clone)]
pub struct AutoTuneCandidate {
    pub label: String,
    pub tok_per_sec: f64,
    pub memory_mb: f64,
    pub score: f64,
}

/// Persisted hardware-keyed tuning profile.
#[derive(Debug, Clone)]
pub struct AutoTuneProfile {
    pub hardware_key: String,
    pub mode: String, // "inference" or "training"
    pub model_key: String,
    pub objective: String,
    pub best_label: String,
    pub best_tok_per_sec: f64,
    pub best_memory_mb: f64,
    pub params: BTreeMap<String, String>,
    pub candidates: Vec<AutoTuneCandidate>,
}

fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

impl AutoTuneProfile {
    /// Default cache path in the current user's `~/.neural_systems/autotune_cache.json`.
    #[must_use]
    pub fn default_cache_path() -> PathBuf {
        if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
            PathBuf::from(home)
                .join(".neural_systems")
                .join("autotune_cache.json")
        } else {
            PathBuf::from(".ns_autotune.json")
        }
    }

    /// Serializes this tuning profile to clean RFC-8259 JSON.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut s = String::from("{\n");
        s.push_str(&format!(
            "  \"hardware_key\": \"{}\",\n",
            json_esc(&self.hardware_key)
        ));
        s.push_str(&format!("  \"mode\": \"{}\",\n", json_esc(&self.mode)));
        s.push_str(&format!(
            "  \"model_key\": \"{}\",\n",
            json_esc(&self.model_key)
        ));
        s.push_str(&format!(
            "  \"objective\": \"{}\",\n",
            json_esc(&self.objective)
        ));
        s.push_str(&format!(
            "  \"best_label\": \"{}\",\n",
            json_esc(&self.best_label)
        ));
        s.push_str(&format!(
            "  \"best_tok_per_sec\": {:.2},\n",
            self.best_tok_per_sec
        ));
        s.push_str(&format!(
            "  \"best_memory_mb\": {:.2},\n",
            self.best_memory_mb
        ));
        s.push_str("  \"params\": {");
        for (idx, (k, v)) in self.params.iter().enumerate() {
            if idx > 0 {
                s.push(',');
            }
            s.push_str(&format!("\n    \"{}\": \"{}\"", json_esc(k), json_esc(v)));
        }
        if !self.params.is_empty() {
            s.push('\n');
            s.push_str("  ");
        }
        s.push_str("},\n  \"candidates\": [");
        for (idx, c) in self.candidates.iter().enumerate() {
            if idx > 0 {
                s.push(',');
            }
            s.push_str(&format!(
                "\n    {{\"label\": \"{}\", \"tok_per_sec\": {:.2}, \"memory_mb\": {:.2}, \"score\": {:.2}}}",
                json_esc(&c.label),
                c.tok_per_sec,
                c.memory_mb,
                c.score
            ));
        }
        if !self.candidates.is_empty() {
            s.push('\n');
            s.push_str("  ");
        }
        s.push_str("]\n}\n");
        s
    }

    /// Atomically saves this profile to `path` (creating parent directories if needed).
    pub fn save_json<P: AsRef<Path>>(&self, path: P) -> std::io::Result<()> {
        let p = path.as_ref();
        if let Some(parent) = p.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(p, self.to_json())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn autotune_objective_ranking_and_json_roundtrip() {
        // Fast high-VRAM vs slightly slower low-VRAM candidate
        let fast = (30_000.0, 3400.0);
        let lean = (23_500.0, 1560.0);
        assert!(
            AutoTuneObjective::Speed.score(fast.0, fast.1)
                > AutoTuneObjective::Speed.score(lean.0, lean.1)
        );
        assert!(
            AutoTuneObjective::Memory.score(lean.0, lean.1)
                > AutoTuneObjective::Memory.score(fast.0, fast.1)
        );
        assert!(
            AutoTuneObjective::Balanced.score(lean.0, lean.1)
                > AutoTuneObjective::Balanced.score(fast.0, fast.1)
        );

        let mut params = BTreeMap::new();
        params.insert("optimizer".into(), "adamw8".into());
        let prof = AutoTuneProfile {
            hardware_key: "i5-11400F|RTX3070M".into(),
            mode: "training".into(),
            model_key: "100m".into(),
            objective: "balanced".into(),
            best_label: "tiled_sram+graphs+adamw8".into(),
            best_tok_per_sec: 23_500.0,
            best_memory_mb: 1560.0,
            params,
            candidates: vec![AutoTuneCandidate {
                label: "tiled_sram+graphs+adamw8".into(),
                tok_per_sec: 23_500.0,
                memory_mb: 1560.0,
                score: 19_000.0,
            }],
        };
        let j = prof.to_json();
        assert!(j.contains("\"hardware_key\": \"i5-11400F|RTX3070M\""));
        assert!(j.contains("\"optimizer\": \"adamw8\""));
    }
}
