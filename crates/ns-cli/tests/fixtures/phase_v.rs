//! Hand-constructed miniature CPU fixture. Tests file and CLI plumbing, not learned quality.
//! Zero attention/FFN and untied LM head: any prompt ending in a token other than
//! ASCII '7' predicts '7', then EOS. Large, separated logits make this deterministic
//! even under nonzero-temperature candidate sampling.
use ns_core::{DType, ModelArchitecture, ModelConfig};
use ns_formats::{NsmWriteTensor, NsmWriter};
use std::fs::{File, create_dir, remove_dir, remove_file};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT: AtomicUsize = AtomicUsize::new(0);
const D: usize = 8;
const V: usize = 280;

pub struct Fixture {
    pub root: PathBuf,
    pub model: PathBuf,
    pub tokenizer: PathBuf,
    pub memory: PathBuf,
}

impl Fixture {
    pub fn new() -> Self {
        let root = loop {
            let path = std::env::temp_dir().join(format!(
                "ns_cli_phase_v_{}_{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match create_dir(&path) {
                Ok(()) => break path,
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("fixture directory: {err}"),
            }
        };
        let model = root.join("tiny.nsm");
        let tokenizer = root.join("tokenizer.bin");
        let memory = root.join("memory.nsmem");
        let cfg = ModelConfig {
            architecture: ModelArchitecture::RustAi,
            vocab_size: V,
            d_model: D,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 2,
            d_ff: D,
            max_seq_len: 512,
            rope_theta: 50000.0,
            rms_norm_eps: 1e-6,
            tie_embeddings: false,
            ..ModelConfig::default()
        };
        let digit = 10 + usize::from(b'7');
        let mut emb = vec![0.0f32; V * D];
        for i in 0..V {
            emb[i * D + usize::from(i == digit)] = 1.0;
        }
        let mut head = vec![0.0f32; V * D];
        head[digit * D] = 100.0;
        head[2 * D + 1] = 100.0; // R5TK EOS
        let mut owned: Vec<(&str, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut tensor = |name, shape, floats: Vec<f32>| {
            owned.push((
                name,
                shape,
                floats.into_iter().flat_map(f32::to_le_bytes).collect(),
            ));
        };
        tensor("tok_emb.weight", vec![V, D], emb);
        tensor("lm_head.weight", vec![V, D], head);
        tensor("layers.0.attn_norm.weight", vec![D], vec![1.0; D]);
        for name in [
            "layers.0.attn.wq.weight",
            "layers.0.attn.wk.weight",
            "layers.0.attn.wv.weight",
            "layers.0.attn.wo.weight",
            "layers.0.ffn.w_gate.weight",
            "layers.0.ffn.w_up.weight",
            "layers.0.ffn.w_down.weight",
        ] {
            tensor(name, vec![D, D], vec![0.0; D * D]);
        }
        tensor("layers.0.ffn_norm.weight", vec![D], vec![1.0; D]);
        tensor("final_norm.weight", vec![D], vec![1.0; D]);
        let tensors: Vec<NsmWriteTensor<'_>> = owned
            .iter()
            .map(|(name, shape, data)| NsmWriteTensor {
                name,
                dtype: DType::F32,
                shape: shape.clone(),
                data,
            })
            .collect();
        NsmWriter::write_file(&model, &cfg, &tensors).unwrap();

        let mut t = File::create(&tokenizer).unwrap();
        t.write_all(b"R5TK").unwrap();
        for n in [1u32, V as u32, 10, 0] {
            t.write_all(&n.to_le_bytes()).unwrap();
        }
        for b in 0u32..256 {
            t.write_all(&(10 + b).to_le_bytes()).unwrap();
        }
        for token in [
            "<|pad|>",
            "<|bos|>",
            "<|eos|>",
            "<|system|>",
            "<|user|>",
            "<|assistant|>",
            "<|end|>",
            "<|fim_prefix|>",
            "<|fim_suffix|>",
            "<|fim_middle|>",
        ] {
            t.write_all(&[1]).unwrap();
            t.write_all(&(token.len() as u16).to_le_bytes()).unwrap();
            t.write_all(token.as_bytes()).unwrap();
        }
        for b in 0u8..=255 {
            t.write_all(&[0, 1, 0, b]).unwrap();
        }
        for _ in 266..V {
            t.write_all(&[0, 0, 0]).unwrap();
        }
        t.flush().unwrap();

        let mut m = ns_runtime::retrieval::LocalMemory::default();
        m.insert(42, "blue star").unwrap();
        m.insert(99, "red star").unwrap();
        m.save_new(&memory).unwrap();
        Self {
            root,
            model,
            tokenizer,
            memory,
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        for p in [&self.model, &self.tokenizer, &self.memory] {
            let _ = remove_file(p);
        }
        let _ = remove_dir(&self.root);
    }
}
