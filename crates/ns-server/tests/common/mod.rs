use ns_core::{ModelArchitecture, ModelConfig};
use std::{
    fs::File,
    io::{Read, Write},
    net::TcpStream,
    path::PathBuf,
};

pub fn create_tiny_model(tag: &str) -> PathBuf {
    create_tiny_model_with_context(tag, 128)
}

pub fn create_tiny_model_with_context(tag: &str, max_seq_len: usize) -> PathBuf {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("ns_srv_{tag}_{}_{stamp}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let wp = dir.join("tiny.bin");
    let tp = dir.join("tokenizer.bin");

    let cfg = ModelConfig {
        architecture: ModelArchitecture::RustAi,
        vocab_size: 280,
        d_model: 32,
        n_layers: 1,
        n_heads: 2,
        n_kv_heads: 2,
        d_ff: 64,
        max_seq_len,
        rope_theta: 50000.0,
        rms_norm_eps: 1e-6,
        tie_embeddings: true,
        ..ModelConfig::default()
    };

    {
        let mut f = File::create_new(&wp).unwrap();
        f.write_all(b"R5M1").unwrap();
        f.write_all(&1u32.to_le_bytes()).unwrap();
        for v in [
            cfg.vocab_size,
            cfg.d_model,
            cfg.n_layers,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.d_ff,
            cfg.max_seq_len,
        ] {
            f.write_all(&(v as u32).to_le_bytes()).unwrap();
        }
        f.write_all(&cfg.rope_theta.to_le_bytes()).unwrap();
        f.write_all(&cfg.rms_norm_eps.to_le_bytes()).unwrap();
        let n = cfg.param_count().unwrap();
        for i in 0..n {
            let v = (((i * 13) % 97) as f32 - 48.0) * 0.005;
            f.write_all(&v.to_le_bytes()).unwrap();
        }
    }

    {
        let mut f = File::create_new(&tp).unwrap();
        f.write_all(b"R5TK").unwrap();
        f.write_all(&1u32.to_le_bytes()).unwrap();
        f.write_all(&280u32.to_le_bytes()).unwrap();
        f.write_all(&10u32.to_le_bytes()).unwrap();
        f.write_all(&0u32.to_le_bytes()).unwrap();
        for b in 0u32..256 {
            f.write_all(&(10 + b).to_le_bytes()).unwrap();
        }
        for sp in [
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
            f.write_all(&[1u8]).unwrap();
            f.write_all(&(sp.len() as u16).to_le_bytes()).unwrap();
            f.write_all(sp.as_bytes()).unwrap();
        }
        for b in 0u8..=255 {
            f.write_all(&[0u8]).unwrap();
            f.write_all(&1u16.to_le_bytes()).unwrap();
            f.write_all(&[b]).unwrap();
        }
        for _ in 266..280 {
            f.write_all(&[0u8]).unwrap();
            f.write_all(&0u16.to_le_bytes()).unwrap();
        }
    }

    wp
}

pub fn http_request(addr: std::net::SocketAddr, req: &str) -> String {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(std::time::Duration::from_secs(10)))
        .unwrap();
    s.write_all(req.as_bytes()).unwrap();
    s.flush().unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    resp
}
