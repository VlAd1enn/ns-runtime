# Universal Inference Architecture (`docs/universal-inference.md`)

Neural Systems Runtime (`v0.6.0`) decouples **container formats**, **model architectures**, **quantization layouts**, **tokenizers**, **chat templates**, and **compute backends** so new LLMs run on the shared `TransformerModel` engine without duplicating runtime code.

## Architectural Separation (`ns-core::traits`)

| Layer | Trait / Abstraction | Concrete Implementations |
|---|---|---|
| **Format & Storage** | `ModelLoader`, `TensorProvider`, `ModelWeights` | `R5m1File` (`.bin`), `NsmFile` (`.nsm`), `SafeTensorsBundle` (single & sharded), `GgufFile` (v2/v3) |
| **Weight Mapping** | `WeightMapper`, `WeightRole` | `RustAiMapper`, `HfLlamaQwenMapper`, `GgufMapper` |
| **Architecture** | `ModelArchitecture`, `ModelConfig`, `RopeStyle` | `RustAi`, `Llama` (TinyLlama/Llama-2/3), `Qwen` (Qwen2/2.5/3 Dense) |
| **Tokenization** | `TokenizerProvider`, `Tokenizer` | `BpeTokenizer` (`R5TK`), `UniversalTokenizer` (HF `tokenizer.json` Byte-Level BPE, SentencePiece BPE, Unigram, GGUF embedded) |
| **Chat Formatting** | `ChatTemplate`, `ChatTemplateKind` | `RustAi`, `ChatML` (Qwen), `Llama2Inst`, `Llama3`, `Zephyr` (TinyLlama), `Raw` |
| **Execution Backend** | `Backend`, `CpuBackend`, `CudaBackend` | `cpu-scalar`, `cpu-avx2`, `cpu-avx512`, `cuda-full`, `cuda-hybrid` |

## Supported Transformer Capabilities

- **Normalization:** Pre-norm `RMSNorm` + optional per-head **QK-RMSNorm** (Qwen3 Dense).
- **Positional Encoding:** `HalfSplit` RoPE (RustAI / Qwen2 / Qwen2.5 / Qwen3) and `Interleaved` RoPE (GGUF Llama / TinyLlama), configurable `rope_theta`, custom `head_dim_override`.
- **Attention:** MHA, GQA, MQA, optional QKV biases (Qwen2/2.5), optional sliding window attention, FP32 & FP16 KV-cache.
- **Feed-Forward & Embeddings:** SwiGLU (`SiLU(gate) * up`), tied embeddings and separate untied LM head.

## Automatic Detection Pipeline

When `Model::load(path, runtime_cfg)` is invoked:
1. Detects container format by directory (`config.json` + `*.safetensors`) or 4-byte magic (`R5M1`, `NSM1`, `GGUF`, or single `.safetensors`).
2. Extracts `ModelConfig`, weight roles, quantization dtypes, and embedded or sibling tokenizer.
3. Validates all dimensions, alignments, and byte bounds before executing any compute kernel.
4. Builds `CudaExecutionPlan` (if compiled with `--features cuda`) selecting `CpuOnly`, `FullGpu`, or `Hybrid` based on model size, free VRAM, `--gpu-layers`, and `--vram-budget`.
