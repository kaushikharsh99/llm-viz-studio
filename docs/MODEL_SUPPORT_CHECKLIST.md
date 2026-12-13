# Model & Architecture Support Checklist (Top 100 Hugging Face Roadmap)

This document tracks **what LLMViz Studio currently supports** alongside an empirically audited checklist of the **Top 100 most downloaded & top Hugging Face models** (audited against the Hugging Face Hub API and tested directly against `frontend/src/engine/spec.ts` and `backend/app/engine/spec.py` on December 13, 2026).

> **Legend:**
> - `[x]` **Supported**: Explicitly modeled in `spec.ts` + `spec.py`, 2D semantic diagrams, 3D Atlas, and SafeTensors verification.
> - `[~]` **Partial / Heuristic / Misclassified**: Parses without throwing, **but** currently has a known semantic gap (for example: T5/Whisper flattened without encoder-decoder cross-attention, audio encoders parsed generically, or frontier 2026 `model_type`s falling back to generic field extraction).
> - `[ ]` **Unsupported / Blocked**: Explicitly fails to parse, uses Diffusers/non-Transformers containers (`model_index.json`, CoreML, `timm`, `ultralytics`, `pyannote`), or is gated on Hugging Face.

See [SUPPORTED_ARCHITECTURES.md](SUPPORTED_ARCHITECTURES.md) for the low-level parity matrix, tensor-mapping details, and the implementation checklist for adding each architecture.

---

## 1. Currently Supported Architectures Checklist

### Text Decoders (`modality: 'llm'`)
- [x] **Llama 2 / 3 / 3.1 / 3.2 / SmolLM2** (`llama` — Pre-RMSNorm, GQA/MHA, RoPE, SwiGLU)
- [x] **Qwen 2 / 2.5** (`qwen2` — QKV bias, GQA, Pre-RMSNorm, SwiGLU)
- [x] **Qwen 3 & Qwen 3 MoE** (`qwen3`, `qwen3_moe` — per-head QK-Norm, sparse routed MoE + dense prefix)
- [x] **Qwen 3 Next** (`qwen3_next` — hybrid metadata annotations; standard attention/MLP visual)
- [x] **DeepSeek-V2 / V3 / R1 / Lite** (`deepseek_v2`, `deepseek_v3` — MLA latent attention, routed + shared experts, FP8 `weight_scale_inv`)
- [x] **Mistral Dense & Mixtral** (`mistral`, `mixtral` — sliding-window attention, sparse local experts)
- [x] **Gemma 2 & Gemma 3 Text** (`gemma2`, `gemma3_text` — 4-Norm Sandwich, alternating/periodic sliding-window, QK-Norm)
- [x] **OLMo 2 & OLMo 3** (`olmo2`, `olmo3` — Post-Norm + full-width QK-Norm; OLMo 3 layer-aware sliding masks)
- [x] **SmolLM3** (`smollm3` — GQA, mixed RoPE/NoPE layers, tied embeddings on 3B)
- [x] **GLM-4 & GLM-4 MoE** (`glm`, `glm4_moe` — sparse MoE + routed/shared experts)
- [x] **GPT-OSS** (`gpt_oss` — GQA + sparse MoE)
- [x] **Phi-3 / Phi-4** (`phi3`, `phi4` — fused `qkv_proj` + fused `gate_up_proj`)
- [x] **Parallel Block Family** (`falcon`, `gpt_neox`, `gptj`, `codegen`, `phi`, `cohere` — parallel attn+MLP residual)
- [x] **Classic Non-Gated Decoders** (`gpt2`, `opt` — Conv1D/2-layer MLP, learned pos embed)
- [x] **BLOOM (`bloom`)** — Full TS & Python parity (`n_embed` alias, ALiBi, fused `query_key_value`, `dense`, `dense_h_to_4h`/`dense_4h_to_h`, `h.*` & `word_embeddings` mapping; visually verified on `bigscience/bloom-560m`).

### Bidirectional Text Encoders (`modality: 'encoder_only'`)
- [x] **BERT / RoBERTa / XLM-RoBERTa / CamemBERT / Contriever** (`bert`, `roberta`, `xlm-roberta`, `camembert`, `ernie` — bidirectional non-causal attention, zero KV cache, Post-LN, `.beta`/`.gamma` & `encoder.layer.*` mapping, `[CLS]` Pooler / Masked LM / Classifier heads)
- [x] **MPNet / DistilBERT / ALBERT / ELECTRA / DeBERTa-v2** (`mpnet`, `distilbert`, `albert`, `electra`, `deberta`, `deberta-v2` — relative/learned position encodings, `hidden_dim` intermediate key & `q_lin/lin1` mapping on DistilBERT, bidirectional non-causal attention)
- [x] **ModernBERT** (`modernbert` — Pre-LN, GeGLU `Wi` + fused `Wqkv`, local sliding-window + periodic global RoPE)
- [x] **NomicBERT & GTE Multilingual** (`nomic_bert`, `gte` — RoPE bidirectional encoders, SwiGLU `fc11/fc12/fc2` & GeGLU `up_gate_proj` + fused `Wqkv`)
- [x] **Chronos-2 Time-Series Encoder** (`t5` / `Chronos2Model` — bidirectional time+group attention, `input_patch_embedding` / `output_patch_embedding`, `d_kv`, RoPE)

### Encoder-Decoder & Vision-Seq2Seq (`modality: 'encoder_decoder'`)
- [x] **T5 / mT5 / Chronos-Bolt** (`t5`, `mt5`, `umt5` / `T5ForConditionalGeneration`, `ChronosBoltModelForForecasting` — bidirectional encoder stack + cross-attention causal decoder stack, `d_kv`, relative bias / patch I/O)
- [x] **Florence-2** (`florence2` / `Florence2ForConditionalGeneration` — 4-stage DaViT vision encoder + `image_projection` + Post-LN BART encoder/decoder)

### Universal Structural Fallback (`modality: 'structural'`)
- [x] **Multi-Container Diffusers, `timm` CNNs & Local `.safetensors`** (`model_index.json`, `timm`, multi-container repos, browser local checkpoint files — structural hierarchy with repeat collapsing across 2D, 3D, and Tour)

### Pure Vision Encoders (`modality: 'vision'`)
- [x] **ViT** (`vit` / `ViTModel`, `ViTForImageClassification`)
- [x] **CLIP Vision** (`clip`, `clip_vision_model` / `CLIPModel`, `CLIPVisionModel*`)
- [x] **DINOv2 (+ Registers)** (`dinov2`, `dinov2_with_registers` — `[CLS]` + registers + LayerScale)
- [x] **Pixtral Standalone Vision & InternViT** (`pixtral`, `intern_vit_6b`, `internvl_vision`)
- [x] **SigLIP / SigLIP2** (`siglip`, `siglip2`, `siglip_vision_model`, `siglip2_vision_model` — full TS & Python `spec.py` parity for `to_diff_dict()` defaults, NaFlex linear `patch_embedding` `[D_v, C*P*P]`, and `position_embedding` token-count sync; visually verified on `google/siglip2-base-patch16-naflex`)

### Vision-Language Models (`modality: 'vlm'`)
- [x] **Qwen2-VL / Qwen2.5-VL** (`qwen2_vl`, `qwen2_5_vl` — Conv3d, 2x2 `qwen_spatial_merger`, 3D M-RoPE)
- [x] **Qwen3-VL / Qwen3-VL-MoE** (`qwen3_vl`, `qwen3_vl_moe` — `qwen_spatial_merger`, stacked 3D MoE)
- [x] **Qwen3.5 / Qwen3.6 MoE / Qwen4 MoE** (`qwen3_5`, `qwen3_5_moe`, `qwen4_moe` — Gated DeltaNet + full attention + n-gram/MTP support)
- [x] **Gemma 3 VLM** (`gemma3` — `gemma3_avg_pool_proj` + `prefix_bidirectional` image mask)
- [x] **Llama-3.2-Vision / Mllama** (`mllama` — gated cross-attention side tower)
- [x] **Mistral3 / Pixtral VLM** (`mistral3`, `pixtral` — `pixtral_patch_merger`)
- [x] **LLaVA-1.5 / NeXT / OneVision & PaliGemma** (`llava`, `llava_next`, `paligemma`)
- [x] **InternVL 2 / 2.5** (`internvl_chat`, `internvl` — `pixel_unshuffle_mlp`)

---

## 2. Roadmap Queue: Adding Support One by One

Out of the **100 most downloaded & top Hugging Face models** audited below:
- **`[x]` Fully Supported:** 56 semantic models (plus Diffusers/`timm`/non-Transformers `.safetensors` pipelines inspectable via `structural` auto-discovery)
- **`[~]` Partial / Misclassified / Heuristic Fallback:** 12 models
- **`[ ]` Unsupported / Diffusers / Gated:** 32 models

Recommended execution order to unlock the highest real-world Hugging Face coverage first:

1. **Batch A — Parser Bugs & TS/Python Parity Fixes** *(Completed)*
   - [x] Fix `bloom` (`n_embed` alias, ALiBi, fused `query_key_value`, `h.*` & `word_embeddings` SafeTensors map in `spec.ts`/`spec.py`/`mapping.ts`/`mapping.py`).
   - [x] Fix `siglip` / `siglip2` (`siglip_vision_model`) in `backend/app/engine/spec.py` (`SiglipModel` / `SiglipVisionConfig` `to_diff_dict()` defaults) + linear `patch_embedding` verification (`siglip2-base-patch16-naflex`).
   - [x] Fix `swinv2` list-valued `num_heads` / `patch_size` handling in `spec.ts` & `spec.py`, and prevent non-LLM TTS/custom configs (`Kokoro-82M`, `OmniVoice`, `Qwen3-TTS`) from silently matching fallback `n_layer`.
2. **Batch B — Bidirectional Text Encoders (`encoder_only` Modality — 24 of Top 100 Models)** *(Completed)*
   - [x] Introduce `modality: 'encoder_only'` (`is_causal: false`, `kv_cache_per_token_bytes: 0`, post-LN vs pre-LN, masked-LM / pooling / classifier heads) for `bert`, `xlm-roberta`, `roberta`, `mpnet`, `modernbert`, `nomic_bert`, `gte`, `deberta`, `deberta-v2`, `distilbert`, `camembert`, `albert`, `electra`, `ernie` across TS & Python, 2D semantic diagrams, 3D Atlas, and Live Explanation tour.
3. **Batch C — Encoder-Decoder & Vision-Seq2Seq (`encoder_decoder` Modality)** *(Completed)*
   - [x] Add two-stack Encoder + Decoder cross-attention topology for `t5` (`google-t5/t5-small`, `autogluon/chronos-2`, `chronos-bolt-small`) and `florence2` (`DaViT` vision tower + `BART` seq2seq) on top of unified `ArchitectureIR` and modular `t5AndSeq2Seq` family plugin.
4. **Batch D — Frontier 2025/2026 LLMs & VLMs (Dedicated Specs & SafeTensors Maps)**
   - [ ] `deepseek_v32` (`index_head_dim` / `index_topk` Sparse Indexer Attention).
   - [ ] `deepseek_v4` & `deepseek_v41` (Hyper-Connections `hc_mult`, indexer attention, DeepSeek V4.1 vision tower).
   - [ ] `gemma4` (`Gemma4ForConditionalGeneration` any-to-any / VLM vision+audio towers, Per-Layer Embeddings, MoE).
   - [ ] `glm_moe_dsa` & `glm5_next` (`GlmMoeDsaForCausalLM`, `Glm5NextForConditionalGeneration`).
   - [ ] `qwen4_exp` (`Qwen/Qwen3.8-Flash-Next`), `kimi_k3` (`kimi_linear` + `sd2_tpool` vision), `deepseek_vl_v2` / `unlimited_ocr` (dual CLIP-L + SAM-ViT-B vision encoder).
5. **Batch E — Audio, Speech & TTS (`audio` Modality)**
   - [ ] `whisper` (log-Mel conv stem + audio encoder + cross-attention text decoder).
   - [ ] `wav2vec2` & `wavlm` (Conv1d waveform feature extractor + Transformer encoder).
   - [ ] `clap` (HTSAT audio tower + text encoder) & `qwen3_tts` / `xtts` / `omnivoice`.
6. **Batch F — Hierarchical Vision, Segmentation, Object Detection & `timm`**
   - [ ] `swinv2`, `dinov3_vit`, `segformer`, `detr` / `table-transformer` / `rt_detr`, `mask2former` / `oneformer` / `clipseg`, `yolos`.
   - [ ] `timm` / `timm_wrapper` CNN & Vision backbones (`resnet`, `efficientnetv2`, `convnext`).
7. **Batch G — Diffusion / Flow-Matching Image & Video Pipelines (`model_index.json`)**
   - [ ] Support inspecting `model_index.json` multi-component pipelines (`unet` / `transformer` DiT + `vae` + `text_encoder`s) for `SDXL`, `FLUX.1`, `SD 1.4`, `LTX-2.5`, `MiniMax-H3`, `Z-Image-Turbo`.
8. **Batch H — Gated Repositories & Non-HF Containers**
   - [ ] Clear container messaging / optional user HF token flow for gated models (`Llama-3.1`, `Llama-3`, `FLUX.1`, `SAM 3`, `Pyannote`, `SD3`) and non-`config.json` repos (`CoreML`, `CTranslate2`, `Ultralytics`, `GGUF`, `Pyannote`).

---

## 3. Top 100 Most Downloaded & Top Hugging Face Models Checklist

Ranked by live Hugging Face Hub downloads (Top 90 distinct canonical repositories) plus Top 10 highest-liked flagship models not already in the download top 90. Quantized/GGUF/ONNX/ComfyUI single-file mirrors are excluded here when the canonical model is tracked. Snapshot captured **2026-12-13**.

| # | Status | Model ID | Downloads | Likes | Pipeline Tag | `model_type` / Architecture | Verified Status & Next Action |
| --- | --- | --- | ---: | ---: | --- | --- | --- |
| 1 | `[x]` | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | 148.36M | 5,914 | `sentence-similarity` | `bert` / `BertModel` | Supported — `encoder_only` (`bert`, bidirectional, pooler) |
| 2 | `[x]` | [autogluon/chronos-2](https://huggingface.co/autogluon/chronos-2) | 114.65M | 49 | `time-series-forecasting` | `t5` / `Chronos2Model` | Supported — `encoder_only` bidirectional time+group attention + patch I/O |
| 3 | `[ ]` | [argmaxinc/whisperkit-coreml](https://huggingface.co/argmaxinc/whisperkit-coreml) | 104.86M | 225 | `automatic-speech-recognition` | `-` / `-` | Unsupported — CoreML model bundle without HF Transformer `config.json` |
| 4 | `[x]` | [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) | 49.86M | 331 | `text-ranking` | `bert` / `BertForSequenceClassification` | Supported — `encoder_only` (`bert`, bidirectional, classifier) |
| 5 | `[x]` | [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | 39.26M | 586 | `feature-extraction` | `bert` / `BertModel` | Supported — `encoder_only` (`bert`, bidirectional, pooler) |
| 6 | `[x]` | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) | 36.26M | 3,683 | `sentence-similarity` | `xlm-roberta` / `XLMRobertaModel` | Supported — `encoder_only` (`xlm-roberta`, bidirectional, pooler) |
| 7 | `[x]` | [openai-community/gpt2](https://huggingface.co/openai-community/gpt2) | 31.35M | 3,807 | `text-generation` | `gpt2` / `GPT2LMHeadModel` | Supported — `llm` (`gpt2`) |
| 8 | `[x]` | [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) | 29.38M | 2,845 | `fill-mask` | `bert` / `BertForMaskedLM` | Supported — `encoder_only` (`bert`, bidirectional, masked LM) |
| 9 | `[x]` | [sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) | 23.19M | 1,405 | `sentence-similarity` | `bert` / `BertModel` | Supported — `encoder_only` (`bert`, bidirectional, pooler) |
| 10 | `[x]` | [BAAI/bge-large-en-v1.5](https://huggingface.co/BAAI/bge-large-en-v1.5) | 17.51M | 701 | `feature-extraction` | `bert` / `BertModel` | Supported — `encoder_only` (`bert`, bidirectional, pooler) |
| 11 | `[x]` | [sentence-transformers/all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) | 17.20M | 1,328 | `sentence-similarity` | `mpnet` / `MPNetForMaskedLM` | Supported — `encoder_only` (`mpnet`, bidirectional, masked LM) |
| 12 | `[x]` | [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | 16.96M | 1,087 | `text-generation` | `qwen3` / `Qwen3ForCausalLM` | Supported — `llm` (`qwen3`) |
| 13 | `[~]` | [jonatasgrosman/wav2vec2-large-xlsr-53-japanese](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-japanese) | 16.18M | 67 | `automatic-speech-recognition` | `wav2vec2` / `Wav2Vec2ForCTC` | Partial — `wav2vec2` audio/speech model parsed generically as causal text `llm` |
| 14 | `[x]` | [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32) | 15.73M | 1,058 | `zero-shot-image-classification` | `clip` / `CLIPModel` | Supported — `vision` (`clip`) |
| 15 | `[x]` | [google-t5/t5-small](https://huggingface.co/google-t5/t5-small) | 15.57M | 634 | `translation` | `t5` / `T5ForConditionalGeneration` | Supported — `encoder_decoder` (bidirectional encoder + cross-attn decoder) |
| 16 | `[x]` | [microsoft/Florence-2-base](https://huggingface.co/microsoft/Florence-2-base) | 15.37M | 427 | `image-text-to-text` | `florence2` / `Florence2ForConditionalGeneration` | Supported — `encoder_decoder` (DaViT vision tower + `image_projection` + BART seq2seq) |
| 17 | `[~]` | [deepseek-ai/DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2) | 15.01M | 1,539 | `text-generation` | `deepseek_v32` / `DeepseekV32ForCausalLM` | Partial (Heuristic) — `llm` (`deepseek_v32` uses generic fallback; add dedicated sublayer/mapping) |
| 18 | `[ ]` | [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | 14.03M | 7,503 | `text-to-speech` | `-` / `-` | Unsupported — StyleTTS2 (`istftnet`/`plbert`) explicitly rejected rather than false-positive parsed as `llm` |
| 19 | `[x]` | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | 13.09M | 1,249 | `text-classification` | `xlm-roberta` / `XLMRobertaForSequenceClassification` | Supported — `encoder_only` (`xlm-roberta`, bidirectional, classifier) |
| 20 | `[x]` | [Qwen/Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B) | 12.84M | 573 | `text-generation` | `qwen3` / `Qwen3ForCausalLM` | Supported — `llm` (`qwen3`) |
| 21 | `[ ]` | [ai-coustics/quail-voice-focus](https://huggingface.co/ai-coustics/quail-voice-focus) | 12.65M | 33 | `audio-to-audio` | `-` / `-` | Unsupported — Custom audio-enhancement config without HF Transformer layer keys |
| 22 | `[x]` | [Alibaba-NLP/gte-multilingual-base](https://huggingface.co/Alibaba-NLP/gte-multilingual-base) | 12.63M | 388 | `sentence-similarity` | `gte` / `GteModel` | Supported — `encoder_only` (`gte`, RoPE, GeGLU, bidirectional) |
| 23 | `[x]` | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | 11.97M | 1,868 | `text-generation` | `qwen3` / `Qwen3ForCausalLM` | Supported — `llm` (`qwen3`) |
| 24 | `[x]` | [amazon/chronos-2](https://huggingface.co/amazon/chronos-2) | 11.86M | 513 | `time-series-forecasting` | `t5` / `Chronos2Model` | Supported — `encoder_only` bidirectional time+group attention + patch I/O |
| 25 | `[ ]` | [audio-cpp/audio.cpp-gguf](https://huggingface.co/audio-cpp/audio.cpp-gguf) | 11.01M | 364 | `text-to-speech` | `-` / `-` | Unsupported — No HF `config.json` (`audio.cpp`) |
| 26 | `[x]` | [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) | 10.70M | 441 | `sentence-similarity` | `bert` / `BertModel` | Supported — `encoder_only` (`bert`, bidirectional, pooler) |
| 27 | `[ ]` | [Systran/faster-whisper-small](https://huggingface.co/Systran/faster-whisper-small) | 9.27M | 92 | `automatic-speech-recognition` | `-` / `-` | Unsupported — CTranslate2 Whisper weights without HF Transformer `config.json` |
| 28 | `[x]` | [ibm-granite/granite-embedding-small-english-r2](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2) | 8.85M | 99 | `feature-extraction` | `modernbert` / `ModernBertModel` | Supported — `encoder_only` (`modernbert`, Pre-LN, GeGLU, local/global RoPE) |
| 29 | `[x]` | [nomic-ai/nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) | 8.84M | 921 | `sentence-similarity` | `nomic_bert` / `NomicBertModel` | Supported — `encoder_only` (`nomic_bert`, SwiGLU, RoPE, bidirectional) |
| 30 | `[x]` | [sentence-transformers/paraphrase-multilingual-mpnet-base-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-mpnet-base-v2) | 8.82M | 493 | `sentence-similarity` | `xlm-roberta` / `XLMRobertaModel` | Supported — `encoder_only` (`xlm-roberta`, bidirectional, pooler) |
| 31 | `[x]` | [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) | 8.57M | 466 | `feature-extraction` | `bert` / `BertModel` | Supported — `encoder_only` (`bert`, bidirectional, pooler) |
| 32 | `[x]` | [facebook/contriever](https://huggingface.co/facebook/contriever) | 8.25M | 88 | `-` | `bert` / `Contriever` | Supported — `encoder_only` (`bert`, bidirectional, pooler) |
| 33 | `[x]` | [intfloat/multilingual-e5-large](https://huggingface.co/intfloat/multilingual-e5-large) | 8.07M | 1,269 | `feature-extraction` | `xlm-roberta` / `XLMRobertaModel` | Supported — `encoder_only` (`xlm-roberta`, bidirectional, pooler) |
| 34 | `[x]` | [FacebookAI/xlm-roberta-base](https://huggingface.co/FacebookAI/xlm-roberta-base) | 7.66M | 899 | `fill-mask` | `xlm-roberta` / `XLMRobertaForMaskedLM` | Supported — `encoder_only` (`xlm-roberta`, bidirectional, masked LM) |
| 35 | `[ ]` | [Bingsu/adetailer](https://huggingface.co/Bingsu/adetailer) | 7.38M | 758 | `-` | `-` / `-` | Unsupported — No HF `config.json` (`ultralytics`) |
| 36 | `[x]` | [Snowflake/snowflake-arctic-embed-l-v2.0](https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0) | 7.27M | 261 | `sentence-similarity` | `xlm-roberta` / `XLMRobertaModel` | Supported — `encoder_only` (`xlm-roberta`, bidirectional, pooler) |
| 37 | `[x]` | [google/vit-base-patch16-224](https://huggingface.co/google/vit-base-patch16-224) | 7.25M | 1,040 | `image-classification` | `vit` / `ViTForImageClassification` | Supported — `vision` (`vit`) |
| 38 | `[x]` | [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base) | 7.24M | 619 | `fill-mask` | `roberta` / `RobertaForMaskedLM` | Supported — `encoder_only` (`roberta`, bidirectional, masked LM) |
| 39 | `[~]` | [laion/clap-htsat-fused](https://huggingface.co/laion/clap-htsat-fused) | 6.63M | 114 | `audio-classification` | `clap` / `ClapModel` | Partial — `clap` audio/speech model parsed generically as causal text `llm` |
| 40 | `[x]` | [laion/CLIP-ViT-B-32-laion2B-s34B-b79K](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) | 6.10M | 145 | `zero-shot-image-classification` | `clip` / `CLIPModel` | Supported — `vision` (`clip`) |
| 41 | `[x]` | [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14) | 5.79M | 2,059 | `zero-shot-image-classification` | `clip` / `CLIPModel` | Supported — `vision` (`clip`) |
| 42 | `[x]` | [microsoft/mdeberta-v3-base](https://huggingface.co/microsoft/mdeberta-v3-base) | 5.68M | 251 | `fill-mask` | `deberta-v2` / `-` | Supported — `encoder_only` (`deberta-v2`, bidirectional, relative pos) |
| 43 | `[ ]` | [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) | 5.63M | 5,977 | `automatic-speech-recognition` | `-` / `-` | Gated (gated repo; unauthenticated HF fetch blocked) |
| 44 | `[ ]` | [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | 5.54M | 7,202 | `image-text-to-video` | `-` / `-` | Unsupported — Diffusers pipeline (`model_index.json`) |
| 45 | `[x]` | [facebook/opt-125m](https://huggingface.co/facebook/opt-125m) | 5.53M | 261 | `text-generation` | `opt` / `OPTForCausalLM` | Supported — `llm` (`opt`) |
| 46 | `[x]` | [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) | 5.51M | 5,319 | `text-generation` | `gpt_oss` / `GptOssForCausalLM` | Supported — `llm` (`gpt_oss`); verified 2D Deep MoE, 3D Tour, & Step Cards layout |
| 47 | `[x]` | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | 5.30M | 1,568 | `text-generation` | `qwen3` / `Qwen3ForCausalLM` | Supported — `llm` (`qwen3`) |
| 48 | `[~]` | [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) | 5.19M | 4,477 | `image-text-to-text` | `gemma4` / `Gemma4ForConditionalGeneration` | Partial (Heuristic) — `vlm` (`gemma4` uses generic fallback; add dedicated sublayer/mapping) |
| 49 | `[~]` | [openai/whisper-small](https://huggingface.co/openai/whisper-small) | 5.08M | 647 | `automatic-speech-recognition` | `whisper` / `WhisperForConditionalGeneration` | Partial — `whisper` audio/speech model parsed generically as causal text `llm` |
| 50 | `[~]` | [openai/whisper-base](https://huggingface.co/openai/whisper-base) | 5.02M | 309 | `automatic-speech-recognition` | `whisper` / `WhisperForConditionalGeneration` | Partial — `whisper` audio/speech model parsed generically as causal text `llm` |
| 51 | `[x]` | [intfloat/multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base) | 5.01M | 403 | `sentence-similarity` | `xlm-roberta` / `XLMRobertaModel` | Supported — `encoder_only` (`xlm-roberta`, bidirectional, pooler) |
| 52 | `[x]` | [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | 5.00M | 1,611 | `text-generation` | `qwen2` / `Qwen2ForCausalLM` | Supported — `llm` (`qwen2`) |
| 53 | `[~]` | [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) | 4.88M | 3,309 | `image-text-to-text` | `glm5_next` / `Glm5NextForConditionalGeneration` | Partial (Heuristic) — `vlm` (`glm5_next` uses generic fallback; add dedicated sublayer/mapping) |
| 54 | `[x]` | [autogluon/chronos-bolt-small](https://huggingface.co/autogluon/chronos-bolt-small) | 4.85M | 32 | `time-series-forecasting` | `t5` / `ChronosBoltModelForForecasting` | Supported — `encoder_decoder` (T5 seq2seq + time-series patch input & quantile forecast head) |
| 55 | `[x]` | [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | 4.85M | 1,325 | `feature-extraction` | `qwen3` / `Qwen3ForCausalLM` | Supported — `llm` (`qwen3`) |
| 56 | `[ ]` | [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) | 4.84M | 5,711 | `automatic-speech-recognition` | `-` / `-` | Gated (gated repo; unauthenticated HF fetch blocked) |
| 57 | `[x]` | [dphn/dolphin-2.9.1-yi-1.5-34b](https://huggingface.co/dphn/dolphin-2.9.1-yi-1.5-34b) | 4.83M | 73 | `text-generation` | `llama` / `LlamaForCausalLM` | Supported — `llm` (`llama`) |
| 58 | `[x]` | [facebook/dinov2-base](https://huggingface.co/facebook/dinov2-base) | 4.70M | 215 | `image-feature-extraction` | `dinov2` / `Dinov2Model` | Supported — `vision` (`dinov2`) |
| 59 | `[ ]` | [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) | 4.70M | 8,455 | `text-to-image` | `-` / `-` | Unsupported — Diffusers pipeline (`model_index.json`) |
| 60 | `[ ]` | [pyannote/wespeaker-voxceleb-resnet34-LM](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM) | 4.66M | 216 | `-` | `-` / `-` | Unsupported — No HF `config.json` (`pyannote-audio`) |
| 61 | `[x]` | [Qwen/Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B) | 4.47M | 767 | `text-generation` | `qwen3` / `Qwen3ForCausalLM` | Supported — `llm` (`qwen3`) |
| 62 | `[~]` | [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | 4.41M | 3,531 | `automatic-speech-recognition` | `whisper` / `WhisperForConditionalGeneration` | Partial — `whisper` audio/speech model parsed generically as causal text `llm` |
| 63 | `[x]` | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | 4.40M | 2,478 | `image-text-to-text` | `qwen3_5` / `Qwen3_5ForConditionalGeneration` | Supported — `vlm` (`qwen3_5`) |
| 64 | `[ ]` | [Qwen/Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | 4.40M | 635 | `-` | `qwen3_tts` / `Qwen3TTSForConditionalGeneration` | Unsupported — Multi-stream TTS talker/speech codec (`qwen3_tts`) |
| 65 | `[ ]` | [coqui/XTTS-v2](https://huggingface.co/coqui/XTTS-v2) | 4.30M | 3,918 | `text-to-speech` | `-` / `-` | Unsupported — Coqui TTS custom config without HF Transformer layer keys |
| 66 | `[ ]` | [timm/tf_efficientnetv2_s.in21k_ft_in1k](https://huggingface.co/timm/tf_efficientnetv2_s.in21k_ft_in1k) | 4.25M | 9 | `image-classification` | `-` / `-` | Unsupported — `timm`/custom weights without HF Transformer layer keys |
| 67 | `[x]` | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | 4.11M | 21,434 | `image-text-to-text` | `qwen3_5` / `Qwen3_5ForConditionalGeneration` | Supported — `vlm` (`qwen3_5`) |
| 68 | `[ ]` | [baidu/Unlimited-OCR](https://huggingface.co/baidu/Unlimited-OCR) | 4.08M | 4,963 | `image-text-to-text` | `unlimited_ocr` / `UnlimitedOCRForCausalLM` | Unsupported — Dual CLIP-L + SAM-ViT-B vision tower (`deepseek_vl_v2`-style) parse failed |
| 69 | `[ ]` | [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) | 3.99M | 3,092 | `voice-activity-detection` | `-` / `-` | Gated (gated repo; unauthenticated HF fetch blocked) |
| 70 | `[ ]` | [ResembleAI/chatterbox](https://huggingface.co/ResembleAI/chatterbox) | 3.97M | 1,964 | `text-to-speech` | `-` / `-` | Unsupported — No HF `config.json` (`chatterbox`) |
| 71 | `[ ]` | [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) | 3.93M | 1,803 | `text-to-speech` | `omnivoice` / `OmniVoice` | Unsupported — `omnivoice` audio-codec explicitly rejected across TS & Py (queued in Batch E) |
| 72 | `[~]` | [microsoft/wavlm-large](https://huggingface.co/microsoft/wavlm-large) | 3.83M | 124 | `feature-extraction` | `wavlm` / `WavLMModel` | Partial — `wavlm` audio/speech model parsed generically as causal text `llm` |
| 73 | `[x]` | [FacebookAI/xlm-roberta-large](https://huggingface.co/FacebookAI/xlm-roberta-large) | 3.71M | 540 | `fill-mask` | `xlm-roberta` / `XLMRobertaForMaskedLM` | Supported — `encoder_only` (`xlm-roberta`, bidirectional, masked LM) |
| 74 | `[~]` | [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) | 3.62M | 2,084 | `any-to-any` | `gemma4` / `Gemma4ForConditionalGeneration` | Partial (Heuristic) — `vlm` (`gemma4` uses generic fallback; add dedicated sublayer/mapping) |
| 75 | `[x]` | [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | 3.59M | 914 | `text-generation` | `qwen2` / `Qwen2ForCausalLM` | Supported — `llm` (`qwen2`) |
| 76 | `[x]` | [distilbert/distilbert-base-uncased](https://huggingface.co/distilbert/distilbert-base-uncased) | 3.58M | 957 | `fill-mask` | `distilbert` / `DistilBertForMaskedLM` | Supported — `encoder_only` (`distilbert`, bidirectional, masked LM) |
| 77 | `[x]` | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 3.56M | 1,337 | `image-text-to-text` | `qwen3_5` / `Qwen3_5ForConditionalGeneration` | Supported — `vlm` (`qwen3_5`) |
| 78 | `[ ]` | [NeoQuasar/Kronos-Tokenizer-base](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base) | 3.53M | 100 | `time-series-forecasting` | `-` / `-` | Unsupported — Custom time-series tokenizer config without HF Transformer layer keys |
| 79 | `[ ]` | [charactr/vocos-mel-24khz](https://huggingface.co/charactr/vocos-mel-24khz) | 3.51M | 52 | `-` | `-` / `-` | Unsupported — No HF `config.json` (`non-HF`) |
| 80 | `[ ]` | [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | 3.47M | 8,365 | `text-generation` | `llama` / `LlamaForCausalLM` | Gated / Needs Auth (`llama` supported once accessible) |
| 81 | `[ ]` | [timm/efficientnetv2_rw_s.ra2_in1k](https://huggingface.co/timm/efficientnetv2_rw_s.ra2_in1k) | 3.42M | 5 | `image-classification` | `-` / `-` | Unsupported — `timm`/custom weights without HF Transformer layer keys |
| 82 | `[ ]` | [Efficient-Large-Model/Open-H3-Regenerate-2K](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K) | 3.41M | 254 | `video-to-video` | `-` / `-` | Unsupported — Custom video-to-video config without HF Transformer layer keys |
| 83 | `[ ]` | [mlx-community/parakeet-tdt-0.6b-v3](https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3) | 3.38M | 69 | `automatic-speech-recognition` | `-` / `-` | Unsupported — MLX/NeMo FastConformer Parakeet ASR config |
| 84 | `[~]` | [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) | 3.38M | 1,908 | `image-text-to-text` | `gemma4` / `Gemma4ForConditionalGeneration` | Partial (Heuristic) — `vlm` (`gemma4` uses generic fallback; add dedicated sublayer/mapping) |
| 85 | `[x]` | [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | 3.34M | 787 | `text-generation` | `qwen2` / `Qwen2ForCausalLM` | Supported — `llm` (`qwen2`) |
| 86 | `[x]` | [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | 3.25M | 520 | `image-text-to-text` | `qwen3_5` / `Qwen3_5ForConditionalGeneration` | Supported — `vlm` (`qwen3_5`) |
| 87 | `[x]` | [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | 3.25M | 1,240 | `image-text-to-text` | `qwen3_vl` / `Qwen3VLForConditionalGeneration` | Supported — `vlm` (`qwen3_vl`) |
| 88 | `[ ]` | [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) | 3.19M | 15,384 | `image-to-video` | `-` / `-` | Gated (gated repo; unauthenticated HF fetch blocked) |
| 89 | `[x]` | [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | 3.17M | 3,243 | `image-text-to-text` | `qwen3_5_moe` / `Qwen3_5MoeForConditionalGeneration` | Supported — `vlm` (`qwen3_5_moe`); verified 2D/3D/Tour MoE parallel shared branch & gating |
| 90 | `[x]` | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | 3.15M | 769 | `text-generation` | `qwen3` / `Qwen3ForCausalLM` | Supported — `llm` (`qwen3`) |
| 91 | `[x]` | [deepseek-ai/DeepSeek-R1](https://huggingface.co/deepseek-ai/DeepSeek-R1) | 2.08M | 13,724 | `text-generation` | `deepseek_v3` / `DeepseekV3ForCausalLM` | Supported — `llm` (`deepseek_v3`) |
| 92 | `[ ]` | [facebook/sam3](https://huggingface.co/facebook/sam3) | 1.21M | 8,514 | `mask-generation` | `sam3_video` / `Sam3VideoModel` | Gated (gated `sam3_video`; unauthenticated HF fetch blocked) |
| 93 | `[ ]` | [meta-llama/Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) | 558.7k | 7,222 | `text-generation` | `llama` / `LlamaForCausalLM` | Gated / Needs Auth (`llama` supported once accessible) |
| 94 | `[~]` | [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | 499.4k | 7,376 | `image-text-to-text` | `qwen4_exp` / `Qwen4ExpForConditionalGeneration` | Partial (Heuristic) — `vlm` (`qwen4_exp` uses generic fallback; add dedicated sublayer/mapping) |
| 95 | `[ ]` | [moonshotai/Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3) | 429.1k | 11,935 | `image-text-to-text` | `kimi_k3` / `KimiK3ForConditionalGeneration` | Unsupported — `kimi_linear` MoE + `sd2_tpool` vision encoder |
| 96 | `[ ]` | [CompVis/stable-diffusion-v1-4](https://huggingface.co/CompVis/stable-diffusion-v1-4) | 332.1k | 7,067 | `text-to-image` | `-` / `-` | Unsupported — Diffusers pipeline (`model_index.json`) |
| 97 | `[ ]` | [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) | 289.6k | 7,080 | `text-to-image` | `-` / `-` | Gated (gated repo; unauthenticated HF fetch blocked) |
| 98 | `[ ]` | [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) | 283.1k | 16,233 | `text-to-image` | `-` / `-` | Gated (gated repo; unauthenticated HF fetch blocked) |
| 99 | `[x]` | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 269.4k | 9,014 | `image-text-to-text` | `qwen4_moe` / `Qwen4MoeForConditionalGeneration` | Supported — `vlm` (`qwen4_moe`) |
| 100 | `[ ]` | [meta-llama/Meta-Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B) | 111.2k | 6,751 | `text-generation` | `llama` / `LlamaForCausalLM` | Gated / Needs Auth (`llama` supported once accessible) |
