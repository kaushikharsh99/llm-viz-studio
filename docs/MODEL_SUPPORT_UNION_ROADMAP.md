# Master Union Hugging Face Model Support Roadmap

This document is the deduplicated **Hugging Face-only master union** of popular AI models across the three LLM/community benchmark catalogs, Sebastian Raschka's LLM Architecture Gallery (142 models), and curated multi-domain references. Proprietary API-only models (no public Hugging Face repository) and non-existent/removed repos (`401`/`404`) are strictly excluded.

## Executive Summary

| Metric | Count |
| --- | ---: |
| Verified Hugging Face `org/repo` Models | 1203 |
| Unique Architecture Keys (`model_type` / `_class_name` / canonical subfamily) | 463 |
| Level-1 Domain Families Covered by Union | 15 / 18 |
| Level-2 Subfamilies Covered by Union | 103 / 268 |

### Priority Tiers Across Union Repos

| Priority | Tier Meaning | Repo Count |
| --- | --- | ---: |
| P0 | Flagship & >= 1M monthly downloads / core foundation backbones | 157 |
| P1 | High-adoption multimodal, coder, reasoning & flagship diffusion models (>= 150k dl) | 647 |
| P2 | Established specialist & domain architectures (>= 25k dl) | 244 |
| P3 | Emerging & niche architectures (>= 5k dl) | 82 |
| P4 | Research checkpoints (>= 500 dl) | 45 |
| P5 | Frontier/low-download specialist Hugging Face releases | 28 |

## 3-Tier Hierarchical Architecture Compression

Rather than duplicating visual renderers and explanations per Hugging Face repository, LLMViz Studio organizes every verified checkpoint into three inherited layers:

1. **Tier 1 — Domain Family (`DomainFamilyRepresentation`):** Defines the macro spatial geometry, I/O tensor contracts, domain color coding, and specialized 3D Atlas visual grammar across all 18 domain families.
2. **Tier 2 — Subfamily Commonality (`SubfamilyRepresentation`):** Extracts shared attention mechanisms (MHA/GQA/MLA/Linear DeltaNet/SSM), feed-forward routing (Dense SwiGLU/MoE), positional schedules (RoPE/3D-RoPE/iRoPE), denoising schedules, and reusable SVG/3D step visuals across every repo sharing that subfamily.
3. **Tier 3 — Modular Architecture Manifest (`frontend/src/engine/models/`):** One lightweight JSON/TS manifest per unique architecture key (`model_type` / Diffusers `_class_name`) carrying only its architectural delta, default config signature, and representative HF repo IDs.

## Domain Family Summary

| # | Domain Family | Subfamilies with Union Models | Verified HF Repos | Unique Arch Keys |
| ---: | --- | ---: | ---: | ---: |
| 1 | Text & Sequence Language Models (`text`) | 19 | 553 | 161 |
| 2 | Multimodal & Any-to-Any Models (`multimodal`) | 17 | 161 | 89 |
| 3 | Computer Vision & Image Generation (`vision`) | 24 | 202 | 93 |
| 4 | Audio, Speech & Music (`audio`) | 16 | 118 | 48 |
| 5 | Video & Spatiotemporal Models (`video`) | 6 | 58 | 28 |
| 6 | 3D Geometry, Reconstruction & Generation (`spatial_3d`) | 3 | 32 | 11 |
| 7 | Biology, Protein & Omics (`bio_omics`) | 3 | 26 | 10 |
| 8 | Time-Series Forecasting & Anomaly Detection (`time_series`) | 3 | 16 | 5 |
| 9 | Robotics, VLA & Control Policies (`robotics_control`) | 2 | 11 | 5 |
| 10 | Medical Imaging & Clinical AI (`medical`) | 3 | 9 | 4 |
| 11 | Scientific ML & Physics Surrogates (`science_physics`) | 2 | 5 | 2 |
| 12 | Geospatial & Earth Observation (`geospatial`) | 1 | 5 | 2 |
| 13 | World Models & Interactive Simulators (`world_models`) | 2 | 3 | 3 |
| 14 | Tabular Deep Learning & Foundation Models (`tabular`) | 1 | 3 | 2 |
| 15 | Physiological Signals & BCI (ECG / EEG / EMG) (`biosignal`) | 1 | 1 | 1 |
| 16 | Graph & Geometric Relational Networks (`graph`) | 0 | 0 | 0 |
| 17 | Recommendation & Ranking Systems (`recommendation`) | 0 | 0 | 0 |
| 18 | Classical ML & Probabilistic Graphical Models (`classical_ml`) | 0 | 0 | 0 |

## Priority Rollout Buckets (P0 to P5)

### Priority P0 (157 HF Repos)

| Domain Family | Subfamily | Architecture Keys | Top Verified HF Repo IDs |
| --- | --- | --- | --- |
| `text` | `text.encoder_only_postln` | `bert, deberta-v2, distilbert, mpnet, roberta` | `sentence-transformers/all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`, `BAAI/bge-m3`, `google-bert/bert-base-uncased`, `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (+29 more) |
| `text` | `text.causal_dense_llm` | `gemma3_text, gpt2, llama, mistral, opt` | `openai-community/gpt2`, `Qwen/Qwen3-4B-Instruct-2507`, `Qwen/Qwen3-14B`, `Qwen/Qwen3-0.6B`, `facebook/opt-125m`, `Qwen/Qwen3-8B` (+20 more) |
| `audio` | `audio.asr_seq2seq` | `audio.asr_seq2seq, whisper` | `Systran/faster-whisper-small`, `openai/whisper-small`, `openai/whisper-base`, `openai/whisper-large-v3-turbo`, `openai/whisper-large-v3`, `Systran/faster-whisper-large-v3` (+1 more) |
| `text` | `text.causal_moe` | `deepseek_v3, gpt_oss, qwen3_5_moe, qwen3_moe` | `openai/gpt-oss-20b`, `Qwen/Qwen3.6-35B-A3B`, `deepseek-ai/DeepSeek-R1`, `openai/gpt-oss-120b`, `Qwen/Qwen3-Coder-30B-A3B-Instruct`, `deepseek-ai/DeepSeek-V3` (+1 more) |
| `audio` | `audio.ar_codec_tts_music` | `audio.ar_codec_tts_music, musicgen, qwen3_tts` | `Qwen/Qwen3-TTS-12Hz-1.7B-Base`, `ResembleAI/chatterbox`, `facebook/musicgen-medium`, `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`, `openbmb/VoxCPM2`, `Qwen/Qwen3-TTS-12Hz-0.6B-Base` |
| `audio` | `audio.speaker_diarization_vad` | `audio.speaker_diarization_vad` | `pyannote/speaker-diarization-3.1`, `pyannote/speaker-diarization-community-1`, `pyannote/wespeaker-voxceleb-resnet34-LM`, `pyannote/segmentation-3.0`, `speechbrain/spkrec-ecapa-voxceleb` |
| `multimodal` | `multimodal.dual_contrastive` | `clap, clip` | `openai/clip-vit-base-patch32`, `laion/clap-htsat-fused`, `laion/CLIP-ViT-B-32-laion2B-s34B-b79K`, `openai/clip-vit-large-patch14`, `openai/clip-vit-base-patch16` |
| `multimodal` | `multimodal.spatial_merger_vlm` | `glm5_next, moondream1, qwen2_5_vl, qwen3_vl` | `zai-org/GLM-5.3-Flash`, `Qwen/Qwen3-VL-8B-Instruct`, `Qwen/Qwen2.5-VL-7B-Instruct`, `vikhyatk/moondream2`, `Qwen/Qwen2.5-VL-3B-Instruct` |
| `multimodal` | `multimodal.unified_any_to_any` | `gemma4, gemma4_unified` | `google/gemma-4-31B-it`, `google/gemma-4-E4B-it`, `google/gemma-4-26B-A4B-it`, `google/gemma-4-E2B-it`, `google/gemma-4-12B-it` |
| `text` | `text.encoder_only_rope` | `gte, modernbert, nomic_bert` | `Alibaba-NLP/gte-multilingual-base`, `nomic-ai/nomic-embed-text-v1.5`, `Alibaba-NLP/gte-large-en-v1.5`, `answerdotai/ModernBERT-base`, `nomic-ai/nomic-embed-text-v1` |
| `vision` | `vision.diffusion_latent_unet` | `MiniMaxH3ImagePipeline, MiniMaxH3ModularPipeline, StableDiffusionPipeline, StableDiffusionXLPipeline` | `MiniMaxAI/MiniMax-H3`, `stabilityai/stable-diffusion-xl-base-1.0`, `stable-diffusion-v1-5/stable-diffusion-v1-5`, `SG161222/RealVisXL_V5.0`, `MiniMaxAI/MiniMax-H3-Image` |
| `text` | `text.encoder_decoder` | `bart, t5` | `google-t5/t5-small`, `facebook/bart-large-mnli`, `google-t5/t5-base`, `facebook/bart-large-cnn` |
| `text` | `text.hybrid_linear_attention` | `qwen3_5` | `Qwen/Qwen3.8-27B`, `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.6-27B` |
| `vision` | `vision.diffusion_mmdit_flow_matching` | `vision.diffusion_mmdit_flow_matching` | `Comfy-Org/Qwen-Image-2.1`, `Comfy-Org/Krea-2`, `Comfy-Org/Flux-2-Klein-4B`, `Comfy-Org/Flux-2-Dev` |
| `vision` | `vision.isotropic_vit` | `dinov2, vit` | `google/vit-base-patch16-224`, `facebook/dinov2-base`, `facebook/dinov2-small`, `Falconsai/nsfw_image_detection` |
| `spatial_3d` | `spatial_3d.3d_shape_generation` | `spatial_3d.3d_shape_generation` | `microsoft/TRELLIS.2-4B`, `microsoft/TRELLIS-image-large`, `stabilityai/stable-fast-3d` |
| `time_series` | `time_series.encoder_forecaster` | `t5` | `autogluon/chronos-2`, `amazon/chronos-2`, `amazon/chronos-bolt-small` |
| `video` | `video.diffusion_dit_flow_generation` | `LTXPipeline, video.diffusion_dit_flow_generation` | `Lightricks/LTX-2.5`, `Lightricks/LTX-Video`, `Lightricks/LTX-2.3` |
| `audio` | `audio.flow_diffusion_tts` | `audio.flow_diffusion_tts` | `coqui/XTTS-v2`, `SWivid/F5-TTS` |
| `audio` | `audio.waveform_ssl_encoder` | `wav2vec2, wavlm` | `microsoft/wavlm-large`, `facebook/wav2vec2-base-960h` |
| `multimodal` | `multimodal.multi_vision_backbone` | `deepseek_vl_v2, unlimited_ocr` | `baidu/Unlimited-OCR`, `deepseek-ai/DeepSeek-OCR` |
| `vision` | `vision.open_vocab_detection` | `grounding-dino, owlv2` | `IDEA-Research/grounding-dino-base`, `google/owlv2-base-patch16-ensemble` |
| `vision` | `vision.siglip_naflex_pooler` | `siglip` | `google/siglip2-base-patch16-224`, `google/siglip-so400m-patch14-384` |
| `audio` | `audio.mel_patch_encoder` | `audio-spectrogram-transformer` | `MIT/ast-finetuned-audioset-10-10-0.4593` |
| `audio` | `audio.neural_vocoder` | `audio.neural_vocoder` | `hexgrad/Kokoro-82M` |
| `multimodal` | `multimodal.audio_language_model` | `qwen3_asr` | `Qwen/Qwen3-ASR-1.7B` |
| `multimodal` | `multimodal.token_fusion_mlp` | `smolvlm` | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` |
| `multimodal` | `multimodal.vision_encoder_decoder` | `florence2` | `microsoft/Florence-2-base` |
| `text` | `text.causal_mla` | `glm_moe_dsa` | `zai-org/GLM-5.2` |
| `text` | `text.sparse_indexer_llm` | `deepseek_v32` | `deepseek-ai/DeepSeek-V3.2` |
| `time_series` | `time_series.seq2seq_forecaster` | `timesfm` | `google/timesfm-2.5-200m-pytorch` |
| `video` | `video.streaming_memory` | `sam3_video` | `facebook/sam3` |
| `vision` | `vision.depth_estimation_and_dpt` | `depth_anything` | `depth-anything/Depth-Anything-V2-Small-hf` |
| `vision` | `vision.object_detection_set` | `table-transformer` | `microsoft/table-transformer-structure-recognition` |

### Priority P1 (647 HF Repos)

| Domain Family | Subfamily | Architecture Keys | Top Verified HF Repo IDs |
| --- | --- | --- | --- |
| `text` | `text.causal_dense_llm` | `baichuan, biogpt, bloom, cohere2, domynedge` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, `mistralai/Mistral-7B-Instruct-v0.2`, `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B`, `meta-llama/Llama-3.2-3B-Instruct`, `meta-llama/Meta-Llama-3-8B-Instruct`, `Qwen/Qwen2.5-32B-Instruct` (+221 more) |
| `text` | `text.causal_moe` | `LongcatFlashNgramForCausalLM, afmoe, alice_ai, arctic, beam` | `Qwen/Qwen3-30B-A3B-Instruct-2507`, `unsloth/gpt-oss-20b-GGUF`, `deepseek-ai/DeepSeek-V3.1`, `ornith-ai/Ornith-1.5-35B-A3B`, `mistralai/Mistral-Large-4-1T-A52B`, `mistralai/Mixtral-8x7B-Instruct-v0.1` (+60 more) |
| `multimodal` | `multimodal.spatial_merger_vlm` | `JinaEmbeddingsV4Model, aria, dots_ocr, glm4v, glm4v_moe` | `Qwen/Qwen2-VL-2B-Instruct`, `ibm-granite/granite-docling-258M`, `MiniMaxAI/MiniMax-M3`, `Qwen/Qwen4-35B-A3B`, `Qwen/Qwen2-VL-7B-Instruct`, `microsoft/Phi-3.5-vision-instruct` (+53 more) |
| `text` | `text.encoder_only_postln` | `albert, bert, camembert, deberta, deberta-v2` | `intfloat/e5-base-v2`, `colbert-ir/colbertv2.0`, `sentence-transformers/LaBSE`, `almanach/camembert-base`, `sentence-transformers/multi-qa-MiniLM-L6-cos-v1`, `google-bert/bert-large-uncased` (+33 more) |
| `text` | `text.encoder_decoder` | `bart, indictrans, led, m2m_100, marian` | `google/flan-t5-base`, `amazon/chronos-t5-base`, `facebook/nllb-200-distilled-600M`, `amazon/chronos-t5-small`, `facebook/seamless-m4t-v2-large`, `google/flan-t5-large` (+31 more) |
| `text` | `text.causal_parallel_block` | `chatglm, codegen, cohere, falcon, gpt_neox` | `EleutherAI/pythia-70m`, `EleutherAI/gpt-neox-20b`, `microsoft/phi-2`, `EleutherAI/pythia-410m`, `tiiuae/falcon-7b`, `EleutherAI/gpt-j-6b` (+24 more) |
| `multimodal` | `multimodal.token_fusion_mlp` | `CogVLMForCausalLM, cohere2_vision, gemma3, llava, llava_next` | `google/gemma-3-4b-it`, `llava-hf/llava-1.5-7b-hf`, `google/medgemma-4b-it`, `google/gemma-3-12b-it`, `google/gemma-3-27b-it`, `unsloth/gemma-3-4b-it-GGUF` (+12 more) |
| `text` | `text.causal_mla` | `deepseek_v2, deepseek_v41, glm_moe_dsa, kimi_k2, kimi_k3` | `zai-org/GLM-5.3`, `deepseek-ai/DeepSeek-V4.1-Flash-1017`, `deepseek-ai/DeepSeek-V4.1-Flash`, `moonshotai/Kimi-K3`, `moonshotai/Kimi-K2-Instruct`, `moonshotai/Kimi-K3.1-Pro` (+10 more) |
| `vision` | `vision.isotropic_vit` | `deit, dinov2, vision.isotropic_vit, vit` | `facebook/dinov2-large`, `facebook/dino-vitb16`, `facebook/dinov2-giant`, `timm/mobilenetv3_large_100.ra_in1k`, `timm/inception_v4.tf_in1k`, `microsoft/rad-dino` (+9 more) |
| `vision` | `vision.diffusion_latent_unet` | `StableDiffusionInpaintPipeline, StableDiffusionPipeline, StableDiffusionXLPipeline` | `Lykon/dreamshaper-7`, `cagliostrolab/animagine-xl-4.0`, `RunDiffusion/Juggernaut-XL-v9`, `stabilityai/sdxl-turbo`, `stabilityai/sd-turbo`, `CompVis/stable-diffusion-v1-4` (+3 more) |
| `vision` | `vision.diffusion_mmdit_flow_matching` | `Flux2KleinPipeline, Flux2Pipeline, FluxPipeline, QwenImage21Pipeline, QwenImageEditPlusPipeline` | `Tongyi-MAI/Z-Image-Turbo`, `black-forest-labs/FLUX.2-klein-4B`, `Qwen/Qwen-Image`, `Qwen/Qwen-Image-Edit-2509`, `Qwen/Qwen-Image-2.1`, `black-forest-labs/FLUX.2-dev` (+2 more) |
| `multimodal` | `multimodal.dual_contrastive` | `align, clap, clip, multimodal.dual_contrastive` | `laion/clap-htsat-unfused`, `laion/larger_clap_general`, `laion/CLIP-ViT-H-14-laion2B-s32B-b79K`, `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`, `kakaobrain/align-base`, `facebook/metaclip-h14-fullcc2.5b` (+1 more) |
| `text` | `text.hybrid_linear_attention` | `inkling2, kimi_linear, minimax_m1, minimax_text_01, qwen3_5` | `Qwen/Qwen3.8-Flash-Next`, `thinkingmachines/Inkling-2-Small`, `Qwen/Qwen3-Next-80B-A3B-Instruct`, `NousResearch/Arete-27B`, `moonshotai/Kimi-Linear-48B-A3B-Base`, `MiniMaxAI/MiniMax-Text-01` (+1 more) |
| `video` | `video.diffusion_dit_flow_generation` | `HunyuanVideoTransformer3DModelPacked, LTX2Pipeline, WanPipeline, i2v, t2v` | `Lightricks/LTX-2`, `lllyasviel/FramePackI2V_HY`, `Wan-AI/Wan2.2-TI2V-5B-Diffusers`, `Wan-AI/Wan2.2-T2V-A14B-Diffusers`, `Wan-AI/Wan2.1-I2V-14B-480P`, `Wan-AI/Wan2.1-T2V-14B` |
| `vision` | `vision.dense_segmentation` | `BiRefNet, mask2former, segformer, segformerforsemanticsegmentation` | `ZhengPeng7/BiRefNet`, `nvidia/segformer-b2-finetuned-ade-512-512`, `facebook/mask2former-swin-large-ade-semantic`, `briaai/RMBG-2.0`, `nvidia/segformer-b0-finetuned-ade-512-512`, `briaai/RMBG-1.4` |
| `vision` | `vision.residual_cnn` | `regnet, resnet` | `microsoft/resnet-50`, `microsoft/resnet-18`, `facebook/regnet-y-040`, `microsoft/resnet-152`, `microsoft/resnet-34`, `microsoft/resnet-101` |
| `bio_omics` | `bio_omics.protein_language_model` | `esm` | `facebook/esm2_t33_650M_UR50D`, `facebook/esm2_t6_8M_UR50D`, `facebook/esm2_t12_35M_UR50D`, `biohub/esmfold_v1`, `facebook/esmfold_v1` |
| `spatial_3d` | `spatial_3d.3d_shape_generation` | `spatial_3d.3d_shape_generation` | `TencentARC/InstantMesh`, `stabilityai/TripoSR`, `tencent/Hunyuan3D-2`, `yyfz233/Pi3`, `tencent/Hunyuan3D-2.1` |
| `text` | `text.hybrid_ssm_transformer` | `nemotron_h` | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16`, `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`, `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`, `nvidia/NVIDIA-Nemotron-Nano-9B-v2`, `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4` |
| `vision` | `vision.modern_cnn` | `convnext, convnextv2, internimage` | `facebook/convnext-base-224-22k`, `facebook/convnextv2-base-22k-224`, `facebook/convnext-base-224`, `facebook/convnext-large-224`, `OpenGVLab/internimage_xl_22kto1k_384` |
| `audio` | `audio.waveform_ssl_encoder` | `hubert, wav2vec2, wavlm` | `microsoft/wavlm-base-plus`, `facebook/wav2vec2-large-960h-lv60-self`, `facebook/mms-1b-all`, `facebook/hubert-large-ll60k` |
| `text` | `text.encoder_only_rope` | `XLMRobertaForSequenceClassification, XLMRobertaModel, modernbert, nomic_bert` | `jinaai/jina-embeddings-v3`, `jinaai/jina-reranker-v2-base-multilingual`, `answerdotai/ModernBERT-large`, `nomic-ai/nomic-embed-vision-v1.5` |
| `vision` | `vision.hierarchical_transformer` | `swin, swinv2` | `microsoft/swin-base-patch4-window7-224`, `microsoft/swinv2-base-patch4-window12-192-22k`, `microsoft/swin-large-patch4-window7-224`, `microsoft/swin-large-patch4-window12-384` |
| `vision` | `vision.mobile_inverted_cnn` | `efficientnet, mobilenet_v1, mobilenet_v2` | `google/mobilenet_v2_1.0_224`, `google/efficientnet-b7`, `google/efficientnet-b0`, `google/mobilenet_v1_1.0_224` |
| `vision` | `vision.object_detection_set` | `detr, rt_detr, table-transformer, yolos` | `PekingU/rtdetr_r101vd_coco_o365`, `hustvl/yolos-small`, `microsoft/table-transformer-detection`, `facebook/detr-resnet-50` |
| `multimodal` | `multimodal.audio_language_model` | `qwen3_asr, voxtral` | `mistralai/Voxtral-Mini-3B-2507`, `Qwen/Qwen3-ForcedAligner-0.6B`, `Qwen/Qwen3-ASR-0.6B` |
| `multimodal` | `multimodal.early_fusion_moe_vlm` | `llama4` | `meta-llama/Llama-Guard-4-12B`, `meta-llama/Llama-4-Scout-17B-16E-Instruct`, `meta-llama/Llama-4-Maverick-17B-128E-Instruct` |
| `multimodal` | `multimodal.qformer_bridge` | `blip` | `Salesforce/blip-image-captioning-base`, `Salesforce/blip-vqa-base`, `Salesforce/blip-image-captioning-large` |
| `text` | `text.sparse_indexer_llm` | `deepseek_v32, deepseek_v4` | `deepseek-ai/DeepSeek-V4-Flash`, `deepseek-ai/DeepSeek-V4-Pro`, `deepseek-ai/DeepSeek-V3.2-Exp` |
| `audio` | `audio.asr_seq2seq` | `whisper` | `distil-whisper/distil-large-v3`, `openai/whisper-medium` |
| `multimodal` | `multimodal.cross_attention_vlm` | `mllama` | `meta-llama/Llama-3.2-11B-Vision-Instruct`, `meta-llama/Llama-3.2-90B-Vision-Instruct` |
| `multimodal` | `multimodal.thinker_talker_omni` | `personaplex, qwen3_omni_moe` | `nvidia/personaplex-7b-v1`, `Qwen/Qwen3-Omni-30B-A3B-Instruct` |
| `multimodal` | `multimodal.vision_encoder_decoder` | `florence2, vision-encoder-decoder` | `microsoft/trocr-base-printed`, `microsoft/Florence-2-large` |
| `vision` | `vision.depth_estimation_and_dpt` | `vision.depth_estimation_and_dpt` | `lpiccinelli/unidepth-v2-vitl14`, `depth-anything/DA3NESTED-GIANT-LARGE-1.1` |
| `vision` | `vision.diffusion_consistency_distilled` | `vision.diffusion_consistency_distilled` | `ByteDance/SDXL-Lightning`, `latent-consistency/lcm-lora-sdv1-5` |
| `vision` | `vision.diffusion_vae_tokenizer` | `AutoencoderKL` | `madebyollin/sdxl-vae-fp16-fix`, `stabilityai/sd-vae-ft-mse` |
| `vision` | `vision.masked_image_reconstruction` | `dinov3_vit` | `facebook/dinov3-vitl16-pretrain-lvd1689m`, `facebook/dinov3-vitb16-pretrain-lvd1689m` |
| `vision` | `vision.promptable_segmentation` | `sam` | `facebook/sam-vit-base`, `facebook/sam-vit-huge` |
| `vision` | `vision.siglip_naflex_pooler` | `siglip` | `google/siglip-base-patch16-224`, `google/siglip2-so400m-patch14-384` |
| `audio` | `audio.conformer_transducer` | `parakeet_tdt` | `nvidia/parakeet-tdt-0.6b-v3` |
| `audio` | `audio.conversational_speech_ar` | `audio.conversational_speech_ar` | `kyutai/moshiko-pytorch-bf16` |
| `audio` | `audio.fastconformer_aed` | `canary` | `nvidia/canary-1b-v2` |
| `audio` | `audio.neural_codec_rvq_fsq` | `mimi` | `kyutai/mimi` |
| `audio` | `audio.speech_unified_prepost` | `speecht5` | `microsoft/speecht5_tts` |
| `medical` | `medical.whole_slide_pathology` | `medical.whole_slide_pathology` | `MahmoodLab/CONCH` |
| `multimodal` | `multimodal.layout_aware_document` | `layoutlmv3` | `microsoft/layoutlmv3-base` |
| `spatial_3d` | `spatial_3d.multiview_reconstruction` | `spatial_3d.multiview_reconstruction` | `facebook/VGGT-1B` |
| `text` | `text.causal_conv_hybrid` | `lfm3` | `LiquidAI/LFM3-1.7B` |
| `text` | `text.efficient_attention_encoder` | `longformer` | `allenai/longformer-base-4096` |
| `text` | `text.looped_recurrent_depth` | `inkling2_loop` | `thinkingmachines/Inkling-2-Mini` |
| `text` | `text.vanilla_recurrent` | `text.vanilla_recurrent` | `facebook/fasttext-language-identification` |
| `time_series` | `time_series.encoder_forecaster` | `t5` | `amazon/chronos-bolt-base` |
| `video` | `video.diffusion_unet_temporal` | `StableVideoDiffusionPipeline` | `stabilityai/stable-video-diffusion-img2vid-xt` |
| `video` | `video.streaming_memory` | `sam2_video` | `facebook/sam2.1-hiera-large` |
| `vision` | `vision.ocr_pipeline_models` | `pp_doclayout_v3` | `PaddlePaddle/PP-DocLayoutV3_safetensors` |
| `vision` | `vision.open_vocab_detection` | `grounding-dino` | `IDEA-Research/grounding-dino-tiny` |
| `vision` | `vision.pose_keypoint` | `vitpose` | `usyd-community/vitpose-base-simple` |
| `world_models` | `world_models.joint_embedding_predictive` | `vjepa2` | `facebook/vjepa2-vitl-fpc64-256` |

### Priority P2 (244 HF Repos)

| Domain Family | Subfamily | Architecture Keys | Top Verified HF Repo IDs |
| --- | --- | --- | --- |
| `video` | `video.diffusion_dit_flow_generation` | `AllegroPipeline, CogVideoXImageToVideoPipeline, CogVideoXPipeline, HunyuanVideoPipeline, HunyuanVideoTransformer3DModel` | `Wan-AI/Wan2.1-VACE-14B`, `lllyasviel/FramePack_F1_I2V_HY_20250503`, `Wan-AI/Wan2.1-T2V-1.3B`, `Lightricks/LTX-2.5-Diffusers`, `Wan-AI/Wan2.1-I2V-14B-720P`, `Wan-AI/Wan2.2-TI2V-5B` (+24 more) |
| `vision` | `vision.diffusion_latent_unet` | `DDPMPipeline, IFPipeline, KolorsPipeline, LDMTextToImagePipeline, StableDiffusionInstructPix2PixPipeline` | `stabilityai/stable-diffusion-xl-refiner-1.0`, `InstantX/InstantID`, `Lykon/dreamshaper-8`, `diffusers/stable-diffusion-xl-1.0-inpainting-0.1`, `timbrooks/instruct-pix2pix`, `playgroundai/playground-v2.5-1024px-aesthetic` (+14 more) |
| `vision` | `vision.diffusion_mmdit_flow_matching` | `AuraFlowPipeline, ChromaPipeline, Flux2KleinPipeline, FluxFillPipeline, FluxKontextPipeline` | `Qwen/Qwen-Image-Edit`, `stabilityai/stable-diffusion-3.5-medium`, `black-forest-labs/FLUX.1-Kontext-dev`, `black-forest-labs/FLUX.2-klein-9B`, `black-forest-labs/FLUX.1-Fill-dev`, `stabilityai/stable-diffusion-3.5-large` (+14 more) |
| `audio` | `audio.ar_codec_tts_music` | `audio.ar_codec_tts_music, bark, dual_ar, musicgen, musicgen_melody` | `myshell-ai/MeloTTS-English`, `facebook/musicgen-small`, `Zyphra/Zonos-v0.1-transformer`, `facebook/audiogen-medium`, `parler-tts/parler-tts-mini-v1`, `m-a-p/YuE2-3B` (+10 more) |
| `audio` | `audio.flow_diffusion_tts` | `audio.flow_diffusion_tts, vibevoice, vits` | `FunAudioLLM/Fun-CosyVoice3-0.5B`, `facebook/mms-tts-eng`, `microsoft/VibeVoice-1.5B`, `IndexTeam/IndexTTS-2`, `FunAudioLLM/CosyVoice2-0.5B`, `facebook/mms-tts-hin` (+7 more) |
| `video` | `video.diffusion_unet_temporal` | `I2VGenXLPipeline, MotionAdapter, StableVideoDiffusionPipeline, TextToVideoSDPipeline, video.diffusion_unet_temporal` | `ByteDance/AnimateDiff-Lightning`, `stabilityai/stable-video-diffusion-img2vid`, `guoyww/animatediff-motion-adapter-v1-5-2`, `KwaiVGI/LivePortrait`, `fudan-generative-ai/hallo`, `damo-vilab/text-to-video-ms-1.7b` (+5 more) |
| `audio` | `audio.conformer_transducer` | `audio.conformer_transducer, cohere_asr_v2, moonshine_streaming, nemotron_asr_streaming, parakeet_ctc` | `nvidia/parakeet-tdt-0.6b-v2`, `nvidia/nemotron-speech-streaming-en-0.6b`, `nvidia/parakeet-ctc-1.1b`, `UsefulSensors/moonshine-streaming-medium`, `CohereLabs/cohere-transcribe-2.0`, `nvidia/canary-qwen-2.5b` (+4 more) |
| `multimodal` | `multimodal.audio_language_model` | `granite_speech, multimodal.audio_language_model, phi4mm, qwen2_audio, ultravox` | `Qwen/Qwen2-Audio-7B-Instruct`, `microsoft/Phi-4-multimodal-instruct`, `ibm-granite/granite-speech-5.0-2b`, `fixie-ai/ultravox-v0_5-llama-3_2-1b`, `ibm-granite/granite-speech-3.3-2b`, `mistralai/Voxtral-Small-24B-2507` (+3 more) |
| `vision` | `vision.depth_estimation_and_dpt` | `depth_anything, depth_pro, dpt, vision.depth_estimation_and_dpt, zoedepth` | `LiheYoung/depth-anything-large-hf`, `depth-anything/Depth-Anything-V2-Large-hf`, `depth-anything/Depth-Anything-V2-Base-hf`, `depth-anything/DA3-LARGE`, `Intel/dpt-hybrid-midas`, `depth-anything/DA3-LARGE-1.1` (+3 more) |
| `multimodal` | `multimodal.unified_any_to_any` | `OmniGen2Pipeline, Showo, bagel, gemma3n, multi_modality` | `google/gemma-3n-E2B-it`, `google/gemma-3n-E4B-it`, `ByteDance-Seed/BAGEL-7B-MoT`, `deepseek-ai/Janus-Pro-7B`, `OmniGen2/OmniGen2`, `showlab/show-o` (+1 more) |
| `multimodal` | `multimodal.vision_encoder_decoder` | `pix2struct, vision-encoder-decoder` | `microsoft/trocr-large-printed`, `microsoft/trocr-base-handwritten`, `vikp/surya_rec2`, `vikp/texify`, `naver-clova-ix/donut-base`, `google/pix2struct-base` (+1 more) |
| `audio` | `audio.waveform_ssl_encoder` | `hubert, wav2vec2` | `jonatasgrosman/wav2vec2-large-xlsr-53-english`, `facebook/wav2vec2-large-xlsr-53`, `facebook/hubert-large-ls960-ft`, `facebook/wav2vec2-large-960h`, `ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition`, `facebook/mms-300m` |
| `multimodal` | `multimodal.thinker_talker_omni` | `cosmos3_omni, minicpmo, muse_spark, nemotron_h_omni, qwen2_5_omni` | `openbmb/MiniCPM-o-4_5`, `Qwen/Qwen2.5-Omni-7B`, `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`, `openbmb/MiniCPM-o-2_6`, `meta-models/Muse-Spark-Open-816B-A42B`, `nvidia/Cosmos3-Super-Text2Image` |
| `vision` | `vision.diffusion_spatial_control_adapters` | `ControlNetModel, T2IAdapter` | `diffusers/controlnet-canny-sdxl-1.0`, `lllyasviel/control_v11p_sd15_canny`, `lllyasviel/control_v11p_sd15_openpose`, `lllyasviel/sd-controlnet-canny`, `TencentARC/t2i-adapter-canny-sdxl-1.0`, `TencentARC/t2iadapter_canny_sd14v1` |
| `audio` | `audio.asr_seq2seq` | `audio.asr_seq2seq, moonshine, whisper` | `openai/whisper-large-v2`, `distil-whisper/distil-medium.en`, `FunAudioLLM/SenseVoiceSmall`, `UsefulSensors/moonshine-base`, `funasr/paraformer-zh` |
| `audio` | `audio.conversational_speech_ar` | `csm, gradium_phonon_tts, stt, tts` | `kyutai/tts-1.6b-en_fr`, `gradium/phonon-40m-multilingual`, `gradium/phonon-40m-en`, `sesame/csm-1b`, `kyutai/stt-2.6b-en` |
| `vision` | `vision.diffusion_class_dit` | `HunyuanDiTPipeline, Lumina2Pipeline, PixArtAlphaPipeline, PixArtSigmaPipeline, vision.diffusion_class_dit` | `PixArt-alpha/PixArt-Sigma-XL-2-1024-MS`, `PixArt-alpha/PixArt-XL-2-1024-MS`, `Alpha-VLLM/Lumina-Image-2.0`, `Tencent-Hunyuan/HunyuanDiT-Diffusers`, `Alpha-VLLM/Lumina-Next-SFT` |
| `bio_omics` | `bio_omics.protein_language_model` | `BertForMaskedLM, esm, molformer` | `Rostlab/prot_bert`, `ibm-research/MoLFormer-XL-both-10pct`, `ibm/MoLFormer-XL-both-10pct`, `facebook/esm2_t36_3B_UR50D` |
| `time_series` | `time_series.seq2seq_forecaster` | `time_series.seq2seq_forecaster, tinytimemixer` | `ibm-granite/granite-timeseries-ttm-r2`, `AutonLab/MOMENT-1-large`, `Salesforce/moirai-1.1-R-small`, `Datadog/Toto-Open-Base-1.0` |
| `vision` | `vision.object_detection_set` | `rt_detr, vision.object_detection_set` | `PekingU/rtdetr_r50vd`, `Ultralytics/YOLOv8`, `Ultralytics/YOLO11`, `Ultralytics/YOLO26` |
| `audio` | `audio.diffusion_latent_and_dit` | `acestep, audio.diffusion_latent_and_dit` | `ACE-Music/Ace-Step1.5`, `stabilityai/stable-audio-3-medium`, `google/magenta-realtime-2` |
| `audio` | `audio.neural_codec_rvq_fsq` | `dac, encodec, neucodec` | `descript/dac_44khz`, `neuphonic/neucodec`, `facebook/encodec_24khz` |
| `robotics_control` | `robotics_control.vla_robotics` | `openvla, robotics_control.vla_robotics` | `lerobot/smolvla_base`, `openvla/openvla-7b`, `lerobot/pi05_libero_finetuned_v044` |
| `spatial_3d` | `spatial_3d.multiview_reconstruction` | `spatial_3d.multiview_reconstruction` | `facebook/map-anything-apache`, `naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric`, `facebook/map-anything` |
| `vision` | `vision.diffusion_linear_attention_dit` | `SanaPipeline, vision.diffusion_linear_attention_dit` | `Efficient-Large-Model/Sana_1600M_1024px`, `Efficient-Large-Model/Sana-Video_2.5`, `Efficient-Large-Model/Sana_1600M_1024px_diffusers` |
| `bio_omics` | `bio_omics.dna_genomic_language_model` | `bio_omics.dna_genomic_language_model` | `zhihan1996/DNABERT-2-117M`, `arcinstitute/evo2_40b` |
| `medical` | `medical.whole_slide_pathology` | `medical.whole_slide_pathology` | `MahmoodLab/UNI`, `paige-ai/Virchow2` |
| `multimodal` | `multimodal.multi_vision_backbone` | `cambrian_llama, deepseek_vl_v2` | `deepseek-ai/deepseek-vl2`, `nyu-visionx/cambrian-8b` |
| `multimodal` | `multimodal.qformer_bridge` | `blip-2, instructblip` | `Salesforce/blip2-opt-2.7b`, `Salesforce/instructblip-vicuna-7b` |
| `tabular` | `tabular.row_column_pfn` | `tabular.row_column_pfn` | `Prior-Labs/TabPFN-v2-reg`, `Prior-Labs/TabPFN-v2-clf` |
| `text` | `text.causal_conv_hybrid` | `lfm2, lfm2_moe` | `LiquidAI/LFM2.5-350M`, `LiquidAI/LFM2.5-8B-A1B` |
| `vision` | `vision.dense_segmentation` | `oneformer, segformer` | `nvidia/segformer-b5-finetuned-ade-640-640`, `shi-labs/oneformer_ade20k_swin_large` |
| `vision` | `vision.diffusion_consistency_distilled` | `vision.diffusion_consistency_distilled` | `ByteDance/Hyper-SD`, `latent-consistency/lcm-lora-sdxl` |
| `vision` | `vision.masked_image_reconstruction` | `dinov3_vit, vit_mae` | `facebook/dinov3-vith16plus-pretrain-lvd1689m`, `facebook/vit-mae-base` |
| `audio` | `audio.enhancement_separation` | `audio.enhancement_separation` | `inworld/voice-isolator` |
| `audio` | `audio.neural_vocoder` | `audio.neural_vocoder` | `nvidia/bigvgan_v2_24khz_100band_256x` |
| `multimodal` | `multimodal.late_interaction_retrieval` | `multimodal.late_interaction_retrieval` | `vidore/colqwen2-v1.0` |
| `multimodal` | `multimodal.layout_aware_document` | `layoutlmv2` | `microsoft/layoutxlm-base` |
| `multimodal` | `multimodal.perceiver_resampler` | `multimodal.perceiver_resampler` | `openflamingo/OpenFlamingo-9B-vitl-mpt7b` |
| `spatial_3d` | `spatial_3d.3d_shape_generation` | `spatial_3d.3d_shape_generation` | `tencent/Hunyuan3D-2mini` |
| `text` | `text.discrete_diffusion_lm` | `llada` | `GSAI-ML/LLaDA-8B-Instruct` |
| `text` | `text.efficient_attention_encoder` | `big_bird` | `google/bigbird-roberta-base` |
| `text` | `text.hybrid_ssm_transformer` | `nemotron_h` | `nvidia/Nemotron-H-8B-Base-8K` |
| `text` | `text.permutation_lm` | `xlnet` | `xlnet/xlnet-base-cased` |
| `text` | `text.pure_ssm_mamba` | `mamba` | `state-spaces/mamba-130m-hf` |
| `video` | `video.streaming_memory` | `sam2_video` | `facebook/sam2.1-hiera-base-plus` |
| `vision` | `vision.open_vocab_detection` | `owlvit` | `google/owlvit-base-patch32` |
| `vision` | `vision.optical_flow_tracking` | `vision.optical_flow_tracking` | `facebook/cotracker3` |

### Priority P3 (82 HF Repos)

| Domain Family | Subfamily | Architecture Keys | Top Verified HF Repo IDs |
| --- | --- | --- | --- |
| `text` | `text.hybrid_ssm_transformer` | `bailing_hybrid, falcon_h1, granitemoehybrid, jamba, stripedhyena` | `Zyphra/Zamba2-7B-instruct`, `tiiuae/Falcon-H1-7B-Instruct`, `ai21labs/Jamba-v0.1`, `inclusionAI/Ling-2.6-1T`, `togethercomputer/evo-1-131k-base`, `fdtn-ai/antares-1b` (+4 more) |
| `vision` | `vision.object_detection_set` | `deformable_detr, detr, vision.object_detection_set, yolos` | `jameslahm/yoloe`, `SenseTime/deformable-detr`, `facebook/detr-resnet-101`, `hustvl/yolos-base`, `Ultralytics/YOLOv5`, `jameslahm/yolov10x` (+1 more) |
| `audio` | `audio.diffusion_latent_and_dit` | `AudioLDM2Pipeline, MossSoundEffectPipeline, audio.diffusion_latent_and_dit, minimax_music3` | `stabilityai/stable-audio-open-1.0`, `stabilityai/stable-audio-open-small`, `cvssp/audioldm2`, `OpenMOSS-Team/MOSS-SoundEffect-v2.0`, `MiniMaxAI/MiniMax-Music3` |
| `text` | `text.linear_rnn_xlstm` | `recurrent_gemma, rwkv6, text.linear_rnn_xlstm, xlstm` | `BlinkDL/rwkv-7-world`, `google/recurrentgemma-2b-it`, `NX-AI/xLSTM-7b`, `RWKV/v6-Finch-7B-HF`, `google/recurrentgemma-9b-it` |
| `vision` | `vision.promptable_segmentation` | `sam, vision.promptable_segmentation` | `wanglab/medsam-vit-base`, `flaviagiammarino/medsam-vit-base`, `An-619/FastSAM`, `dhkim2810/MobileSAM`, `yunyangx/EfficientSAM` |
| `spatial_3d` | `spatial_3d.3d_shape_generation` | `TripoSGPipeline, Zero123PlusPipeline, spatial_3d.3d_shape_generation` | `apple/Sharp`, `Stable-X/trellis-normal-v0-1`, `VAST-AI/TripoSG`, `sudo-ai/zero123plus-v1.2` |
| `vision` | `vision.depth_estimation_and_dpt` | `MarigoldDepthPipeline, depth_anything, dpt` | `Intel/dpt-large`, `LiheYoung/depth-anything-small-hf`, `prs-eth/marigold-depth-v1-1`, `prs-eth/marigold-depth-v1-0` |
| `geospatial` | `geospatial.geospatial_foundation_model` | `geospatial.geospatial_foundation_model` | `ibm-esa-geospatial/TerraMind-1.0-base`, `ibm-nasa-geospatial/Prithvi-EO-2.0-300M`, `ibm-nasa-geospatial/Prithvi-EO-2.0-600M` |
| `text` | `text.pure_ssm_mamba` | `mamba, mamba2, text.pure_ssm_mamba` | `mistralai/Mamba-Codestral-7B-v0.1`, `state-spaces/mamba-2.8b-hf`, `state-spaces/mamba2-2.7b` |
| `time_series` | `time_series.seq2seq_forecaster` | `time_series.seq2seq_forecaster, timesfm` | `google/timesfm-2.0-500m-pytorch`, `Salesforce/moirai-1.0-R-base`, `Salesforce/moirai-1.1-R-large` |
| `vision` | `vision.dense_segmentation` | `mask2former, vision.dense_segmentation` | `facebook/mask2former-swin-large-coco-panoptic`, `facebook/mask2former-swin-large-coco-instance`, `xdecoder/SEEM` |
| `vision` | `vision.super_resolution` | `swin2sr, vision.super_resolution` | `caidas/swin2SR-classical-sr-x2-64`, `ai-forever/Real-ESRGAN`, `Kijai/SUPIR_pruned` |
| `bio_omics` | `bio_omics.protein_language_model` | `EsmForMaskedLM, esm` | `facebook/esm1v_t33_650M_UR90S_1`, `InstaDeepAI/nucleotide-transformer-v2-500m-multi-species` |
| `multimodal` | `multimodal.late_interaction_retrieval` | `multimodal.late_interaction_retrieval` | `vidore/colpali-v1.2`, `vidore/colpali-v1.3` |
| `text` | `text.causal_conv_hybrid` | `lfm2` | `LiquidAI/LFM2-1.2B`, `LiquidAI/LFM2.5-1.2B-Thinking` |
| `text` | `text.looped_recurrent_depth` | `dory, ouro` | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16`, `ByteDance/Ouro-2.6B-Thinking` |
| `vision` | `vision.masked_image_reconstruction` | `beit` | `microsoft/beit-base-patch16-224-pt22k-ft22k`, `microsoft/beit-base-patch16-224` |
| `audio` | `audio.enhancement_separation` | `audio.enhancement_separation` | `google/magenta-realtime-3` |
| `bio_omics` | `bio_omics.dna_genomic_language_model` | `enformer` | `EleutherAI/enformer-official-rough` |
| `medical` | `medical.medical_segmentation` | `medical.medical_segmentation` | `microsoft/BiomedParse` |
| `multimodal` | `multimodal.encoder_free_vlm` | `fuyu` | `adept/fuyu-8b` |
| `multimodal` | `multimodal.fusion_encoder_vl` | `kosmos-2` | `microsoft/kosmos-2-patch14-224` |
| `robotics_control` | `robotics_control.vla_robotics` | `robotics_control.vla_robotics` | `lerobot/act_aloha_sim_transfer_cube_human` |
| `spatial_3d` | `spatial_3d.multiview_reconstruction` | `spatial_3d.multiview_reconstruction` | `naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt` |
| `tabular` | `tabular.row_column_pfn` | `tabfm` | `google/tabfm-1.0.0-pytorch` |
| `text` | `text.causal_ternary_bitnet` | `bitnet` | `microsoft/bitnet-b1.58-2B-4T` |
| `text` | `text.efficient_attention_encoder` | `reformer` | `google/reformer-crime-and-punishment` |
| `video` | `video.factorized_spatiotemporal_transformer` | `timesformer` | `facebook/timesformer-base-finetuned-k400` |
| `video` | `video.joint_spatiotemporal_transformer` | `video.joint_spatiotemporal_transformer` | `OpenGVLab/InternVideo2-Stage2_1B-224p-f4` |
| `video` | `video.masked_video_pretraining` | `videomae` | `MCG-NJU/videomae-base` |
| `video` | `video.streaming_memory` | `sam2_video` | `facebook/sam2-hiera-large` |
| `vision` | `vision.diffusion_prior_cascade_unclip` | `StableCascadeDecoderPipeline` | `stabilityai/stable-cascade` |
| `vision` | `vision.pose_keypoint` | `vision.pose_keypoint` | `yzd-v/DWPose` |
| `world_models` | `world_models.joint_embedding_predictive` | `ijepa` | `facebook/ijepa_vith14_1k` |

### Priority P4 (45 HF Repos)

| Domain Family | Subfamily | Architecture Keys | Top Verified HF Repo IDs |
| --- | --- | --- | --- |
| `audio` | `audio.diffusion_latent_and_dit` | `ACEStepTransformer2DModel, AudioLDMPipeline, audio.diffusion_latent_and_dit, diffrhythm` | `ACE-Music/ACE-Music-V1-Flash`, `cvssp/audioldm-s-full-v2`, `cvssp/audioldm-m-full`, `ASLP-lab/DiffRhythm-base`, `ASLP-lab/DiffRhythm-full`, `declare-lab/tango2` (+3 more) |
| `spatial_3d` | `spatial_3d.3d_shape_generation` | `MVDiffusionImagePipeline, ShapEPipeline, Zero123Pipeline, shape_opt, spatial_3d.3d_shape_generation` | `openai/shap-e`, `stabilityai/stable-point-aware-3d`, `tencent/HY-World-2.0`, `Yiwen-ntu/MeshAnythingV2`, `flamehaze1115/wonder3d-v1.0`, `ashawkey/zero123-xl-diffusers` (+1 more) |
| `bio_omics` | `bio_omics.protein_language_model` | `bio_omics.protein_language_model, esm, progen` | `EvolutionaryScale/esmc-300m-2024-12`, `biohub/esm3-sm-open-v1`, `EvolutionaryScale/esm3-sm-open-v1`, `facebook/esm2_t48_15B_UR50D`, `EvolutionaryScale/esmc-600m-2024-12`, `hugohrban/progen2-large` |
| `robotics_control` | `robotics_control.vla_robotics` | `gr00t_n1, gr00t_n1_5, robotics_control.vla_robotics` | `nvidia/GR00T-N1.5-3B`, `SteelmanLabs/Dexter-1-0.8B`, `nvidia/GR00T-N1-2B`, `rail-berkeley/octo-base-1.5` |
| `bio_omics` | `bio_omics.dna_genomic_language_model` | `bio_omics.dna_genomic_language_model, hyenadna` | `LongSafari/hyenadna-large-1m-seqlen-hf`, `arcinstitute/evo2_7b`, `LongSafari/hyenadna-medium-160k-seqlen-hf` |
| `time_series` | `time_series.seq2seq_forecaster` | `time_series.seq2seq_forecaster` | `Salesforce/moirai-1.0-R-large`, `google/timesfm-1.0-200m`, `time-series-foundation-models/Lag-Llama` |
| `vision` | `vision.diffusion_prior_cascade_unclip` | `Kandinsky3Pipeline, KandinskyV22Pipeline, WuerstchenDecoderPipeline` | `kandinsky-community/kandinsky-2-2-decoder`, `kandinsky-community/kandinsky-3`, `warp-ai/wuerstchen` |
| `audio` | `audio.speaker_diarization_vad` | `audio.speaker_diarization_vad` | `speechbrain/tts-tacotron2-ljspeech`, `speechbrain/asr-crdnn-rnnlm-librispeech` |
| `audio` | `audio.speech_emotion_prosody` | `audio.speech_emotion_prosody` | `microsoft/OmniParser-v2.0` |
| `audio` | `audio.speech_unified_prepost` | `speecht5` | `microsoft/speecht5_asr` |
| `geospatial` | `geospatial.geospatial_foundation_model` | `geospatial.geospatial_foundation_model` | `ibm-nasa-geospatial/Prithvi-EO-1.0-100M` |
| `medical` | `medical.radiology_vision_language` | `chexagent` | `StanfordAIMI/CheXagent-8b` |
| `multimodal` | `multimodal.image_prefix_captioner` | `git` | `xai-org/grok-2` |
| `robotics_control` | `robotics_control.offline_rl_policy` | `decision_transformer` | `edbeeching/decision-transformer-gym-hopper-medium` |
| `time_series` | `time_series.patch_transformer_forecaster` | `patchtst` | `ibm-granite/granite-timeseries-patchtst` |
| `vision` | `vision.diffusion_consistency_distilled` | `ConsistencyModelPipeline` | `openai/diffusers-ct_imagenet64` |

### Priority P5 (28 HF Repos)

| Domain Family | Subfamily | Architecture Keys | Top Verified HF Repo IDs |
| --- | --- | --- | --- |
| `spatial_3d` | `spatial_3d.3d_shape_generation` | `DetailGen3DPipeline, StableUnCLIPImg2ImgPipeline, spatial_3d.3d_shape_generation` | `VAST-AI/DetailGen3D`, `pengHTYX/MacLab-Era3D-512-6view`, `stabilityai/stable-zero123`, `stepfun-ai/Step1X-3D`, `Zhengyi/CRM` |
| `bio_omics` | `bio_omics.protein_structure_prediction` | `bio_omics.protein_structure_prediction` | `boltz-community/boltz-1`, `boltz-community/boltz-2`, `chaidiscovery/chai-1` |
| `science_physics` | `science_physics.graph_neural_operator` | `science_physics.graph_neural_operator` | `facebook/UMA`, `facebook/OMol25`, `microsoft/mattergen` |
| `medical` | `medical.medical_segmentation` | `medical.medical_segmentation` | `MONAI/maisi_ct_generative`, `MONAI/vista3d` |
| `robotics_control` | `robotics_control.vla_robotics` | `robotics_control.vla_robotics` | `lerobot/pi0`, `physical-intelligence/fast` |
| `science_physics` | `science_physics.weather_climate_model` | `science_physics.weather_climate_model` | `microsoft/aurora`, `tungnd/climax` |
| `vision` | `vision.optical_flow_tracking` | `vision.optical_flow_tracking` | `VideoCrafter/VideoCrafter2`, `wyysf/CraftsMan` |
| `audio` | `audio.voice_conversion` | `audio.voice_conversion` | `Plachta/Seed-VC` |
| `biosignal` | `biosignal.ecg_encoder` | `biosignal.ecg_encoder` | `wanglab/ecg-fm` |
| `geospatial` | `geospatial.geospatial_foundation_model` | `geovit+dofa` | `made-with-clay/Clay` |
| `medical` | `medical.radiology_vision_language` | `medical.radiology_vision_language` | `lion-ai/MedImageInsights` |
| `medical` | `medical.whole_slide_pathology` | `medical.whole_slide_pathology` | `dptech/Uni-Mol-Models` |
| `spatial_3d` | `spatial_3d.gaussian_splatting` | `spatial_3d.gaussian_splatting` | `ashawkey/LGM` |
| `spatial_3d` | `spatial_3d.multiview_reconstruction` | `spatial_3d.multiview_reconstruction` | `Ruicheng/moge-2-vitl` |
| `text` | `text.vanilla_recurrent` | `text.vanilla_recurrent` | `nvidia/Llama-3.1-NemoGuard-8B-content-safety` |
| `world_models` | `world_models.video_diffusion_dynamics` | `world_models.video_diffusion_dynamics` | `Etched/oasis-500m` |

## Full Taxonomy Catalog by Family, Subfamily & Common Traits

### Family: Text & Sequence Language Models (`text`)

#### `text.causal_dense_llm` — Causal Dense LLM Decoder (253 HF repos, 41 arch keys)

- **Priority:** `P1` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Shared Architecture Keys:** `baichuan`, `biogpt`, `bloom`, `cohere2`, `domynedge`, `exaone`, `gemma`, `gemma2`, `gemma3_text`, `glm4`, `gpt2`, `gpt_bigcode` (+29 more)

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `gpt2` | `openai-community/gpt2` |
| P0 | `qwen3` | `Qwen/Qwen3-4B-Instruct-2507` |
| P0 | `qwen3` | `Qwen/Qwen3-14B` |
| P0 | `qwen3` | `Qwen/Qwen3-0.6B` |
| P0 | `opt` | `facebook/opt-125m` |
| P0 | `qwen3` | `Qwen/Qwen3-8B` |
| P0 | `qwen2` | `Qwen/Qwen2.5-7B-Instruct` |
| P0 | `qwen3` | `Qwen/Qwen3-Embedding-0.6B` |
| P0 | `qwen3` | `Qwen/Qwen3-32B` |
| P0 | `qwen2` | `Qwen/Qwen2.5-1.5B-Instruct` |
| P0 | `llama` | `meta-llama/Llama-3.1-8B-Instruct` |
| P0 | `qwen2` | `Qwen/Qwen2.5-0.5B-Instruct` |
| P0 | `qwen3` | `Qwen/Qwen3-4B` |
| P0 | `qwen3` | `Qwen/Qwen3-Reranker-4B` |
| P0 | `qwen2` | `Qwen/Qwen2.5-3B-Instruct` |
| P0 | `qwen3` | `Qwen/Qwen3-1.7B` |
| P0 | `qwen3` | `Qwen/Qwen3-Embedding-8B` |
| P0 | `qwen3` | `Qwen/Qwen3-Embedding-4B` |
| P0 | `mistral` | `mistralai/Mistral-7B-Instruct-v0.3` |
| P0 | `llama` | `meta-llama/Llama-3.2-1B-Instruct` |
| P0 | `gpt2` | `openai-community/gpt2-large` |
| P0 | `qwen2` | `Qwen/Qwen2.5-Coder-7B-Instruct` |
| P0 | `gemma3_text` | `google/embeddinggemma-300m` |
| P0 | `llama` | `HuggingFaceTB/SmolLM2-135M-Instruct` |
| P0 | `qwen3` | `Qwen/Qwen3-Reranker-0.6B` |
| P0 | `qwen2` | `Qwen/Qwen2.5-7B-Instruct-AWQ` |
| P1 | `llama` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` |
| P1 | `mistral` | `mistralai/Mistral-7B-Instruct-v0.2` |
| P1 | `qwen2` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B` |
| P1 | `llama` | `meta-llama/Llama-3.2-3B-Instruct` |
| P1 | `llama` | `meta-llama/Meta-Llama-3-8B-Instruct` |
| P1 | `qwen2` | `Qwen/Qwen2.5-32B-Instruct` |
| P1 | `qwen3` | `Qwen/Qwen3-0.6B-Base` |
| P1 | `llama` | `meta-llama/Llama-3.2-1B` |
| P1 | `qwen2` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` |
| P1 | `gemma2` | `google/gemma-2-9b-it` |
| P1 | `bloom` | `bigscience/bloom-560m` |
| P1 | `qwen2` | `Qwen/Qwen2.5-Coder-32B-Instruct` |
| P1 | `llama` | `meta-llama/Llama-3.1-8B` |
| P1 | `llama` | `meta-llama/Llama-3.1-70B-Instruct` |
| P1 | `exaone` | `LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct` |
| P1 | `llama` | `meta-llama/Llama-3.3-70B-Instruct` |
| P1 | `llama` | `NousResearch/Hermes-3-Llama-3.1-8B` |
| P1 | `qwen2` | `Qwen/Qwen2.5-14B-Instruct` |
| P1 | `phi3` | `microsoft/Phi-4-mini-instruct` |
| P1 | `llama` | `meta-llama/Llama-3.2-3B` |
| P1 | `phi3` | `microsoft/Phi-3-mini-4k-instruct` |
| P1 | `qwen2` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` |
| P1 | `gemma2` | `google/gemma-2-2b-it` |
| P1 | `qwen3` | `unsloth/Qwen3-8B-GGUF` |
| P1 | `phi3` | `microsoft/phi-4` |
| P1 | `llama` | `HuggingFaceTB/SmolLM2-360M-Instruct` |
| P1 | `llama` | `HuggingFaceTB/SmolLM2-1.7B-Instruct` |
| P1 | `llama` | `HuggingFaceTB/SmolLM-135M` |
| P1 | `mistral` | `mistralai/Mistral-7B-v0.1` |
| P1 | `gemma3_text` | `google/gemma-3-1b-it` |
| P1 | `text.causal_dense_llm` | `bartowski/Llama-3.2-3B-Instruct-GGUF` |
| P1 | `mistral` | `mistralai/Ministral-8B-Instruct-2410` |
| P1 | `qwen2` | `Qwen/Qwen2-7B-Instruct` |
| P1 | `llama` | `Salesforce/Llama-xLAM-2-8b-fc-r` |
| P1 | `qwen3` | `Qwen/Qwen3-4B-Thinking-2507` |
| P1 | `text.causal_dense_llm` | `unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF` |
| P1 | `opt` | `facebook/opt-350m` |
| P1 | `smollm3` | `HuggingFaceTB/SmolLM3-3B` |
| P1 | `qwen2` | `Qwen/Qwen2.5-72B-Instruct` |
| P1 | `gpt2` | `openai-community/gpt2-medium` |
| P1 | `mistral` | `allenai/wildguard` |
| P1 | `llama` | `meta-llama/Llama-2-13b-chat-hf` |
| P1 | `phi3` | `microsoft/Phi-3-mini-128k-instruct` |
| P1 | `llama` | `meta-llama/Llama-2-7b-hf` |
| P1 | `phi3` | `microsoft/Phi-3.5-mini-instruct` |
| P1 | `smollm3` | `HuggingFaceTB/SmolLM3-3B-Base` |
| P1 | `text.causal_dense_llm` | `bartowski/Qwen2.5-Coder-7B-Instruct-GGUF` |
| P1 | `llama` | `meta-llama/Meta-Llama-3-8B` |
| P1 | `gemma` | `google/gemma-2b` |
| P1 | `olmo3` | `allenai/Olmo-3-1025-7B` |
| P1 | `llama` | `meta-llama/Llama-Guard-3-8B` |
| P1 | `llama` | `meta-llama/Llama-2-7b-chat-hf` |
| P1 | `mistral` | `mistralai/Mistral-Small-24B-Instruct-2501` |
| P1 | `mistral` | `TheBloke/Mistral-7B-Instruct-v0.2-GGUF` |
| P1 | `llama` | `unsloth/Llama-3.2-3B-Instruct-GGUF` |
| P1 | `llama` | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` |
| P1 | `mistral` | `mistralai/Mistral-Nemo-Instruct-2407` |
| P1 | `seed_oss` | `ByteDance-Seed/Seed-OSS-36B-Instruct` |
| P1 | `qwen3` | `Qwen/Qwen3-Reranker-8B` |
| P1 | `gpt2` | `openai-community/gpt2-xl` |
| P1 | `gemma3_text` | `google/gemma-3-270m` |
| P1 | `qwen2` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B` |
| P1 | `llama` | `lmsys/vicuna-7b-v1.5` |
| P1 | `mistral` | `HuggingFaceH4/zephyr-7b-beta` |
| P1 | `gemma3_text` | `google/medgemma-27b-text-it` |
| P1 | `llama` | `deepseek-ai/deepseek-coder-6.7b-instruct` |
| P1 | `gpt_neo` | `EleutherAI/gpt-neo-125m` |
| P1 | `opt` | `facebook/opt-1.3b` |
| P1 | `baichuan` | `baichuan-inc/Baichuan2-7B-Chat` |
| P1 | `llama` | `TheBloke/Llama-2-7B-Chat-GGUF` |
| P1 | `internlm3` | `internlm/internlm3-8b-instruct` |
| P1 | `olmicro` | `allenai/olmicro-2.7b-base` |
| P1 | `llama` | `HuggingFaceTB/SmolLM-135M-Instruct` |
| P1 | `llama` | `meta-llama/Meta-Llama-3-70B-Instruct` |
| P1 | `olmo2` | `allenai/OLMo-2-1124-7B-Instruct` |
| P1 | `openai-gpt` | `openai-community/openai-gpt` |
| P1 | `gemma` | `google/gemma-7b` |
| P1 | `granite` | `ibm-granite/granite-3.3-8b-instruct` |
| P1 | `granite` | `ibm-granite/granite-3.1-8b-instruct` |
| P1 | `qwen2` | `Qwen/Qwen2.5-Math-7B-Instruct` |
| P1 | `olmo3` | `allenai/Olmo-3-1125-32B` |
| P1 | `qwen3` | `mlx-community/Qwen3-8B-4bit` |
| P1 | `llama` | `upstage/SOLAR-10.7B-Instruct-v1.0` |
| P1 | `qwen2` | `Qwen/QwQ-32B` |
| P1 | `llama` | `01-ai/Yi-34B-Chat` |
| P1 | `llama` | `deepseek-ai/deepseek-llm-7b-base` |
| P1 | `starcoder2` | `bigcode/starcoder2-3b` |
| P1 | `qwen` | `Qwen/Qwen-7B` |
| P1 | `mimo` | `XiaomiMiMo/MiMo-7B-RL` |
| P1 | `naive_n05_flash` | `NaiveAI/Naive-N0.5-Flash` |
| P1 | `llama` | `mlx-community/Llama-3.2-3B-Instruct-4bit` |
| P1 | `phi3` | `microsoft/Phi-4-reasoning` |
| P1 | `gemma` | `google/gemma-7b-it` |
| P1 | `qwen3` | `Qwen/Qwen3Guard-Gen-8B` |
| P1 | `internlm2` | `internlm/internlm2_5-7b-chat` |
| P1 | `llama` | `codellama/CodeLlama-34b-Instruct-hf` |
| P1 | `qwen` | `Qwen/Qwen-VL-Chat` |
| P1 | `stablelm` | `stabilityai/stable-code-3b` |
| P1 | `llama` | `01-ai/Yi-6B` |
| P1 | `llama` | `01-ai/Yi-1.5-34B-Chat` |
| P1 | `gemma2` | `google/gemma-2-27b-it` |
| P1 | `llama` | `01-ai/Yi-1.5-9B-Chat` |
| P1 | `llama` | `tiiuae/Falcon3-7B-Instruct` |
| P1 | `llama` | `01-ai/Yi-34B` |
| P1 | `llama` | `meta-llama/Llama-3.1-405B-Instruct` |
| P1 | `llama` | `deepseek-ai/DeepSeek-R1-Distill-Llama-70B` |
| P1 | `qwen2` | `Qwen/Qwen2.5-Coder-3B` |
| P1 | `llama` | `meta-llama/Llama-2-70b-hf` |
| P1 | `text.causal_dense_llm` | `lmstudio-community/Qwen3-4B-GGUF` |
| P1 | `llama` | `canopylabs/orpheus-3b-0.1-ft` |
| P1 | `phi3` | `microsoft/Phi-3-medium-4k-instruct` |
| P1 | `starcoder2` | `bigcode/starcoder2-7b` |
| P1 | `biogpt` | `microsoft/biogpt` |
| P1 | `olmo2` | `allenai/OLMo-2-1124-13B-Instruct` |
| P1 | `gemma` | `google/gemma-2b-it` |
| P1 | `llama` | `Nanbeige/Nanbeige4.3-33B` |
| P1 | `granite` | `ibm-granite/granite-3.0-8b-instruct` |
| P1 | `llama` | `nvidia/Llama-3.1-Nemotron-70B-Instruct-HF` |
| P1 | `stablelm` | `stabilityai/stablelm-2-1_6b` |
| P1 | `llama` | `01-ai/Yi-Coder-9B-Chat` |
| P1 | `mistral` | `openchat/openchat-3.5-0106` |
| P1 | `llama` | `meta-llama/Llama-2-13b-hf` |
| P1 | `qwen2` | `Qwen/Qwen1.5-7B-Chat` |
| P1 | `gpt_neo` | `EleutherAI/gpt-neo-2.7B` |
| P1 | `llama` | `maya-research/maya1` |
| P1 | `gpt2` | `nferruz/ProtGPT2` |
| P1 | `phi3` | `Shitao/OmniGen-v1` |
| P1 | `qwen2` | `dunzhang/stella_en_1.5B_v5` |
| P1 | `llama` | `tiiuae/Falcon3-10B-Instruct` |
| P1 | `qwen3` | `openeurollm/prelude-base` |
| P1 | `baichuan` | `baichuan-inc/Baichuan2-13B-Chat` |
| P1 | `phi3` | `microsoft/Phi-3-medium-128k-instruct` |
| P1 | `gpt2` | `bigcode/santacoder` |
| P1 | `llama` | `lmsys/vicuna-13b-v1.5` |
| P1 | `bloom` | `bigscience/bloom` |
| P1 | `infix_v1` | `InfiX-ai/InfiX-V1-base` |
| P1 | `llama` | `ByteDance-Seed/Seed-Coder-8B-Instruct` |
| P1 | `glm4` | `zai-org/GLM-Z1-32B-0414` |
| P1 | `granite` | `ibm-granite/granite-guardian-3.3-8b` |
| P1 | `llama` | `sarvamai/sarvam-1` |
| P1 | `llama` | `unsloth/Meta-Llama-3.1-8B-bnb-4bit` |
| P1 | `qwen2` | `Alibaba-NLP/gte-Qwen2-7B-instruct` |
| P1 | `mistral` | `mistralai/Devstral-Small-2507` |
| P1 | `qwen3` | `zeroentropy/zerank-2` |
| P1 | `cohere2` | `CohereLabs/tiny-aya-base` |
| P1 | `opt` | `facebook/opt-66b` |
| P1 | `starcoder2` | `bigcode/starcoder2-15b` |
| P1 | `llama` | `TheBloke/Llama-2-7B-Chat-GPTQ` |
| P1 | `mistral` | `sarvamai/sarvam-m` |
| P1 | `mistral` | `mistralai/Magistral-Small-2506` |
| P1 | `olmo` | `allenai/OLMo-7B-hf` |
| P1 | `mistral` | `mistralai/Codestral-22B-v0.1` |
| P1 | `gpt_bigcode` | `bigcode/starcoder` |
| P1 | `nemotron-nas` | `nvidia/Llama-3_1-Nemotron-Ultra-253B-v1` |
| P1 | `text.causal_dense_llm` | `mistralai/Mistral-Large-3-675B-Instruct-2512` |
| P1 | `mistral` | `mistralai/Mistral-Large-Instruct-2407` |
| P1 | `llama` | `NousResearch/Hermes-2-Pro-Llama-3-8B` |
| P1 | `hf_olmo` | `allenai/OLMo-7B` |
| P1 | `mistral` | `teknium/OpenHermes-2.5-Mistral-7B` |
| P1 | `transfo-xl` | `transfo-xl/transfo-xl-wt103` |
| P1 | `qwen2` | `neuphonic/neutts-air` |
| P1 | `llama` | `cognitivecomputations/dolphin-2.9-llama3-8b` |
| P1 | `mistral` | `mistralai/Devstral-Small-2505` |
| P1 | `llama` | `NousResearch/Hermes-3-Llama-3.1-70B` |
| P1 | `llama` | `deepseek-ai/deepseek-coder-33b-instruct` |
| P1 | `llama` | `m-a-p/YuE-s1-7B-anneal-en-cot` |
| P1 | `text.causal_dense_llm` | `tencent/Tencent-Hunyuan-Large` |
| P1 | `llama` | `deepseek-ai/DeepSeek-Prover-V1.5-RL` |
| P1 | `llama` | `meta-llama/Llama-2-70b-chat-hf` |
| P1 | `bloom` | `bigscience/bloomz-7b1` |
| P1 | `qwen` | `Qwen/Qwen-72B` |
| P1 | `domynedge` | `domyn/Domyn-Edge-Base` |
| P1 | `llama` | `m42-health/Llama3-Med42-8B` |
| P1 | `mpt` | `replit/replit-code-v1-3b` |
| P1 | `gemma2` | `google/shieldgemma-2b` |
| P1 | `cohere2` | `CohereLabs/c4ai-command-a-03-2025` |
| P1 | `llama` | `deepseek-ai/deepseek-math-7b-instruct` |
| P1 | `gpt2` | `stanford-crfm/BioMedLM` |
| P1 | `llama` | `deepseek-ai/deepseek-math-7b-rl` |
| P1 | `mistral` | `berkeley-nest/Starling-LM-7B-alpha` |
| P1 | `llama` | `deepseek-ai/deepseek-llm-67b-chat` |
| P1 | `qwen3` | `AI-MO/Kimina-Prover-Distill-8B` |
| P1 | `text.causal_dense_llm` | `xai-org/grok-1` |
| P1 | `llama` | `RekaAI/reka-flash-3` |
| P1 | `llama` | `allenai/Llama-3.1-Tulu-3-70B` |
| P1 | `biogpt` | `microsoft/BioGPT-Large` |
| P1 | `qwen3` | `Goedel-LM/Goedel-Prover-V2-32B` |
| P1 | `gpt_bigcode` | `ibm-granite/granite-20b-code-instruct` |
| P1 | `llama` | `codellama/CodeLlama-70b-Instruct-hf` |
| P1 | `llama` | `meta-llama/CodeLlama-7b-Instruct-hf` |
| P1 | `qwen2` | `Qwen/Qwen2.5-Math-72B-Instruct` |
| P1 | `gemma` | `google/codegemma-7b-it` |
| P1 | `llama` | `Unbabel/TowerInstruct-7B-v0.2` |
| P1 | `llama` | `ibm-granite/granite-8b-code-instruct` |
| P1 | `llama` | `scb10x/llama3.1-typhoon2-8b-instruct` |
| P1 | `gpt_bigcode` | `WizardLMTeam/WizardCoder-15B-V1.0` |
| P1 | `llama` | `aisingapore/Llama-SEA-LION-v3-8B-IT` |
| P1 | `llama` | `microsoft/Orca-2-13b` |
| P1 | `qwen2` | `agentica-org/DeepCoder-14B-Preview` |
| P1 | `llama` | `ise-uiuc/Magicoder-S-DS-6.7B` |
| P1 | `llama` | `Nanbeige/Nanbeige4-3B-Base` |
| P1 | `qwen2` | `nvidia/OpenReasoning-Nemotron-32B` |
| P1 | `qwen2` | `open-thoughts/OpenThinker-7B` |
| P1 | `qwen2` | `nvidia/AceReason-Nemotron-14B` |
| P1 | `qwen2` | `OuteAI/OuteTTS-0.3-500M` |
| P1 | `llama` | `infly/OpenCoder-8B-Instruct` |
| P1 | `llama` | `Salesforce/codegen25-7b-multi` |
| P1 | `llama` | `aaditya/Llama3-OpenBioLLM-70B` |
| P1 | `llama` | `Phind/Phind-CodeLlama-34B-v2` |
| P1 | `qwen3` | `agentica-org/DeepSWE-Preview` |
| P1 | `llama` | `epfl-llm/meditron-7b` |
| P1 | `mistral` | `WizardLMTeam/WizardMath-7B-V1.1` |
| P1 | `xglm` | `facebook/incoder-6B` |
| P1 | `qwen2` | `FreedomIntelligence/HuatuoGPT-o1-7B` |
| P1 | `llama` | `Team-ACE/ToolACE-2-8B` |
| P1 | `llama` | `HKUSTAudio/Llasa-3B` |
| P1 | `mistral` | `krutrim-ai-labs/Krutrim-2-instruct` |
| P1 | `llama` | `meta-llama/CodeLlama-7b-hf` |
| P1 | `mistral` | `Salesforce/xLAM-7b-r` |
| P1 | `llama` | `meta-llama/CodeLlama-34b-Instruct-hf` |
| P1 | `qwen2` | `open-r1/OpenR1-Distill-7B` |
| P1 | `llama` | `gorilla-llm/gorilla-openfunctions-v2` |
| P1 | `qwen2` | `Skywork/Skywork-OR1-32B` |
| P1 | `llama` | `meta-llama/CodeLlama-70b-Instruct-hf` |
| P1 | `llama` | `ai4bharat/Airavata` |
| P1 | `text.causal_dense_llm` | `badtheorylabs/BTL-3` |
| P1 | `text.causal_dense_llm` | `Soofi-Project/Soofi-S-Base` |

#### `text.encoder_only_postln` — Bidirectional Encoder (Post-LN / Classic) (74 HF repos, 13 arch keys)

- **Priority:** `P1` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `backbone`
- **Shared Architecture Keys:** `albert`, `bert`, `camembert`, `deberta`, `deberta-v2`, `distilbert`, `electra`, `ernie`, `mpnet`, `new`, `nvembed`, `roberta` (+1 more)

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `bert` | `sentence-transformers/all-MiniLM-L6-v2` |
| P0 | `bert` | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| P0 | `bert` | `BAAI/bge-small-en-v1.5` |
| P0 | `xlm-roberta` | `BAAI/bge-m3` |
| P0 | `bert` | `google-bert/bert-base-uncased` |
| P0 | `bert` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| P0 | `bert` | `BAAI/bge-large-en-v1.5` |
| P0 | `mpnet` | `sentence-transformers/all-mpnet-base-v2` |
| P0 | `xlm-roberta` | `BAAI/bge-reranker-v2-m3` |
| P0 | `bert` | `BAAI/bge-base-en-v1.5` |
| P0 | `xlm-roberta` | `intfloat/multilingual-e5-large` |
| P0 | `xlm-roberta` | `FacebookAI/xlm-roberta-base` |
| P0 | `roberta` | `FacebookAI/roberta-base` |
| P0 | `xlm-roberta` | `Snowflake/snowflake-arctic-embed-l-v2.0` |
| P0 | `deberta-v2` | `microsoft/mdeberta-v3-base` |
| P0 | `xlm-roberta` | `intfloat/multilingual-e5-base` |
| P0 | `xlm-roberta` | `FacebookAI/xlm-roberta-large` |
| P0 | `distilbert` | `distilbert/distilbert-base-uncased` |
| P0 | `distilbert` | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` |
| P0 | `bert` | `ProsusAI/finbert` |
| P0 | `bert` | `google-bert/bert-base-cased` |
| P0 | `roberta` | `FacebookAI/roberta-large` |
| P0 | `bert` | `sentence-transformers/all-MiniLM-L12-v2` |
| P0 | `bert` | `emilyalsentzer/Bio_ClinicalBERT` |
| P0 | `roberta` | `cardiffnlp/twitter-roberta-base-sentiment-latest` |
| P0 | `bert` | `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` |
| P0 | `bert` | `mixedbread-ai/mxbai-embed-large-v1` |
| P0 | `xlm-roberta` | `BAAI/bge-reranker-large` |
| P0 | `deberta-v2` | `microsoft/deberta-v3-base` |
| P0 | `bert` | `google-bert/bert-base-multilingual-cased` |
| P0 | `bert` | `intfloat/e5-small-v2` |
| P0 | `xlm-roberta` | `BAAI/bge-reranker-base` |
| P0 | `bert` | `dslim/bert-base-NER` |
| P0 | `bert` | `cross-encoder/ms-marco-MiniLM-L-12-v2` |
| P0 | `bert` | `allenai/specter2_base` |
| P1 | `bert` | `intfloat/e5-base-v2` |
| P1 | `bert` | `colbert-ir/colbertv2.0` |
| P1 | `bert` | `sentence-transformers/LaBSE` |
| P1 | `camembert` | `almanach/camembert-base` |
| P1 | `bert` | `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` |
| P1 | `bert` | `google-bert/bert-large-uncased` |
| P1 | `deberta-v2` | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` |
| P1 | `bert` | `intfloat/e5-large-v2` |
| P1 | `deberta-v2` | `microsoft/deberta-v3-large` |
| P1 | `albert` | `albert/albert-base-v2` |
| P1 | `bert` | `nlptown/bert-base-multilingual-uncased-sentiment` |
| P1 | `bert` | `Snowflake/snowflake-arctic-embed-m` |
| P1 | `bert` | `naver/splade-cocondenser-ensembledistil` |
| P1 | `roberta` | `j-hartmann/emotion-english-distilroberta-base` |
| P1 | `roberta` | `deepset/roberta-base-squad2` |
| P1 | `bert` | `jinaai/jina-embeddings-v2-base-en` |
| P1 | `bert` | `thenlper/gte-large` |
| P1 | `bert` | `allenai/scibert_scivocab_uncased` |
| P1 | `nvembed` | `nvidia/NV-Embed-v2` |
| P1 | `bert` | `Snowflake/snowflake-arctic-embed-l` |
| P1 | `bert` | `thenlper/gte-base` |
| P1 | `roberta` | `SamLowe/roberta-base-go_emotions` |
| P1 | `bert` | `dslim/bert-large-NER` |
| P1 | `roberta` | `openai-community/roberta-base-openai-detector` |
| P1 | `roberta` | `microsoft/codebert-base` |
| P1 | `distilbert` | `distilbert/distilbert-base-cased-distilled-squad` |
| P1 | `roberta` | `seyonec/ChemBERTa-zinc-base-v1` |
| P1 | `bert` | `unitary/toxic-bert` |
| P1 | `deberta-v2` | `meta-llama/Llama-Prompt-Guard-2-86M` |
| P1 | `xlm-roberta` | `papluca/xlm-roberta-base-language-detection` |
| P1 | `electra` | `google/electra-base-discriminator` |
| P1 | `new` | `dunzhang/stella_en_400M_v5` |
| P1 | `roberta` | `DeepChem/ChemBERTa-77M-MLM` |
| P1 | `deberta` | `microsoft/deberta-base` |
| P1 | `deberta-v2` | `mixedbread-ai/mxbai-rerank-large-v1` |
| P1 | `bert` | `dmis-lab/biobert-v1.1` |
| P1 | `bert` | `SpanBERT/spanbert-base-cased` |
| P1 | `bert` | `ctheodoris/Geneformer` |
| P1 | `ernie` | `nghuyong/ernie-2.0-base-en` |

#### `text.causal_moe` — Sparse Mixture-of-Experts LLM (73 HF repos, 41 arch keys)

- **Priority:** `P1` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Shared Architecture Keys:** `LongcatFlashNgramForCausalLM`, `afmoe`, `alice_ai`, `arctic`, `beam`, `cohere2_moe`, `deepseek_v3`, `ergo`, `ernie4_5_moe`, `ernie5_5_moe`, `flint`, `gigachat4` (+29 more)

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `gpt_oss` | `openai/gpt-oss-20b` |
| P0 | `qwen3_5_moe` | `Qwen/Qwen3.6-35B-A3B` |
| P0 | `deepseek_v3` | `deepseek-ai/DeepSeek-R1` |
| P0 | `gpt_oss` | `openai/gpt-oss-120b` |
| P0 | `qwen3_moe` | `Qwen/Qwen3-Coder-30B-A3B-Instruct` |
| P0 | `deepseek_v3` | `deepseek-ai/DeepSeek-V3` |
| P0 | `qwen3_moe` | `Qwen/Qwen3-30B-A3B` |
| P1 | `qwen3_moe` | `Qwen/Qwen3-30B-A3B-Instruct-2507` |
| P1 | `gpt_oss` | `unsloth/gpt-oss-20b-GGUF` |
| P1 | `deepseek_v3` | `deepseek-ai/DeepSeek-V3.1` |
| P1 | `qwen3_5_moe` | `ornith-ai/Ornith-1.5-35B-A3B` |
| P1 | `mistral_large4` | `mistralai/Mistral-Large-4-1T-A52B` |
| P1 | `mixtral` | `mistralai/Mixtral-8x7B-Instruct-v0.1` |
| P1 | `glm4_moe` | `zai-org/GLM-4.5-Air` |
| P1 | `qwen3_moe` | `unsloth/Qwen3-30B-A3B-GGUF` |
| P1 | `glm4_moe` | `zai-org/GLM-4.5` |
| P1 | `qwen3_moe` | `Qwen/Qwen3-235B-A22B` |
| P1 | `step3p5` | `stepfun-ai/Step-3.5-Flash` |
| P1 | `hy_v3` | `tencent/Hy3-preview` |
| P1 | `muse_glimmer` | `meta-models/Muse-Glimmer-30B` |
| P1 | `deepseek_v3` | `deepseek-ai/DeepSeek-R1-0528` |
| P1 | `minimax_m2` | `MiniMaxAI/MiniMax-M2.5` |
| P1 | `minimax_m2` | `MiniMaxAI/MiniMax-M2.7` |
| P1 | `qwen3_5_moe` | `Qwen/Qwen3.5-397B-A17B` |
| P1 | `deepseek_v3` | `deepseek-ai/DeepSeek-V3-0324` |
| P1 | `minimax_m2` | `MiniMaxAI/MiniMax-M2` |
| P1 | `hunyuan_v1_moe` | `tencent/Hunyuan-A13B-Instruct` |
| P1 | `mixtral` | `NousResearch/Nous-Hermes-2-Mixtral-8x7B-DPO` |
| P1 | `olala` | `OVHaiLLM/Olala-v1.0-mini-7A1B` |
| P1 | `ergo` | `Amazon-FMR/Ergo` |
| P1 | `qwen3_moe` | `Qwen/Qwen3-Coder-480B-A35B-Instruct` |
| P1 | `minicpm5_moe` | `openbmb/MiniCPM5-15B-A2.5B` |
| P1 | `mimo_v2` | `XiaomiMiMo/MiMo-V2.6-Flash-RL` |
| P1 | `solar_open2` | `upstage/Solar-Open2-250B` |
| P1 | `glm4_moe` | `zai-org/GLM-4.7` |
| P1 | `mimo_v2` | `XiaomiMiMo/MiMo-V2.6-Pro-RL` |
| P1 | `mixtral` | `mistralai/Mixtral-8x22B-Instruct-v0.1` |
| P1 | `flint` | `RecursiveSI/flint` |
| P1 | `hy_v4_flash` | `tencent/Hy4-flash` |
| P1 | `ernie4_5_moe` | `baidu/ERNIE-4.5-21B-A3B-PT` |
| P1 | `phimoe` | `microsoft/Phi-3.5-MoE-instruct` |
| P1 | `laguna` | `poolside/Laguna-S-2.1` |
| P1 | `laguna` | `poolside/Laguna-XS.2` |
| P1 | `glm4_moe` | `zai-org/GLM-4.6` |
| P1 | `laguna` | `poolside/Laguna-XS-2.1` |
| P1 | `mimo_v2` | `XiaomiMiMo/MiMo-V2.5-Pro` |
| P1 | `beam` | `reflection/Beam-1.0-501B-A23B` |
| P1 | `mimo_v2` | `XiaomiMiMo/MiMo-V2.5` |
| P1 | `nanbeige` | `Nanbeige/Nanbeige4.2-3B` |
| P1 | `mixtral` | `alpindale/WizardLM-2-8x22B` |
| P1 | `olmoe` | `allenai/OLMoE-1B-7B-0924-Instruct` |
| P1 | `nanbeige` | `Nanbeige/Nanbeige4.3-3B` |
| P1 | `kolibri1` | `Aleph-Alpha/Kolibri-1` |
| P1 | `cohere2_moe` | `CohereLabs/North-Mini-Code-1.0` |
| P1 | `hy_v4` | `tencent/Hy4-preview` |
| P1 | `mimo_v2_flash` | `XiaomiMiMo/MiMo-V2-Flash` |
| P1 | `deepseek_v3` | `deepseek-ai/DeepSeek-R1-Zero` |
| P1 | `ernie5_5_moe` | `baidu/ERNIE-5.5-Flash-Base` |
| P1 | `pro_v` | `meituan-longcat/LongCat-2.5` |
| P1 | `zaya` | `Zyphra/ZAYA1-8B` |
| P1 | `sarvam_moe` | `sarvamai/sarvam-30b` |
| P1 | `solar` | `upstage/solar-pro-preview-instruct` |
| P1 | `mellum` | `JetBrains/Mellum2-12B-A2.5B-Thinking` |
| P1 | `gigachat4` | `ai-sage/GigaChat4-708B-A41B` |
| P1 | `grug_moe` | `open-athena/Marin-Mochi-535B-A23B` |
| P1 | `ernie4_5_moe` | `baidu/ERNIE-4.5-300B-A47B-PT` |
| P1 | `arctic` | `Snowflake/snowflake-arctic-instruct` |
| P1 | `alice_ai` | `yandex/AliceAI-Foundation-80B-A3B-Base` |
| P1 | `afmoe` | `arcee-ai/Trinity-Large-Base` |
| P1 | `deepseek_v3` | `deepseek-ai/DeepSeek-Prover-V2-671B` |
| P1 | `LongcatFlashNgramForCausalLM` | `meituan-longcat/LongCat-Flash-Lite` |
| P1 | `glm4_moe` | `PrimeIntellect/INTELLECT-3` |
| P1 | `deepseek_v3` | `amd/Instella-MoE-16B-A3B-Base` |

#### `text.encoder_decoder` — Sequence-to-Sequence Encoder-Decoder (41 HF repos, 11 arch keys)

- **Priority:** `P1` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Shared Architecture Keys:** `bart`, `indictrans`, `led`, `m2m_100`, `marian`, `mbart`, `mt5`, `pegasus`, `prophetnet`, `seamless_m4t_v2`, `t5`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `t5` | `google-t5/t5-small` |
| P0 | `bart` | `facebook/bart-large-mnli` |
| P0 | `t5` | `google-t5/t5-base` |
| P0 | `bart` | `facebook/bart-large-cnn` |
| P1 | `t5` | `google/flan-t5-base` |
| P1 | `t5` | `amazon/chronos-t5-base` |
| P1 | `m2m_100` | `facebook/nllb-200-distilled-600M` |
| P1 | `t5` | `amazon/chronos-t5-small` |
| P1 | `seamless_m4t_v2` | `facebook/seamless-m4t-v2-large` |
| P1 | `t5` | `google/flan-t5-large` |
| P1 | `indictrans` | `ai4bharat/indictrans2-en-indic-dist-200M` |
| P1 | `marian` | `Helsinki-NLP/opus-mt-fr-en` |
| P1 | `mbart` | `facebook/mbart-large-50-many-to-many-mmt` |
| P1 | `marian` | `Helsinki-NLP/opus-mt-en-de` |
| P1 | `t5` | `google-t5/t5-large` |
| P1 | `marian` | `Helsinki-NLP/opus-mt-en-fr` |
| P1 | `m2m_100` | `facebook/m2m100_418M` |
| P1 | `m2m_100` | `facebook/nllb-200-distilled-1.3B` |
| P1 | `m2m_100` | `facebook/nllb-200-3.3B` |
| P1 | `t5` | `google/madlad400-3b-mt` |
| P1 | `bart` | `sshleifer/distilbart-cnn-12-6` |
| P1 | `marian` | `Helsinki-NLP/opus-mt-en-es` |
| P1 | `marian` | `Helsinki-NLP/opus-mt-zh-en` |
| P1 | `t5` | `Rostlab/prot_t5_xl_uniref50` |
| P1 | `t5` | `hkunlp/instructor-large` |
| P1 | `pegasus` | `google/pegasus-xsum` |
| P1 | `t5` | `Salesforce/codet5-base` |
| P1 | `t5` | `google/byt5-small` |
| P1 | `indictrans` | `ai4bharat/indictrans2-en-indic-1B` |
| P1 | `bart` | `facebook/bart-large` |
| P1 | `t5` | `google/flan-t5-xl` |
| P1 | `t5` | `amazon/chronos-t5-large` |
| P1 | `mt5` | `google/mt5-base` |
| P1 | `t5` | `Salesforce/codet5p-220m` |
| P1 | `t5` | `google-t5/t5-11b` |
| P1 | `t5` | `google/flan-t5-xxl` |
| P1 | `prophetnet` | `microsoft/prophetnet-large-uncased` |
| P1 | `mt5` | `bigscience/mt0-base` |
| P1 | `t5` | `google/ul2` |
| P1 | `led` | `allenai/led-large-16384` |
| P1 | `t5` | `kaiyuy/leandojo-lean4-tacgen-byt5-small` |

#### `text.causal_parallel_block` — Causal Parallel-Block LLM (30 HF repos, 7 arch keys)

- **Priority:** `P1` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Shared Architecture Keys:** `chatglm`, `codegen`, `cohere`, `falcon`, `gpt_neox`, `gptj`, `phi`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `gpt_neox` | `EleutherAI/pythia-70m` |
| P1 | `gpt_neox` | `EleutherAI/gpt-neox-20b` |
| P1 | `phi` | `microsoft/phi-2` |
| P1 | `gpt_neox` | `EleutherAI/pythia-410m` |
| P1 | `falcon` | `tiiuae/falcon-7b` |
| P1 | `gptj` | `EleutherAI/gpt-j-6b` |
| P1 | `phi` | `microsoft/phi-1_5` |
| P1 | `cohere` | `CohereForAI/c4ai-command-r-v01` |
| P1 | `cohere` | `CohereLabs/c4ai-command-r-v01` |
| P1 | `falcon` | `tiiuae/falcon-7b-instruct` |
| P1 | `chatglm` | `zai-org/chatglm3-6b` |
| P1 | `chatglm` | `THUDM/glm-4-9b-chat` |
| P1 | `chatglm` | `zai-org/glm-4-9b-chat` |
| P1 | `falcon` | `tiiuae/falcon-40b` |
| P1 | `cohere` | `CohereForAI/aya-expanse-8b` |
| P1 | `chatglm` | `zai-org/glm-4v-9b` |
| P1 | `phi` | `microsoft/phi-1` |
| P1 | `gpt_neox` | `EleutherAI/pythia-12b` |
| P1 | `falcon` | `tiiuae/falcon-11B` |
| P1 | `cohere` | `CohereForAI/aya-expanse-32b` |
| P1 | `cohere` | `CohereLabs/aya-expanse-32b` |
| P1 | `cohere` | `CohereForAI/aya-23-8B` |
| P1 | `falcon` | `tiiuae/falcon-40b-instruct` |
| P1 | `chatglm` | `zai-org/chatglm-6b` |
| P1 | `gpt_neox` | `togethercomputer/RedPajama-INCITE-7B-Chat` |
| P1 | `cohere` | `CohereForAI/c4ai-command-r-plus` |
| P1 | `cohere` | `CohereLabs/c4ai-command-r-plus` |
| P1 | `codegen` | `Salesforce/codegen-16B-multi` |
| P1 | `cohere` | `CohereLabs/aya-23-35B` |
| P1 | `falcon` | `tiiuae/falcon-180B` |

#### `text.causal_mla` — Multi-Head Latent Attention (MLA) MoE LLM (17 HF repos, 7 arch keys)

- **Priority:** `P1` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Shared Architecture Keys:** `deepseek_v2`, `deepseek_v41`, `glm_moe_dsa`, `kimi_k2`, `kimi_k3`, `kimi_k31`, `sarvam_mla`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `glm_moe_dsa` | `zai-org/GLM-5.2` |
| P1 | `glm_moe_dsa` | `zai-org/GLM-5.3` |
| P1 | `deepseek_v41` | `deepseek-ai/DeepSeek-V4.1-Flash-1017` |
| P1 | `deepseek_v41` | `deepseek-ai/DeepSeek-V4.1-Flash` |
| P1 | `kimi_k3` | `moonshotai/Kimi-K3` |
| P1 | `kimi_k2` | `moonshotai/Kimi-K2-Instruct` |
| P1 | `kimi_k31` | `moonshotai/Kimi-K3.1-Pro` |
| P1 | `glm_moe_dsa` | `zai-org/GLM-5` |
| P1 | `deepseek_v2` | `deepseek-ai/DeepSeek-V2-Lite` |
| P1 | `glm_moe_dsa` | `zai-org/GLM-5.1` |
| P1 | `deepseek_v2` | `deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct` |
| P1 | `kimi_k2` | `moonshotai/Kimi-K2-Thinking` |
| P1 | `kimi_k2` | `moonshotai/Kimi-K2-Base` |
| P1 | `deepseek_v2` | `deepseek-ai/DeepSeek-V2` |
| P1 | `sarvam_mla` | `sarvamai/sarvam-105b` |
| P1 | `deepseek_v2` | `deepseek-ai/DeepSeek-Coder-V2-Instruct` |
| P1 | `deepseek_v2` | `deepseek-ai/DeepSeek-V2.5` |

#### `text.hybrid_linear_attention` — Hybrid Linear Attention + Causal GQA (11 HF repos, 7 arch keys)

- **Priority:** `P1` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Shared Architecture Keys:** `inkling2`, `kimi_linear`, `minimax_m1`, `minimax_text_01`, `qwen3_5`, `qwen3_next`, `qwen4_exp`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `qwen3_5` | `Qwen/Qwen3.8-27B` |
| P0 | `qwen3_5` | `Qwen/Qwen3.5-4B` |
| P0 | `qwen3_5` | `Qwen/Qwen3.5-0.8B` |
| P0 | `qwen3_5` | `Qwen/Qwen3.6-27B` |
| P1 | `qwen4_exp` | `Qwen/Qwen3.8-Flash-Next` |
| P1 | `inkling2` | `thinkingmachines/Inkling-2-Small` |
| P1 | `qwen3_next` | `Qwen/Qwen3-Next-80B-A3B-Instruct` |
| P1 | `qwen3_5` | `NousResearch/Arete-27B` |
| P1 | `kimi_linear` | `moonshotai/Kimi-Linear-48B-A3B-Base` |
| P1 | `minimax_text_01` | `MiniMaxAI/MiniMax-Text-01` |
| P1 | `minimax_m1` | `MiniMaxAI/MiniMax-M1-80k` |

#### `text.encoder_only_rope` — Bidirectional RoPE Encoder (9 HF repos, 5 arch keys)

- **Priority:** `P1` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `backbone`
- **Shared Architecture Keys:** `XLMRobertaForSequenceClassification`, `XLMRobertaModel`, `gte`, `modernbert`, `nomic_bert`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `gte` | `Alibaba-NLP/gte-multilingual-base` |
| P0 | `nomic_bert` | `nomic-ai/nomic-embed-text-v1.5` |
| P0 | `gte` | `Alibaba-NLP/gte-large-en-v1.5` |
| P0 | `modernbert` | `answerdotai/ModernBERT-base` |
| P0 | `nomic_bert` | `nomic-ai/nomic-embed-text-v1` |
| P1 | `XLMRobertaModel` | `jinaai/jina-embeddings-v3` |
| P1 | `XLMRobertaForSequenceClassification` | `jinaai/jina-reranker-v2-base-multilingual` |
| P1 | `modernbert` | `answerdotai/ModernBERT-large` |
| P1 | `nomic_bert` | `nomic-ai/nomic-embed-vision-v1.5` |

#### `text.sparse_indexer_llm` — Sparse Indexer & Hyper-Connection LLM (4 HF repos, 2 arch keys)

- **Priority:** `P1` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Shared Architecture Keys:** `deepseek_v32`, `deepseek_v4`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `deepseek_v32` | `deepseek-ai/DeepSeek-V3.2` |
| P1 | `deepseek_v4` | `deepseek-ai/DeepSeek-V4-Flash` |
| P1 | `deepseek_v4` | `deepseek-ai/DeepSeek-V4-Pro` |
| P1 | `deepseek_v32` | `deepseek-ai/DeepSeek-V3.2-Exp` |

#### `text.hybrid_ssm_transformer` — Scheduled Hybrid SSM + Attention + MoE (Jamba / Nemotron-H / Falcon-H1) (16 HF repos, 7 arch keys)

- **Priority:** `P3` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Token Embedding & Hybrid Layer Schedule -> Mamba-2 SSM Backbone Layers -> Periodic GQA Attention Layers -> Merged Residual Stream & LM Head
- **Shared Architecture Keys:** `bailing_hybrid`, `falcon_h1`, `granitemoehybrid`, `jamba`, `nemotron_h`, `stripedhyena`, `zamba2`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `nemotron_h` | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` |
| P1 | `nemotron_h` | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` |
| P1 | `nemotron_h` | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` |
| P1 | `nemotron_h` | `nvidia/NVIDIA-Nemotron-Nano-9B-v2` |
| P1 | `nemotron_h` | `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4` |
| P2 | `nemotron_h` | `nvidia/Nemotron-H-8B-Base-8K` |
| P3 | `zamba2` | `Zyphra/Zamba2-7B-instruct` |
| P3 | `falcon_h1` | `tiiuae/Falcon-H1-7B-Instruct` |
| P3 | `jamba` | `ai21labs/Jamba-v0.1` |
| P3 | `bailing_hybrid` | `inclusionAI/Ling-2.6-1T` |
| P3 | `stripedhyena` | `togethercomputer/evo-1-131k-base` |
| P3 | `granitemoehybrid` | `fdtn-ai/antares-1b` |
| P3 | `bailing_hybrid` | `inclusionAI/Ling-2.5-1T` |
| P3 | `stripedhyena` | `togethercomputer/StripedHyena-Nous-7B` |
| P3 | `jamba` | `ai21labs/AI21-Jamba-1.5-Mini` |
| P3 | `jamba` | `ai21labs/AI21-Jamba-1.5-Large` |

#### `text.causal_conv_hybrid` — Short-Convolution + GQA Hybrid LM (LFM2 / LFM2-MoE / LFM3) (5 HF repos, 3 arch keys)

- **Priority:** `P3` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Token Embedding & Block Dispatcher -> Multiplicative Gated Short-Conv1D Stack -> Periodic RoPE GQA & SwiGLU Layers -> Final RMSNorm & LM Head
- **Shared Architecture Keys:** `lfm2`, `lfm2_moe`, `lfm3`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `lfm3` | `LiquidAI/LFM3-1.7B` |
| P2 | `lfm2` | `LiquidAI/LFM2.5-350M` |
| P2 | `lfm2_moe` | `LiquidAI/LFM2.5-8B-A1B` |
| P3 | `lfm2` | `LiquidAI/LFM2-1.2B` |
| P3 | `lfm2` | `LiquidAI/LFM2.5-1.2B-Thinking` |

#### `text.linear_rnn_xlstm` — Linear RNN & Matrix Memory LM (RWKV-7 / xLSTM / RecurrentGemma) (5 HF repos, 4 arch keys)

- **Priority:** `P3` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Token Embedding + Token-Shift Mix -> WKV / RG-LRU / mLSTM Matrix State Cell -> Channel-Mix / GeGLU Feed-Forward Stack -> Final Norm & Vocabulary Logits
- **Shared Architecture Keys:** `recurrent_gemma`, `rwkv6`, `text.linear_rnn_xlstm`, `xlstm`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P3 | `text.linear_rnn_xlstm` | `BlinkDL/rwkv-7-world` |
| P3 | `recurrent_gemma` | `google/recurrentgemma-2b-it` |
| P3 | `xlstm` | `NX-AI/xLSTM-7b` |
| P3 | `rwkv6` | `RWKV/v6-Finch-7B-HF` |
| P3 | `recurrent_gemma` | `google/recurrentgemma-9b-it` |

#### `text.pure_ssm_mamba` — Selective State-Space Sequence Model (Mamba / Mamba-2 / Hyena) (4 HF repos, 3 arch keys)

- **Priority:** `P3` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Token Embedding & Pre-RMSNorm -> Selective State-Space Scan Block (Mamba / Mamba-2) -> Final RMSNorm & LM Logits Head
- **Shared Architecture Keys:** `mamba`, `mamba2`, `text.pure_ssm_mamba`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P2 | `mamba` | `state-spaces/mamba-130m-hf` |
| P3 | `mamba2` | `mistralai/Mamba-Codestral-7B-v0.1` |
| P3 | `mamba` | `state-spaces/mamba-2.8b-hf` |
| P3 | `text.pure_ssm_mamba` | `state-spaces/mamba2-2.7b` |

#### `text.efficient_attention_encoder` — Sub-Quadratic Long-Context Encoder (Longformer / BigBird / Nystrom) (3 HF repos, 3 arch keys)

- **Priority:** `P3` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Long-Context Token + Global Mask Stem -> Local Window + Global + Random Sparse Attn -> Encoder Pooler & Task Head
- **Shared Architecture Keys:** `big_bird`, `longformer`, `reformer`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `longformer` | `allenai/longformer-base-4096` |
| P2 | `big_bird` | `google/bigbird-roberta-base` |
| P3 | `reformer` | `google/reformer-crime-and-punishment` |

#### `text.looped_recurrent_depth` — Test-Time Recurrent Looped-Depth Transformer (Dory / Inkling-Loop / Huginn) (3 HF repos, 3 arch keys)

- **Priority:** `P6` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Token Embedding & Prelude Input Block -> Prelude Context Transformer Layers -> Test-Time Weight-Tied Looped Recurrent Core -> Coda Unembedding Layers & LM Head
- **Shared Architecture Keys:** `dory`, `inkling2_loop`, `ouro`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `inkling2_loop` | `thinkingmachines/Inkling-2-Mini` |
| P3 | `dory` | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` |
| P3 | `ouro` | `ByteDance/Ouro-2.6B-Thinking` |

#### `text.vanilla_recurrent` — Classical Elman Recurrent Neural Network (RNN) (2 HF repos, 1 arch keys)

- **Priority:** `P6` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Sequence Embedding / Vector Input Stem -> Elman Recurrent Tanh State Stepper -> Temporal Sequence Pooling & Projection -> Sequence Readout Projection & Output Distribution
- **Shared Architecture Keys:** `text.vanilla_recurrent`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `text.vanilla_recurrent` | `facebook/fasttext-language-identification` |
| P5 | `text.vanilla_recurrent` | `nvidia/Llama-3.1-NemoGuard-8B-content-safety` |

#### `text.causal_ternary_bitnet` — 1.58-Bit Ternary Weight {-1, 0, +1} LLM (BitNet b1.58) (1 HF repos, 1 arch keys)

- **Priority:** `P6` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Token Embedding & SubLN Activation Scale -> 1.58-Bit Ternary BitLinear {-1, 0, +1} Stack -> BitLinear ReLU^2 Feed-Forward Stack -> Final RMSNorm & LM Output Head
- **Shared Architecture Keys:** `bitnet`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P3 | `bitnet` | `microsoft/bitnet-b1.58-2B-4T` |

#### `text.discrete_diffusion_lm` — Masked Discrete Diffusion Language Model (Diffusion-Gemma / LLaDA / Dream / MDLM) (1 HF repos, 1 arch keys)

- **Priority:** `P6` | **Status:** `supported` | **Paradigm:** `generative.discrete_diffusion` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Noisy [MASK] Token Canvas & Timestep Cond -> Noise Ratio Schedule t in [0, 1] Conditioning -> Unmasked Bidirectional Diffusion Transformer -> Confidence-Ranked Iterative Unmasking Schedule
- **Shared Architecture Keys:** `llada`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P2 | `llada` | `GSAI-ML/LLaDA-8B-Instruct` |

#### `text.permutation_lm` — Two-Stream Segment-Recurrent Permutation LM (XLNet) (1 HF repos, 1 arch keys)

- **Priority:** `P6` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Token Embedding + Cached Segment Memory -> Two-Stream Content/Query Rel-Pos Self-Attention -> Query Stream LM Logits Head
- **Shared Architecture Keys:** `xlnet`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P2 | `xlnet` | `xlnet/xlnet-base-cased` |

### Family: Multimodal & Any-to-Any Models (`multimodal`)

#### `multimodal.spatial_merger_vlm` — Spatial-Merger / Pixel-Unshuffle VLM (64 HF repos, 38 arch keys)

- **Priority:** `P1` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Shared Architecture Keys:** `JinaEmbeddingsV4Model`, `aria`, `dots_ocr`, `glm4v`, `glm4v_moe`, `glm5_next`, `got`, `hy_v4_vl`, `idefics2`, `idefics3`, `inkling_mm_model`, `internvl_chat` (+26 more)

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `glm5_next` | `zai-org/GLM-5.3-Flash` |
| P0 | `qwen3_vl` | `Qwen/Qwen3-VL-8B-Instruct` |
| P0 | `qwen2_5_vl` | `Qwen/Qwen2.5-VL-7B-Instruct` |
| P0 | `moondream1` | `vikhyatk/moondream2` |
| P0 | `qwen2_5_vl` | `Qwen/Qwen2.5-VL-3B-Instruct` |
| P1 | `qwen2_vl` | `Qwen/Qwen2-VL-2B-Instruct` |
| P1 | `idefics3` | `ibm-granite/granite-docling-258M` |
| P1 | `minimax_m3_vl` | `MiniMaxAI/MiniMax-M3` |
| P1 | `qwen4_moe` | `Qwen/Qwen4-35B-A3B` |
| P1 | `qwen2_vl` | `Qwen/Qwen2-VL-7B-Instruct` |
| P1 | `phi3_v` | `microsoft/Phi-3.5-vision-instruct` |
| P1 | `internvl_chat` | `OpenGVLab/InternVL3_5-8B` |
| P1 | `kimi_k25` | `moonshotai/Kimi-K2.5` |
| P1 | `mistral3` | `mistralai/Mistral-Small-3.1-24B-Instruct-2503` |
| P1 | `qwen3_vl_moe` | `Qwen/Qwen3-VL-235B-A22B-Instruct` |
| P1 | `JinaEmbeddingsV4Model` | `jinaai/jina-embeddings-v4` |
| P1 | `qwen3_vl` | `Qwen/Qwen3-VL-32B-Instruct` |
| P1 | `minimax_m3_vl` | `MiniMaxAI/MiniMax-M3.1-Flash` |
| P1 | `inkling_mm_model` | `thinkingmachines/Inkling` |
| P1 | `kimi_k25` | `moonshotai/Kimi-K2.6` |
| P1 | `kimi_k25` | `moonshotai/Kimi-K2.7-Code` |
| P1 | `got` | `stepfun-ai/GOT-OCR2_0` |
| P1 | `dots_ocr` | `rednote-hilab/dots.ocr` |
| P1 | `paddleocr_vl` | `PaddlePaddle/PaddleOCR-VL-1.8` |
| P1 | `paddleocr_vl` | `PaddlePaddle/PaddleOCR-VL` |
| P1 | `qwen3_vl` | `HiDream-ai/HiDream-O1-Image` |
| P1 | `qwen2_5_vl` | `Qwen/Qwen2.5-VL-32B-Instruct` |
| P1 | `mistral3` | `mistralai/Mistral-Small-4-119B-2603` |
| P1 | `llava_onevision` | `llava-hf/llava-onevision-qwen2-7b-ov-hf` |
| P1 | `lfm2_vl` | `LiquidAI/LFM2.5-VL-450M` |
| P1 | `glm4v` | `THUDM/GLM-4.1V-9B-Thinking` |
| P1 | `idefics3` | `HuggingFaceM4/Idefics3-8B-Llama3` |
| P1 | `internvl_chat` | `OpenGVLab/InternVL3-8B` |
| P1 | `kimi_vl` | `moonshotai/Kimi-VL-A3B-Instruct` |
| P1 | `idefics3` | `docling-project/SmolDocling-256M-preview` |
| P1 | `idefics3` | `ds4sd/SmolDocling-256M-preview` |
| P1 | `llava_qwen2` | `apple/FastVLM-0.5B` |
| P1 | `aria` | `rhymes-ai/Aria` |
| P1 | `glm4v_moe` | `zai-org/GLM-4.5V` |
| P1 | `qwen2_5_vl` | `Qwen/Qwen2.5-VL-72B-Instruct` |
| P1 | `minicpmv` | `openbmb/MiniCPM-V-2_6` |
| P1 | `idefics3` | `HuggingFaceTB/SmolVLM-Instruct` |
| P1 | `qwen2_5_vl` | `nvidia/Cosmos-Reason1-7B` |
| P1 | `qwen2_5_vl` | `ByteDance-Seed/UI-TARS-1.5-7B` |
| P1 | `molmo` | `allenai/Molmo-7B-D-0924` |
| P1 | `internvl_chat` | `OpenGVLab/InternVL2_5-8B` |
| P1 | `opencua` | `xlangai/OpenCUA-7B` |
| P1 | `hy_v4_vl` | `tencent/Hy4` |
| P1 | `multimodal.spatial_merger_vlm` | `mistralai/Pixtral-12B-2409` |
| P1 | `video_llava` | `LanguageBind/Video-LLaVA-7B-hf` |
| P1 | `idefics2` | `HuggingFaceM4/idefics2-8b` |
| P1 | `mistral3` | `mistralai/Mistral-Small-3.1-24B-Base-2503` |
| P1 | `qwen2_vl` | `allenai/olmOCR-7B-0225-preview` |
| P1 | `qwen2_vl` | `showlab/ShowUI-2B` |
| P1 | `molmo` | `allenai/Molmo-7B-O-0924` |
| P1 | `qwen2_5_vl` | `allenai/olmOCR-7B-0725` |
| P1 | `qwen2_vl` | `OS-Copilot/OS-Atlas-Base-7B` |
| P1 | `mobilevlm` | `mtgv/MobileVLM_V2-1.7B` |
| P1 | `multimodal.spatial_merger_vlm` | `mistralai/Pixtral-Large-Instruct-2411` |
| P1 | `step3p5v` | `SHSLab/Step-5-Preview-BF16` |
| P1 | `llava_llama` | `Efficient-Large-Model/VILA1.5-13b` |
| P1 | `mplugowl3` | `mPLUG/mPLUG-Owl3-7B-240728` |
| P1 | `otter` | `luodian/OTTER-Image-MPT7B` |
| P1 | `monkey` | `echo840/Monkey` |

#### `multimodal.token_fusion_mlp` — Token-Concat MLP VLM (LLaVA / PaliGemma / Gemma 3) (19 HF repos, 8 arch keys)

- **Priority:** `P1` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Shared Architecture Keys:** `CogVLMForCausalLM`, `cohere2_vision`, `gemma3`, `llava`, `llava_next`, `paligemma`, `shieldgemma2`, `smolvlm`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `smolvlm` | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` |
| P1 | `gemma3` | `google/gemma-3-4b-it` |
| P1 | `llava` | `llava-hf/llava-1.5-7b-hf` |
| P1 | `gemma3` | `google/medgemma-4b-it` |
| P1 | `gemma3` | `google/gemma-3-12b-it` |
| P1 | `gemma3` | `google/gemma-3-27b-it` |
| P1 | `gemma3` | `unsloth/gemma-3-4b-it-GGUF` |
| P1 | `smolvlm` | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` |
| P1 | `llava_next` | `llava-hf/llava-v1.6-mistral-7b-hf` |
| P1 | `paligemma` | `google/paligemma-3b-pt-224` |
| P1 | `llava` | `mistral-experimental/pixtral-12b` |
| P1 | `smolvlm` | `HuggingFaceTB/SmolVLM2-256M-Video-Instruct` |
| P1 | `shieldgemma2` | `google/shieldgemma-2-4b-it` |
| P1 | `CogVLMForCausalLM` | `THUDM/cogvlm2-llama3-chat-19B` |
| P1 | `CogVLMForCausalLM` | `zai-org/cogvlm2-llama3-chat-19B` |
| P1 | `cohere2_vision` | `CohereLabs/command-a-plus-05-2026-w4a4` |
| P1 | `paligemma` | `google/paligemma2-3b-pt-224` |
| P1 | `paligemma` | `google/paligemma2-10b-pt-448` |
| P1 | `llava` | `01-ai/Yi-VL-34B` |

#### `multimodal.dual_contrastive` — Symmetric Dual-Tower Contrastive Encoder (CLIP / SigLIP / CLAP) (12 HF repos, 4 arch keys)

- **Priority:** `P1` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.embedding_pooling`
- **Common Subfamily Pipeline:** Vision Patch Conv & Spatial Pos Embed (ViT) -> Vision Transformer Dual-Tower Stack -> Paired Text Transformer Encoder Tower -> L2 Normalization & InfoNCE / Sigmoid Similarity Head
- **Shared Architecture Keys:** `align`, `clap`, `clip`, `multimodal.dual_contrastive`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `clip` | `openai/clip-vit-base-patch32` |
| P0 | `clap` | `laion/clap-htsat-fused` |
| P0 | `clip` | `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` |
| P0 | `clip` | `openai/clip-vit-large-patch14` |
| P0 | `clip` | `openai/clip-vit-base-patch16` |
| P1 | `clap` | `laion/clap-htsat-unfused` |
| P1 | `clap` | `laion/larger_clap_general` |
| P1 | `clip` | `laion/CLIP-ViT-H-14-laion2B-s32B-b79K` |
| P1 | `multimodal.dual_contrastive` | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` |
| P1 | `align` | `kakaobrain/align-base` |
| P1 | `clip` | `facebook/metaclip-h14-fullcc2.5b` |
| P1 | `multimodal.dual_contrastive` | `sentence-transformers/clip-ViT-B-32` |

#### `multimodal.early_fusion_moe_vlm` — Early-Fusion Chunked-Attention MoE VLM (Llama 4) (3 HF repos, 1 arch keys)

- **Priority:** `P1` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** MetaCLIP Native ViT & Pixel-Shuffle Vision Projector -> Unified Text + Early-Fusion Image Token Stream -> Chunked Local + NoPE Global Attention Blocks (iRoPE) -> Sparse Routed + Always-On Shared Expert MoE FFN -> Causal Multimodal LM Output Head
- **Shared Architecture Keys:** `llama4`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `llama4` | `meta-llama/Llama-Guard-4-12B` |
| P1 | `llama4` | `meta-llama/Llama-4-Scout-17B-16E-Instruct` |
| P1 | `llama4` | `meta-llama/Llama-4-Maverick-17B-128E-Instruct` |

#### `multimodal.cross_attention_vlm` — Gated Cross-Attention VLM (Mllama / Flamingo) (2 HF repos, 1 arch keys)

- **Priority:** `P1` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Shared Architecture Keys:** `mllama`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `mllama` | `meta-llama/Llama-3.2-11B-Vision-Instruct` |
| P1 | `mllama` | `meta-llama/Llama-3.2-90B-Vision-Instruct` |

#### `multimodal.audio_language_model` — Audio-Language Model (Qwen-Audio / Voxtral / Phi-4-MM) (13 HF repos, 7 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Audio Waveform STFT & Log-Mel Spectrogram Stem -> Whisper / Conformer Bidirectional Audio Encoder -> Causal Text Instruction Tokenizer & Fusion Proj -> Causal LLM Joint Audio-Text Decoder Stack -> Text Response Vocab Logits Head
- **Shared Architecture Keys:** `granite_speech`, `multimodal.audio_language_model`, `phi4mm`, `qwen2_audio`, `qwen3_asr`, `ultravox`, `voxtral`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `qwen3_asr` | `Qwen/Qwen3-ASR-1.7B` |
| P1 | `voxtral` | `mistralai/Voxtral-Mini-3B-2507` |
| P1 | `qwen3_asr` | `Qwen/Qwen3-ForcedAligner-0.6B` |
| P1 | `qwen3_asr` | `Qwen/Qwen3-ASR-0.6B` |
| P2 | `qwen2_audio` | `Qwen/Qwen2-Audio-7B-Instruct` |
| P2 | `phi4mm` | `microsoft/Phi-4-multimodal-instruct` |
| P2 | `granite_speech` | `ibm-granite/granite-speech-5.0-2b` |
| P2 | `ultravox` | `fixie-ai/ultravox-v0_5-llama-3_2-1b` |
| P2 | `granite_speech` | `ibm-granite/granite-speech-3.3-2b` |
| P2 | `voxtral` | `mistralai/Voxtral-Small-24B-2507` |
| P2 | `granite_speech` | `ibm-granite/granite-speech-3.3-8b` |
| P2 | `ultravox` | `fixie-ai/ultravox-v0_5-llama-3_1-8b` |
| P2 | `multimodal.audio_language_model` | `VITA-MLLM/Freeze-Omni` |

#### `multimodal.unified_any_to_any` — Unified Discrete Any-to-Any Transformer (Chameleon / Janus / Gemma 4) (12 HF repos, 7 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `generative.autoregressive, generative.vq_latent` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Discrete VQ-GAN / Pixel Codebook Image Tokenizer -> Shared Text + Discrete Vision Multimodal Embedding -> Unified Any-to-Any Autoregressive / Hybrid Transformer -> Discrete VQ Decoder & Unified Multimodal Output Heads
- **Shared Architecture Keys:** `OmniGen2Pipeline`, `Showo`, `bagel`, `gemma3n`, `gemma4`, `gemma4_unified`, `multi_modality`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `gemma4` | `google/gemma-4-31B-it` |
| P0 | `gemma4` | `google/gemma-4-E4B-it` |
| P0 | `gemma4` | `google/gemma-4-26B-A4B-it` |
| P0 | `gemma4` | `google/gemma-4-E2B-it` |
| P0 | `gemma4_unified` | `google/gemma-4-12B-it` |
| P2 | `gemma3n` | `google/gemma-3n-E2B-it` |
| P2 | `gemma3n` | `google/gemma-3n-E4B-it` |
| P2 | `bagel` | `ByteDance-Seed/BAGEL-7B-MoT` |
| P2 | `multi_modality` | `deepseek-ai/Janus-Pro-7B` |
| P2 | `OmniGen2Pipeline` | `OmniGen2/OmniGen2` |
| P2 | `Showo` | `showlab/show-o` |
| P2 | `multi_modality` | `deepseek-ai/deepseek-vl-7b-chat` |

#### `multimodal.vision_encoder_decoder` — Vision-to-Seq2Seq Encoder-Decoder (Florence-2 / Donut / TrOCR) (10 HF repos, 3 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Shared Architecture Keys:** `florence2`, `pix2struct`, `vision-encoder-decoder`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `florence2` | `microsoft/Florence-2-base` |
| P1 | `vision-encoder-decoder` | `microsoft/trocr-base-printed` |
| P1 | `florence2` | `microsoft/Florence-2-large` |
| P2 | `vision-encoder-decoder` | `microsoft/trocr-large-printed` |
| P2 | `vision-encoder-decoder` | `microsoft/trocr-base-handwritten` |
| P2 | `vision-encoder-decoder` | `vikp/surya_rec2` |
| P2 | `vision-encoder-decoder` | `vikp/texify` |
| P2 | `vision-encoder-decoder` | `naver-clova-ix/donut-base` |
| P2 | `pix2struct` | `google/pix2struct-base` |
| P2 | `vision-encoder-decoder` | `facebook/nougat-base` |

#### `multimodal.thinker_talker_omni` — Thinker-Talker Omni Multimodal System (Qwen-Omni) (8 HF repos, 7 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `generative.autoregressive, generative.flow_matching` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** NaViT / Dynamic Vision + Video Frame Encoder -> Streaming Audio Front-End & Acoustic Stem -> Omni Thinker Core LLM (Time-Aligned M-RoPE) -> Dual-AR Talker Codec Predictor (RVQ Audio Units) -> Streaming DiT Flow / BigVGAN Token2Wav Synthesizer
- **Shared Architecture Keys:** `cosmos3_omni`, `minicpmo`, `muse_spark`, `nemotron_h_omni`, `personaplex`, `qwen2_5_omni`, `qwen3_omni_moe`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `personaplex` | `nvidia/personaplex-7b-v1` |
| P1 | `qwen3_omni_moe` | `Qwen/Qwen3-Omni-30B-A3B-Instruct` |
| P2 | `minicpmo` | `openbmb/MiniCPM-o-4_5` |
| P2 | `qwen2_5_omni` | `Qwen/Qwen2.5-Omni-7B` |
| P2 | `nemotron_h_omni` | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` |
| P2 | `minicpmo` | `openbmb/MiniCPM-o-2_6` |
| P2 | `muse_spark` | `meta-models/Muse-Spark-Open-816B-A42B` |
| P2 | `cosmos3_omni` | `nvidia/Cosmos3-Super-Text2Image` |

#### `multimodal.qformer_bridge` — Q-Former Query Bridge VLM (BLIP-2 / InstructBLIP) (5 HF repos, 3 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Frozen ViT Patch Stem & Position Embedding -> Frozen Vision Transformer Encoder (EVA-CLIP / ViT-g) -> Q-Former 32-Query Cross-Attention Bottleneck -> Projected Query Prefix + Causal LLM / T5 Head
- **Shared Architecture Keys:** `blip`, `blip-2`, `instructblip`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `blip` | `Salesforce/blip-image-captioning-base` |
| P1 | `blip` | `Salesforce/blip-vqa-base` |
| P1 | `blip` | `Salesforce/blip-image-captioning-large` |
| P2 | `blip-2` | `Salesforce/blip2-opt-2.7b` |
| P2 | `instructblip` | `Salesforce/instructblip-vicuna-7b` |

#### `multimodal.multi_vision_backbone` — Dual/Multi-Vision Tower VLM (Unlimited-OCR / DeepSeek-VL2) (4 HF repos, 3 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Semantic ViT Tower (SigLIP / CLIP High-Level Semantics) -> High-Res Local Vision Tower (SAM-ViT / ConvNeXt) -> Cross-Tower Feature Concatenation & Causal LLM Decoder -> Multimodal OCR & Fine-Detail LM Head
- **Shared Architecture Keys:** `cambrian_llama`, `deepseek_vl_v2`, `unlimited_ocr`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `unlimited_ocr` | `baidu/Unlimited-OCR` |
| P0 | `deepseek_vl_v2` | `deepseek-ai/DeepSeek-OCR` |
| P2 | `deepseek_vl_v2` | `deepseek-ai/deepseek-vl2` |
| P2 | `cambrian_llama` | `nyu-visionx/cambrian-8b` |

#### `multimodal.layout_aware_document` — 2D Document Layout Transformer (LayoutLMv3 / UDOP / LiLT) (2 HF repos, 2 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.ocr_document, head.token_classification`
- **Common Subfamily Pipeline:** Text Token + Normalized 2D BBox (x0,y0,x1,y1) Embeddings -> Document Page Visual Patch Pyramid -> Spatial Relative-Bias Multimodal Document Transformer -> Document BIO Key-Value / VQA Span Head
- **Shared Architecture Keys:** `layoutlmv2`, `layoutlmv3`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `layoutlmv3` | `microsoft/layoutlmv3-base` |
| P2 | `layoutlmv2` | `microsoft/layoutxlm-base` |

#### `multimodal.perceiver_resampler` — Perceiver / Flamingo Latent Resampler VLM (1 HF repos, 1 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Variable-Resolution Vision / Video Frame Patch Stem -> Vision Transformer Stack over Arbitrary Frame Counts -> Perceiver Fixed-Latent Cross-Attention Resampler -> Downstream Language Backbone & Output Head
- **Shared Architecture Keys:** `multimodal.perceiver_resampler`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P2 | `multimodal.perceiver_resampler` | `openflamingo/OpenFlamingo-9B-vitl-mpt7b` |

#### `multimodal.late_interaction_retrieval` — Visual Document Multi-Vector MaxSim Retriever (ColPali / ColQwen2 / ColModernVBERT) (3 HF repos, 1 arch keys)

- **Priority:** `P6` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.embedding_pooling`
- **Common Subfamily Pipeline:** Document Page VLM Encoder Backbone (PaliGemma / Qwen2-VL) -> Dense Document Multi-Vector Projection (D=128 per Patch) -> Query Multi-Vector Per-Token Transformer Encoder -> ColBERT-Style Cross-Token Late Interaction MaxSim Scorer
- **Shared Architecture Keys:** `multimodal.late_interaction_retrieval`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P2 | `multimodal.late_interaction_retrieval` | `vidore/colqwen2-v1.0` |
| P3 | `multimodal.late_interaction_retrieval` | `vidore/colpali-v1.2` |
| P3 | `multimodal.late_interaction_retrieval` | `vidore/colpali-v1.3` |

#### `multimodal.encoder_free_vlm` — ViT-Free Linear-Patch Decoder VLM (Fuyu-8B) (1 HF repos, 1 arch keys)

- **Priority:** `P6` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Raw 30x30 RGB Raster Patch Linear Projection (Zero ViT) -> Text Token Embed + Raw Pixel Sequence Packing -> Unified Decoder Stack Processing Both Pixels & Words (Persimmon) -> Causal Text Vocabulary Prediction Head
- **Shared Architecture Keys:** `fuyu`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P3 | `fuyu` | `adept/fuyu-8b` |

#### `multimodal.fusion_encoder_vl` — Pre-LLM Co-Attention / Merged Vision-Language Encoder (FLAVA / ViLT / Kosmos-2 / BridgeTower) (1 HF repos, 1 arch keys)

- **Priority:** `P6` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.sequence_classification, head.object_detection`
- **Common Subfamily Pipeline:** Unimodal Vision ViT / Patch Feature Encoder -> Unimodal Text Tokenizer & Early Text Encoder Stack -> Co-Attention / Merged Multimodal Fusion Encoder Stack -> Multitask ITM / MLM / Grounded BBox Classification Head
- **Shared Architecture Keys:** `kosmos-2`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P3 | `kosmos-2` | `microsoft/kosmos-2-patch14-224` |

#### `multimodal.image_prefix_captioner` — Visual-Prefix Causal Text Decoder (GIT) (1 HF repos, 1 arch keys)

- **Priority:** `P6` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** CLIP / Florence Visual Patch Embedder & Projection -> Prefix Multimodal Packing ([Img Tokens | Prompt Text]) -> Single-Stream Prefix-LM Transformer (Bidirectional Img + Causal Txt) -> Autoregressive Image Captioning & VQA Logits Head
- **Shared Architecture Keys:** `git`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P4 | `git` | `xai-org/grok-2` |

### Family: Computer Vision & Image Generation (`vision`)

#### `vision.isotropic_vit` — Isotropic Patch Vision Transformer (ViT) (19 HF repos, 4 arch keys)

- **Priority:** `P1` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `backbone`
- **Shared Architecture Keys:** `deit`, `dinov2`, `vision.isotropic_vit`, `vit`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `vit` | `google/vit-base-patch16-224` |
| P0 | `dinov2` | `facebook/dinov2-base` |
| P0 | `dinov2` | `facebook/dinov2-small` |
| P0 | `vit` | `Falconsai/nsfw_image_detection` |
| P1 | `dinov2` | `facebook/dinov2-large` |
| P1 | `vit` | `facebook/dino-vitb16` |
| P1 | `dinov2` | `facebook/dinov2-giant` |
| P1 | `vision.isotropic_vit` | `timm/mobilenetv3_large_100.ra_in1k` |
| P1 | `vision.isotropic_vit` | `timm/inception_v4.tf_in1k` |
| P1 | `dinov2` | `microsoft/rad-dino` |
| P1 | `vision.isotropic_vit` | `timm/densenet121.ra_in1k` |
| P1 | `vision.isotropic_vit` | `timm/eva02_large_patch14_448.mim_m38m_ft_in22k_in1k` |
| P1 | `vit` | `facebook/dino-vits16` |
| P1 | `vision.isotropic_vit` | `timm/vgg16.tv_in1k` |
| P1 | `vision.isotropic_vit` | `timm/resnext50_32x4d.a1h_in1k` |
| P1 | `vision.isotropic_vit` | `timm/inception_v3.tv_in1k` |
| P1 | `vision.isotropic_vit` | `timm/tf_efficientnetv2_l.in21k_ft_in1k` |
| P1 | `vision.isotropic_vit` | `timm/vgg19.tv_in1k` |
| P1 | `deit` | `facebook/deit-base-distilled-patch16-224` |

#### `vision.residual_cnn` — Multi-Stage Residual ConvNet (ResNet / RegNet / BiT) (6 HF repos, 2 arch keys)

- **Priority:** `P1` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.sequence_classification, head.embedding_pooling`
- **Common Subfamily Pipeline:** 7x7 Strided Conv1 + BatchNorm + MaxPool Stem -> Bottleneck ResNet Stages 1-2 (Fine Spatial) -> Deep ResNet Stages 3-4 (Semantic Features) -> Global AvgPool & Linear Classification Head
- **Shared Architecture Keys:** `regnet`, `resnet`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `resnet` | `microsoft/resnet-50` |
| P1 | `resnet` | `microsoft/resnet-18` |
| P1 | `regnet` | `facebook/regnet-y-040` |
| P1 | `resnet` | `microsoft/resnet-152` |
| P1 | `resnet` | `microsoft/resnet-34` |
| P1 | `resnet` | `microsoft/resnet-101` |

#### `vision.modern_cnn` — Modern Depthwise ConvNet (ConvNeXt / InternImage) (5 HF repos, 3 arch keys)

- **Priority:** `P1` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.sequence_classification, head.embedding_pooling`
- **Common Subfamily Pipeline:** Patchify 4x4 Conv Stem + Channels-First LayerNorm -> 7x7 Depthwise Spatial Conv + Inverted Bottleneck -> Multi-Stage 2x Strided Pyramid Compression -> Global Average Pool & Classification Head
- **Shared Architecture Keys:** `convnext`, `convnextv2`, `internimage`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `convnext` | `facebook/convnext-base-224-22k` |
| P1 | `convnextv2` | `facebook/convnextv2-base-22k-224` |
| P1 | `convnext` | `facebook/convnext-base-224` |
| P1 | `convnext` | `facebook/convnext-large-224` |
| P1 | `internimage` | `OpenGVLab/internimage_xl_22kto1k_384` |

#### `vision.hierarchical_transformer` — Hierarchical Spatial Pyramid Vision Transformer (4 HF repos, 2 arch keys)

- **Priority:** `P1` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.sequence_classification, head.embedding_pooling`
- **Shared Architecture Keys:** `swin`, `swinv2`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `swin` | `microsoft/swin-base-patch4-window7-224` |
| P1 | `swinv2` | `microsoft/swinv2-base-patch4-window12-192-22k` |
| P1 | `swin` | `microsoft/swin-large-patch4-window7-224` |
| P1 | `swin` | `microsoft/swin-large-patch4-window12-384` |

#### `vision.mobile_inverted_cnn` — Depthwise Separable / Mobile Hybrid CNN (MobileNet / EfficientNet) (4 HF repos, 3 arch keys)

- **Priority:** `P1` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.sequence_classification, head.embedding_pooling`
- **Common Subfamily Pipeline:** Edge 3x3 Depthwise Stem & Channel Expand -> MBConv Inverted Residual + Squeeze-Excitation -> 1x1 High-Channel Feature Mixing & Pool -> Dropout & Edge Classifier Head
- **Shared Architecture Keys:** `efficientnet`, `mobilenet_v1`, `mobilenet_v2`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `mobilenet_v2` | `google/mobilenet_v2_1.0_224` |
| P1 | `efficientnet` | `google/efficientnet-b7` |
| P1 | `efficientnet` | `google/efficientnet-b0` |
| P1 | `mobilenet_v1` | `google/mobilenet_v1_1.0_224` |

#### `vision.siglip_naflex_pooler` — SigLIP NaFlex & Attention-Pool Vision Encoder (4 HF repos, 1 arch keys)

- **Priority:** `P1` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.embedding_pooling`
- **Shared Architecture Keys:** `siglip`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `siglip` | `google/siglip2-base-patch16-224` |
| P0 | `siglip` | `google/siglip-so400m-patch14-384` |
| P1 | `siglip` | `google/siglip-base-patch16-224` |
| P1 | `siglip` | `google/siglip2-so400m-patch14-384` |

#### `vision.diffusion_latent_unet` — Latent U-Net Diffusion (SD 1.5 / SDXL / Kandinsky) (34 HF repos, 14 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `generative.diffusion_score` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** CLIP-L & OpenCLIP-G Prompt Encoders -> Timestep Sinusoid & SDXL Micro-Conditioning -> Multi-Scale U-Net Encoder (ResNet + CrossAttn) -> U-Net Bottleneck Mid-Block -> Skip-Connected U-Net Upsample Decoder & Denoise Loop
- **Shared Architecture Keys:** `DDPMPipeline`, `IFPipeline`, `KolorsPipeline`, `LDMTextToImagePipeline`, `MiniMaxH3ImagePipeline`, `MiniMaxH3ModularPipeline`, `StableDiffusionInpaintPipeline`, `StableDiffusionInstructPix2PixPipeline`, `StableDiffusionPipeline`, `StableDiffusionUpscalePipeline`, `StableDiffusionXLImg2ImgPipeline`, `StableDiffusionXLInpaintPipeline` (+2 more)

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `MiniMaxH3ModularPipeline` | `MiniMaxAI/MiniMax-H3` |
| P0 | `StableDiffusionXLPipeline` | `stabilityai/stable-diffusion-xl-base-1.0` |
| P0 | `StableDiffusionPipeline` | `stable-diffusion-v1-5/stable-diffusion-v1-5` |
| P0 | `StableDiffusionXLPipeline` | `SG161222/RealVisXL_V5.0` |
| P0 | `MiniMaxH3ImagePipeline` | `MiniMaxAI/MiniMax-H3-Image` |
| P1 | `StableDiffusionPipeline` | `Lykon/dreamshaper-7` |
| P1 | `StableDiffusionXLPipeline` | `cagliostrolab/animagine-xl-4.0` |
| P1 | `StableDiffusionXLPipeline` | `RunDiffusion/Juggernaut-XL-v9` |
| P1 | `StableDiffusionXLPipeline` | `stabilityai/sdxl-turbo` |
| P1 | `StableDiffusionPipeline` | `stabilityai/sd-turbo` |
| P1 | `StableDiffusionPipeline` | `CompVis/stable-diffusion-v1-4` |
| P1 | `StableDiffusionInpaintPipeline` | `runwayml/stable-diffusion-inpainting` |
| P1 | `StableDiffusionInpaintPipeline` | `stable-diffusion-v1-5/stable-diffusion-inpainting` |
| P1 | `StableDiffusionPipeline` | `SG161222/Realistic_Vision_V5.1_noVAE` |
| P2 | `StableDiffusionXLImg2ImgPipeline` | `stabilityai/stable-diffusion-xl-refiner-1.0` |
| P2 | `vision.diffusion_latent_unet` | `InstantX/InstantID` |
| P2 | `StableDiffusionPipeline` | `Lykon/dreamshaper-8` |
| P2 | `StableDiffusionXLInpaintPipeline` | `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` |
| P2 | `StableDiffusionInstructPix2PixPipeline` | `timbrooks/instruct-pix2pix` |
| P2 | `StableDiffusionXLPipeline` | `playgroundai/playground-v2.5-1024px-aesthetic` |
| P2 | `vision.diffusion_latent_unet` | `TencentARC/PhotoMaker` |
| P2 | `StableDiffusionPipeline` | `prompthero/openjourney` |
| P2 | `StableDiffusionUpscalePipeline` | `stabilityai/stable-diffusion-x4-upscaler` |
| P2 | `DDPMPipeline` | `google/ddpm-celebahq-256` |
| P2 | `vision.diffusion_latent_unet` | `stabilityai/stable-diffusion-3-medium` |
| P2 | `IFPipeline` | `DeepFloyd/IF-I-XL-v1.0` |
| P2 | `KolorsPipeline` | `Kwai-Kolors/Kolors-diffusers` |
| P2 | `StableDiffusionXLPipeline` | `Kwai-Kolors/Kolors` |
| P2 | `StableDiffusionPipeline` | `riffusion/riffusion-model-v1` |
| P2 | `LDMTextToImagePipeline` | `CompVis/ldm-text2im-large-256` |
| P2 | `vision.diffusion_latent_unet` | `guozinan/PuLID` |
| P2 | `vision.diffusion_latent_unet` | `h94/IP-Adapter` |
| P2 | `vision.diffusion_latent_unet` | `lllyasviel/ControlNet` |
| P2 | `vision.diffusion_latent_unet` | `lllyasviel/ic-light` |

#### `vision.diffusion_mmdit_flow_matching` — MMDiT Rectified Flow Transformer (FLUX / SD3 / QwenImage) (32 HF repos, 16 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `generative.flow_matching` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Multi-Text Encoders (T5-XXL + CLIP-L / Qwen) -> Rectified-Flow Timestep & Guidance MLP -> 16-Ch Latent 2x2 Patchify & 2D Axis RoPE -> Dual-Stream & Single-Stream MMDiT Velocity Stack -> 16-Ch Flow KL-VAE Latent Decoder
- **Shared Architecture Keys:** `AuraFlowPipeline`, `ChromaPipeline`, `Flux2KleinPipeline`, `Flux2Pipeline`, `FluxFillPipeline`, `FluxKontextPipeline`, `FluxPipeline`, `HiDreamImagePipeline`, `QwenImage21Pipeline`, `QwenImageEditPipeline`, `QwenImageEditPlusPipeline`, `QwenImagePipeline` (+4 more)

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `vision.diffusion_mmdit_flow_matching` | `Comfy-Org/Qwen-Image-2.1` |
| P0 | `vision.diffusion_mmdit_flow_matching` | `Comfy-Org/Krea-2` |
| P0 | `vision.diffusion_mmdit_flow_matching` | `Comfy-Org/Flux-2-Klein-4B` |
| P0 | `vision.diffusion_mmdit_flow_matching` | `Comfy-Org/Flux-2-Dev` |
| P1 | `ZImagePipeline` | `Tongyi-MAI/Z-Image-Turbo` |
| P1 | `Flux2KleinPipeline` | `black-forest-labs/FLUX.2-klein-4B` |
| P1 | `QwenImagePipeline` | `Qwen/Qwen-Image` |
| P1 | `QwenImageEditPlusPipeline` | `Qwen/Qwen-Image-Edit-2509` |
| P1 | `QwenImage21Pipeline` | `Qwen/Qwen-Image-2.1` |
| P1 | `Flux2Pipeline` | `black-forest-labs/FLUX.2-dev` |
| P1 | `FluxPipeline` | `black-forest-labs/FLUX.1-schnell` |
| P1 | `FluxPipeline` | `black-forest-labs/FLUX.1-dev` |
| P2 | `QwenImageEditPipeline` | `Qwen/Qwen-Image-Edit` |
| P2 | `StableDiffusion3Pipeline` | `stabilityai/stable-diffusion-3.5-medium` |
| P2 | `FluxKontextPipeline` | `black-forest-labs/FLUX.1-Kontext-dev` |
| P2 | `Flux2KleinPipeline` | `black-forest-labs/FLUX.2-klein-9B` |
| P2 | `FluxFillPipeline` | `black-forest-labs/FLUX.1-Fill-dev` |
| P2 | `StableDiffusion3Pipeline` | `stabilityai/stable-diffusion-3.5-large` |
| P2 | `QwenImagePipeline` | `Qwen/Qwen-Image-2512` |
| P2 | `FluxPipeline` | `black-forest-labs/FLUX.1-Krea-dev` |
| P2 | `StableDiffusion3Pipeline` | `stabilityai/stable-diffusion-3-medium-diffusers` |
| P2 | `vision.diffusion_mmdit_flow_matching` | `ideogram-ai/Ideogram-4.6-dev` |
| P2 | `hunyuan_image_3_moe` | `tencent/HunyuanImage-3.0` |
| P2 | `vision.diffusion_mmdit_flow_matching` | `declare-lab/TangoFlux` |
| P2 | `StableDiffusion3Pipeline` | `stabilityai/stable-diffusion-3.5-large-turbo` |
| P2 | `AuraFlowPipeline` | `fal/AuraFlow-v0.3` |
| P2 | `HiDreamImagePipeline` | `HiDream-ai/HiDream-I1-Full` |
| P2 | `AuraFlowPipeline` | `fal/AuraFlow` |
| P2 | `vision.diffusion_mmdit_flow_matching` | `tencent/HunyuanImage-2.1` |
| P2 | `vision.diffusion_mmdit_flow_matching` | `inclusionAI/AI-Transparency` |
| P2 | `ChromaPipeline` | `lodestones/Chroma` |
| P2 | `vision.diffusion_mmdit_flow_matching` | `rain1011/pyramid-flow-sd3` |

#### `vision.diffusion_spatial_control_adapters` — Zero-Conv Spatial Control & Adapter Branch (ControlNet / T2I) (6 HF repos, 2 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `generative.diffusion_score, generative.flow_matching` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Spatial Hint Conv Embed (Canny / Depth / Pose) -> Diffusion Timestep & Prompt Conditioning -> Trainable Control Encoder Copy + Zero-Convs -> Locked Base Decoder Skip Injection & VAE Decode
- **Shared Architecture Keys:** `ControlNetModel`, `T2IAdapter`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P2 | `ControlNetModel` | `diffusers/controlnet-canny-sdxl-1.0` |
| P2 | `ControlNetModel` | `lllyasviel/control_v11p_sd15_canny` |
| P2 | `ControlNetModel` | `lllyasviel/control_v11p_sd15_openpose` |
| P2 | `ControlNetModel` | `lllyasviel/sd-controlnet-canny` |
| P2 | `T2IAdapter` | `TencentARC/t2i-adapter-canny-sdxl-1.0` |
| P2 | `T2IAdapter` | `TencentARC/t2iadapter_canny_sd14v1` |

#### `vision.diffusion_class_dit` — Class/Text AdaLN-Zero DiT (DiT / PixArt / HunyuanDiT / Lumina) (5 HF repos, 5 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `generative.diffusion_score, generative.flow_matching` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Timestep Sinusoid & Shared AdaLN-Zero MLP -> Class / T5 Text Caption Projection -> AdaLN-Zero Self-Attn + Cross-Attn DiT Stack -> Linear Unpatchify & KL-VAE Pixel Decoder
- **Shared Architecture Keys:** `HunyuanDiTPipeline`, `Lumina2Pipeline`, `PixArtAlphaPipeline`, `PixArtSigmaPipeline`, `vision.diffusion_class_dit`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P2 | `PixArtSigmaPipeline` | `PixArt-alpha/PixArt-Sigma-XL-2-1024-MS` |
| P2 | `PixArtAlphaPipeline` | `PixArt-alpha/PixArt-XL-2-1024-MS` |
| P2 | `Lumina2Pipeline` | `Alpha-VLLM/Lumina-Image-2.0` |
| P2 | `HunyuanDiTPipeline` | `Tencent-Hunyuan/HunyuanDiT-Diffusers` |
| P2 | `vision.diffusion_class_dit` | `Alpha-VLLM/Lumina-Next-SFT` |

#### `vision.diffusion_linear_attention_dit` — Linear-Attention DiT & Deep Compression AE (Sana) (3 HF repos, 2 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `generative.flow_matching` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Gemma Prompt Encoder & Flow Timestep MLP -> DC-AE 32x High-Compression Latent Stem -> ReLU Linear Attention + Mix-FFN DiT Stack -> Flow Velocity Head & PixelShuffle DC-AE Decode
- **Shared Architecture Keys:** `SanaPipeline`, `vision.diffusion_linear_attention_dit`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P2 | `vision.diffusion_linear_attention_dit` | `Efficient-Large-Model/Sana_1600M_1024px` |
| P2 | `vision.diffusion_linear_attention_dit` | `Efficient-Large-Model/Sana-Video_2.5` |
| P2 | `SanaPipeline` | `Efficient-Large-Model/Sana_1600M_1024px_diffusers` |

#### `vision.diffusion_vae_tokenizer` — Continuous KL-VAE / Tiny-VAE Spatial Autoencoder (2 HF repos, 1 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `generative.vae` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Image Spatial Input & ConvIn Stem -> Multi-Resolution ResNet Conv Encoder (8x Down) -> Latent Bottleneck Quantization & Scale Norm -> Symmetric Up-Block ResNet Pixel Decoder
- **Shared Architecture Keys:** `AutoencoderKL`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `AutoencoderKL` | `madebyollin/sdxl-vae-fp16-fix` |
| P1 | `AutoencoderKL` | `stabilityai/sd-vae-ft-mse` |

#### `vision.depth_estimation_and_dpt` — Dense Prediction Transformer (DPT / DepthAnything / DepthPro) (16 HF repos, 6 arch keys)

- **Priority:** `P3` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.depth_normal`
- **Common Subfamily Pipeline:** Image Patchify + 2D Pos Stem -> Multi-Hook DINOv2 / ViT Backbone -> DPT Reassemble + Residual Feature Fusion (RefineNet) -> Monocular Depth / Surface Normal Conv Head
- **Shared Architecture Keys:** `MarigoldDepthPipeline`, `depth_anything`, `depth_pro`, `dpt`, `vision.depth_estimation_and_dpt`, `zoedepth`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `depth_anything` | `depth-anything/Depth-Anything-V2-Small-hf` |
| P1 | `vision.depth_estimation_and_dpt` | `lpiccinelli/unidepth-v2-vitl14` |
| P1 | `vision.depth_estimation_and_dpt` | `depth-anything/DA3NESTED-GIANT-LARGE-1.1` |
| P2 | `depth_anything` | `LiheYoung/depth-anything-large-hf` |
| P2 | `depth_anything` | `depth-anything/Depth-Anything-V2-Large-hf` |
| P2 | `depth_anything` | `depth-anything/Depth-Anything-V2-Base-hf` |
| P2 | `vision.depth_estimation_and_dpt` | `depth-anything/DA3-LARGE` |
| P2 | `dpt` | `Intel/dpt-hybrid-midas` |
| P2 | `vision.depth_estimation_and_dpt` | `depth-anything/DA3-LARGE-1.1` |
| P2 | `depth_pro` | `apple/DepthPro-hf` |
| P2 | `vision.depth_estimation_and_dpt` | `apple/DepthPro` |
| P2 | `zoedepth` | `Intel/zoedepth-nyu-kitti` |
| P3 | `dpt` | `Intel/dpt-large` |
| P3 | `depth_anything` | `LiheYoung/depth-anything-small-hf` |
| P3 | `MarigoldDepthPipeline` | `prs-eth/marigold-depth-v1-1` |
| P3 | `MarigoldDepthPipeline` | `prs-eth/marigold-depth-v1-0` |

#### `vision.object_detection_set` — Set-Prediction Object Detector (DETR / RT-DETR / D-FINE) (16 HF repos, 6 arch keys)

- **Priority:** `P3` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.object_detection`
- **Common Subfamily Pipeline:** Multi-Scale Vision Backbone + FPN Neck -> Multi-Scale Deformable / AIFI Encoder -> Learnable Object Queries Cross-Attention Decoder -> Bipartite Class & BBox Regression FFN Heads
- **Shared Architecture Keys:** `deformable_detr`, `detr`, `rt_detr`, `table-transformer`, `vision.object_detection_set`, `yolos`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `table-transformer` | `microsoft/table-transformer-structure-recognition` |
| P1 | `rt_detr` | `PekingU/rtdetr_r101vd_coco_o365` |
| P1 | `yolos` | `hustvl/yolos-small` |
| P1 | `table-transformer` | `microsoft/table-transformer-detection` |
| P1 | `detr` | `facebook/detr-resnet-50` |
| P2 | `rt_detr` | `PekingU/rtdetr_r50vd` |
| P2 | `vision.object_detection_set` | `Ultralytics/YOLOv8` |
| P2 | `vision.object_detection_set` | `Ultralytics/YOLO11` |
| P2 | `vision.object_detection_set` | `Ultralytics/YOLO26` |
| P3 | `vision.object_detection_set` | `jameslahm/yoloe` |
| P3 | `deformable_detr` | `SenseTime/deformable-detr` |
| P3 | `detr` | `facebook/detr-resnet-101` |
| P3 | `yolos` | `hustvl/yolos-base` |
| P3 | `vision.object_detection_set` | `Ultralytics/YOLOv5` |
| P3 | `vision.object_detection_set` | `jameslahm/yolov10x` |
| P3 | `vision.object_detection_set` | `wondervictor/YOLO-World` |

#### `vision.dense_segmentation` — Universal Pixel-Decoder Masked Attention (Mask2Former / SegFormer) (11 HF repos, 6 arch keys)

- **Priority:** `P3` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.semantic_segmentation, head.instance_segmentation`
- **Common Subfamily Pipeline:** Hierarchical Vision Backbone (Swin / ConvNeXt) -> Multi-Scale Pixel FPN / Deformable Decoder -> Masked-Attention Transformer Query Decoder -> Universal Class + Binary Mask Dot-Product Head
- **Shared Architecture Keys:** `BiRefNet`, `mask2former`, `oneformer`, `segformer`, `segformerforsemanticsegmentation`, `vision.dense_segmentation`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `BiRefNet` | `ZhengPeng7/BiRefNet` |
| P1 | `segformer` | `nvidia/segformer-b2-finetuned-ade-512-512` |
| P1 | `mask2former` | `facebook/mask2former-swin-large-ade-semantic` |
| P1 | `BiRefNet` | `briaai/RMBG-2.0` |
| P1 | `segformer` | `nvidia/segformer-b0-finetuned-ade-512-512` |
| P1 | `segformerforsemanticsegmentation` | `briaai/RMBG-1.4` |
| P2 | `segformer` | `nvidia/segformer-b5-finetuned-ade-640-640` |
| P2 | `oneformer` | `shi-labs/oneformer_ade20k_swin_large` |
| P3 | `mask2former` | `facebook/mask2former-swin-large-coco-panoptic` |
| P3 | `mask2former` | `facebook/mask2former-swin-large-coco-instance` |
| P3 | `vision.dense_segmentation` | `xdecoder/SEEM` |

#### `vision.promptable_segmentation` — Promptable Two-Way Mask Transformer (SAM 1–3) (7 HF repos, 2 arch keys)

- **Priority:** `P3` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.instance_segmentation`
- **Common Subfamily Pipeline:** High-Res ViT / Hiera Image Encoder (Window+Global) -> Point / Box Coords & Mask Dense Prompt Encoder -> Two-Way Bidirectional Prompt<->Image Cross-Attn -> Multi-Mask Hypernetwork MLP & IoU Score Head
- **Shared Architecture Keys:** `sam`, `vision.promptable_segmentation`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `sam` | `facebook/sam-vit-base` |
| P1 | `sam` | `facebook/sam-vit-huge` |
| P3 | `sam` | `wanglab/medsam-vit-base` |
| P3 | `sam` | `flaviagiammarino/medsam-vit-base` |
| P3 | `vision.promptable_segmentation` | `An-619/FastSAM` |
| P3 | `vision.promptable_segmentation` | `dhkim2810/MobileSAM` |
| P3 | `vision.promptable_segmentation` | `yunyangx/EfficientSAM` |

#### `vision.masked_image_reconstruction` — Masked Image Modeling Encoder-Decoder (MAE / BEiT / DINOv3) (6 HF repos, 3 arch keys)

- **Priority:** `P3` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Patchify + Random High-Ratio Masking (75%) -> Asymmetric Visible-Patch ViT Encoder -> Shared [MASK] Insert + Lightweight Pixel Decoder -> Normalized Patch Pixel Reconstruction Head
- **Shared Architecture Keys:** `beit`, `dinov3_vit`, `vit_mae`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `dinov3_vit` | `facebook/dinov3-vitl16-pretrain-lvd1689m` |
| P1 | `dinov3_vit` | `facebook/dinov3-vitb16-pretrain-lvd1689m` |
| P2 | `dinov3_vit` | `facebook/dinov3-vith16plus-pretrain-lvd1689m` |
| P2 | `vit_mae` | `facebook/vit-mae-base` |
| P3 | `beit` | `microsoft/beit-base-patch16-224-pt22k-ft22k` |
| P3 | `beit` | `microsoft/beit-base-patch16-224` |

#### `vision.open_vocab_detection` — Open-Vocabulary Grounding Detector (GroundingDINO / OWLv2) (4 HF repos, 3 arch keys)

- **Priority:** `P3` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.object_detection`
- **Common Subfamily Pipeline:** Multi-Scale Vision Encoder & Spatial Features -> Text Prompt Class Phrase Encoder (CLIP/BERT) -> Bi-Directional Vision-Text Grounding Fusion -> Contrastive Text-Region Logits & Box Head
- **Shared Architecture Keys:** `grounding-dino`, `owlv2`, `owlvit`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `grounding-dino` | `IDEA-Research/grounding-dino-base` |
| P0 | `owlv2` | `google/owlv2-base-patch16-ensemble` |
| P1 | `grounding-dino` | `IDEA-Research/grounding-dino-tiny` |
| P2 | `owlvit` | `google/owlvit-base-patch32` |

#### `vision.super_resolution` — Window-Attention PixelShuffle Super-Resolution (Swin2SR / EDSR) (3 HF repos, 2 arch keys)

- **Priority:** `P3` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Shallow High-Res Feature Extraction Stem -> Residual Shifted-Window Attention Groups (RSTB) -> PixelShuffle 2x/4x Sub-Pixel Convolution Upsampler -> ConvLast RGB High-Resolution Synthesis
- **Shared Architecture Keys:** `swin2sr`, `vision.super_resolution`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P3 | `swin2sr` | `caidas/swin2SR-classical-sr-x2-64` |
| P3 | `vision.super_resolution` | `ai-forever/Real-ESRGAN` |
| P3 | `vision.super_resolution` | `Kijai/SUPIR_pruned` |

#### `vision.pose_keypoint` — Human Pose & Keypoint Transformer (ViTPose / Sapiens2 / HRNet) (2 HF repos, 2 arch keys)

- **Priority:** `P3` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.keypoint_pose`
- **Common Subfamily Pipeline:** High-Res Human/Body Crop Patchify -> ViTPose / Sapiens Per-Layer KV Vision Backbone -> 2x/4x Transposed-Conv Heatmap Deconv Decoder -> K-Joint Gaussian 2D Keypoint Heatmap Head
- **Shared Architecture Keys:** `vision.pose_keypoint`, `vitpose`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `vitpose` | `usyd-community/vitpose-base-simple` |
| P3 | `vision.pose_keypoint` | `yzd-v/DWPose` |

#### `vision.ocr_pipeline_models` — Modular Document OCR & Layout Suite (PP-OCRv5 / DocLayout) (1 HF repos, 1 arch keys)

- **Priority:** `P3` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.ocr_document, head.object_detection`
- **Common Subfamily Pipeline:** Lightweight HGNetV2 / PP-LCNet Document Backbone -> CTCL / Transformer Feature Sequence & Layout FPN -> CTC Character Decode / Table Structure / Layout Head
- **Shared Architecture Keys:** `pp_doclayout_v3`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `pp_doclayout_v3` | `PaddlePaddle/PP-DocLayoutV3_safetensors` |

#### `vision.diffusion_consistency_distilled` — Few-Step Consistency & Trajectory Distilled Diffusion (LCM / Turbo / MeanFlow) (5 HF repos, 2 arch keys)

- **Priority:** `P4` | **Status:** `supported` | **Paradigm:** `generative.consistency, generative.adversarial_distillation` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Distilled Text Prompt & Guidance Scale Cond -> Consistency Schedule (t, s -> 0 Origin Jump) -> 1-to-4 Step Distilled UNet/DiT Student Backbone -> KL-VAE One-Shot Pixel Decoder
- **Shared Architecture Keys:** `ConsistencyModelPipeline`, `vision.diffusion_consistency_distilled`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `vision.diffusion_consistency_distilled` | `ByteDance/SDXL-Lightning` |
| P1 | `vision.diffusion_consistency_distilled` | `latent-consistency/lcm-lora-sdv1-5` |
| P2 | `vision.diffusion_consistency_distilled` | `ByteDance/Hyper-SD` |
| P2 | `vision.diffusion_consistency_distilled` | `latent-consistency/lcm-lora-sdxl` |
| P4 | `ConsistencyModelPipeline` | `openai/diffusers-ct_imagenet64` |

#### `vision.diffusion_prior_cascade_unclip` — Prior Cascade & unCLIP Diffusion (Kandinsky 2/3 / Wuerstchen) (4 HF repos, 4 arch keys)

- **Priority:** `P4` | **Status:** `supported` | **Paradigm:** `generative.diffusion_score` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** CLIP Text Prompt Encoder & Token Projection -> Diffusion Timestep Schedule Conditioning -> Diffusion Prior Transformer (Text -> CLIP Image Embed) -> Image-Conditioned Decoder U-Net & Upsampler
- **Shared Architecture Keys:** `Kandinsky3Pipeline`, `KandinskyV22Pipeline`, `StableCascadeDecoderPipeline`, `WuerstchenDecoderPipeline`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P3 | `StableCascadeDecoderPipeline` | `stabilityai/stable-cascade` |
| P4 | `KandinskyV22Pipeline` | `kandinsky-community/kandinsky-2-2-decoder` |
| P4 | `Kandinsky3Pipeline` | `kandinsky-community/kandinsky-3` |
| P4 | `WuerstchenDecoderPipeline` | `warp-ai/wuerstchen` |

#### `vision.optical_flow_tracking` — 4D All-Pairs Correlation + Iterative Tracker (RAFT / CoTracker / TAPIR) (3 HF repos, 1 arch keys)

- **Priority:** `P6` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Shared Siamese Feature Encoder (Frame t & t+1) -> 4D All-Pairs Multi-Scale Correlation Volume -> Recurrent ConvGRU Iterative Flow Refiner -> Learned Convex 8x Mask Flow Upsampler
- **Shared Architecture Keys:** `vision.optical_flow_tracking`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P2 | `vision.optical_flow_tracking` | `facebook/cotracker3` |
| P5 | `vision.optical_flow_tracking` | `VideoCrafter/VideoCrafter2` |
| P5 | `vision.optical_flow_tracking` | `wyysf/CraftsMan` |

### Family: Audio, Speech & Music (`audio`)

#### `audio.ar_codec_tts_music` — Autoregressive Codec TTS & Music LM (Qwen3-TTS / MusicGen / OmniVoice) (22 HF repos, 8 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Text Prompt & Reference Speaker Embedding + Delay Codecs -> Optional Text / Audio Conditioning Cross-Attention Bridge -> Autoregressive Delay-Pattern / MTP Codec Transformer LM -> Multi-Codebook Acoustic Codec -> Waveform Synthesizer
- **Shared Architecture Keys:** `audio.ar_codec_tts_music`, `bark`, `dual_ar`, `musicgen`, `musicgen_melody`, `parler_tts`, `qwen3_tts`, `yue2`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `qwen3_tts` | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` |
| P0 | `audio.ar_codec_tts_music` | `ResembleAI/chatterbox` |
| P0 | `musicgen` | `facebook/musicgen-medium` |
| P0 | `qwen3_tts` | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` |
| P0 | `audio.ar_codec_tts_music` | `openbmb/VoxCPM2` |
| P0 | `qwen3_tts` | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` |
| P2 | `audio.ar_codec_tts_music` | `myshell-ai/MeloTTS-English` |
| P2 | `musicgen` | `facebook/musicgen-small` |
| P2 | `audio.ar_codec_tts_music` | `Zyphra/Zonos-v0.1-transformer` |
| P2 | `audio.ar_codec_tts_music` | `facebook/audiogen-medium` |
| P2 | `parler_tts` | `parler-tts/parler-tts-mini-v1` |
| P2 | `yue2` | `m-a-p/YuE2-3B` |
| P2 | `bark` | `suno/bark-small` |
| P2 | `bark` | `suno/bark` |
| P2 | `dual_ar` | `fishaudio/fish-speech-1.5` |
| P2 | `musicgen_melody` | `facebook/musicgen-melody` |
| P2 | `parler_tts` | `parler-tts/parler-tts-large-v1` |
| P2 | `musicgen` | `facebook/musicgen-large` |
| P2 | `dual_ar` | `fishaudio/openaudio-s1-mini` |
| P2 | `audio.ar_codec_tts_music` | `facebook/magnet-medium-10secs` |
| P2 | `audio.ar_codec_tts_music` | `jbetker/tortoise-tts-v2` |
| P2 | `audio.ar_codec_tts_music` | `rhasspy/piper-voices` |

#### `audio.flow_diffusion_tts` — Flow-Matching / Diffusion TTS (F5-TTS / CosyVoice / VibeVoice) (15 HF repos, 3 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `generative.flow_matching, generative.diffusion_score` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Text / Phoneme Aligner & Reference Voice Conditioning -> Continuous Flow Time Schedule (t in [0, 1]) -> Conditional Flow-Matching DiT Backbone (OT-CFM Velocity Field) -> Vocos / BigVGAN Neural Vocoder Waveform Synthesis
- **Shared Architecture Keys:** `audio.flow_diffusion_tts`, `vibevoice`, `vits`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `audio.flow_diffusion_tts` | `coqui/XTTS-v2` |
| P0 | `audio.flow_diffusion_tts` | `SWivid/F5-TTS` |
| P2 | `audio.flow_diffusion_tts` | `FunAudioLLM/Fun-CosyVoice3-0.5B` |
| P2 | `vits` | `facebook/mms-tts-eng` |
| P2 | `vibevoice` | `microsoft/VibeVoice-1.5B` |
| P2 | `audio.flow_diffusion_tts` | `IndexTeam/IndexTTS-2` |
| P2 | `audio.flow_diffusion_tts` | `FunAudioLLM/CosyVoice2-0.5B` |
| P2 | `vits` | `facebook/mms-tts-hin` |
| P2 | `audio.flow_diffusion_tts` | `2Noise/ChatTTS` |
| P2 | `audio.flow_diffusion_tts` | `nari-labs/Dia-1.6B` |
| P2 | `audio.flow_diffusion_tts` | `SparkAudio/Spark-TTS-0.5B` |
| P2 | `audio.flow_diffusion_tts` | `facebook/fastspeech2-en-ljspeech` |
| P2 | `audio.flow_diffusion_tts` | `amphion/MaskGCT` |
| P2 | `audio.flow_diffusion_tts` | `myshell-ai/OpenVoiceV2` |
| P2 | `audio.flow_diffusion_tts` | `yl4579/StyleTTS2-LibriTTS` |

#### `audio.asr_seq2seq` — Audio Encoder-Decoder ASR (Whisper / Moonshine / Seamless) (14 HF repos, 3 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `head.asr_ctc, head.sequence_classification`
- **Common Subfamily Pipeline:** Audio 80/128-Bin Log-Mel & 2x Strided Conv1d Stem -> Bidirectional Acoustic Transformer Encoder (Whisper) -> Causal Cross-Attention Transcript Decoder (Timestamps & Lang) -> Multilingual ASR Token & Timestamp Vocab Head
- **Shared Architecture Keys:** `audio.asr_seq2seq`, `moonshine`, `whisper`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `audio.asr_seq2seq` | `Systran/faster-whisper-small` |
| P0 | `whisper` | `openai/whisper-small` |
| P0 | `whisper` | `openai/whisper-base` |
| P0 | `whisper` | `openai/whisper-large-v3-turbo` |
| P0 | `whisper` | `openai/whisper-large-v3` |
| P0 | `audio.asr_seq2seq` | `Systran/faster-whisper-large-v3` |
| P0 | `whisper` | `openai/whisper-tiny` |
| P1 | `whisper` | `distil-whisper/distil-large-v3` |
| P1 | `whisper` | `openai/whisper-medium` |
| P2 | `whisper` | `openai/whisper-large-v2` |
| P2 | `whisper` | `distil-whisper/distil-medium.en` |
| P2 | `audio.asr_seq2seq` | `FunAudioLLM/SenseVoiceSmall` |
| P2 | `moonshine` | `UsefulSensors/moonshine-base` |
| P2 | `audio.asr_seq2seq` | `funasr/paraformer-zh` |

#### `audio.waveform_ssl_encoder` — Waveform SSL Acoustic Encoder (Wav2Vec2 / WavLM / HuBERT) (12 HF repos, 3 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.asr_ctc, head.sequence_classification, head.embedding_pooling`
- **Common Subfamily Pipeline:** 7-Stage Raw 16kHz Waveform 1D CNN Feature Extractor -> Bidirectional Gated Relative-Pos SSL Transformer (WavLM / HuBERT) -> Product / Gumbel Latent Contrastive Quantization View (SSL) -> CTC Phoneme/Character Head or Frozen Feature Readout
- **Shared Architecture Keys:** `hubert`, `wav2vec2`, `wavlm`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `wavlm` | `microsoft/wavlm-large` |
| P0 | `wav2vec2` | `facebook/wav2vec2-base-960h` |
| P1 | `wavlm` | `microsoft/wavlm-base-plus` |
| P1 | `wav2vec2` | `facebook/wav2vec2-large-960h-lv60-self` |
| P1 | `wav2vec2` | `facebook/mms-1b-all` |
| P1 | `hubert` | `facebook/hubert-large-ll60k` |
| P2 | `wav2vec2` | `jonatasgrosman/wav2vec2-large-xlsr-53-english` |
| P2 | `wav2vec2` | `facebook/wav2vec2-large-xlsr-53` |
| P2 | `hubert` | `facebook/hubert-large-ls960-ft` |
| P2 | `wav2vec2` | `facebook/wav2vec2-large-960h` |
| P2 | `wav2vec2` | `ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition` |
| P2 | `wav2vec2` | `facebook/mms-300m` |

#### `audio.conformer_transducer` — FastConformer / Conformer ASR (CTC / RNN-T / TDT) (11 HF repos, 6 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.asr_transducer, head.asr_ctc`
- **Common Subfamily Pipeline:** 8x Depthwise Strided Conv2d Acoustic Subsampling -> Macaron Conformer Depthwise Convolution & Local Mixing Module -> Macaron Half-FFN + Relative Self-Attention Backbone -> CTC / RNN-T / Token-and-Duration Transducer (TDT) Joint Head
- **Shared Architecture Keys:** `audio.conformer_transducer`, `cohere_asr_v2`, `moonshine_streaming`, `nemotron_asr_streaming`, `parakeet_ctc`, `parakeet_tdt`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `parakeet_tdt` | `nvidia/parakeet-tdt-0.6b-v3` |
| P2 | `audio.conformer_transducer` | `nvidia/parakeet-tdt-0.6b-v2` |
| P2 | `nemotron_asr_streaming` | `nvidia/nemotron-speech-streaming-en-0.6b` |
| P2 | `parakeet_ctc` | `nvidia/parakeet-ctc-1.1b` |
| P2 | `moonshine_streaming` | `UsefulSensors/moonshine-streaming-medium` |
| P2 | `cohere_asr_v2` | `CohereLabs/cohere-transcribe-2.0` |
| P2 | `audio.conformer_transducer` | `nvidia/canary-qwen-2.5b` |
| P2 | `cohere_asr_v2` | `CohereLabs/cohere-transcribe-2.0-nano` |
| P2 | `audio.conformer_transducer` | `nvidia/canary-1b` |
| P2 | `audio.conformer_transducer` | `nvidia/Nemotron-4-340B-Instruct` |
| P2 | `audio.conformer_transducer` | `espnet/owsm_v3.1_ebf` |

#### `audio.conversational_speech_ar` — Backbone + Depth Dual-AR Speech Model (CSM / Dia / Moshi) (6 HF repos, 5 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Interleaved Multimodal Dialogue Turn & Frame-Code Embedding -> Large Temporal Backbone Transformer (Semantic c_0 + Context) -> Fast Inner Depth Transformer Predicting Fine Residual Books c_1..c_Q -> Zero-Latency Mimi / Codec Streaming Waveform Decoder
- **Shared Architecture Keys:** `audio.conversational_speech_ar`, `csm`, `gradium_phonon_tts`, `stt`, `tts`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `audio.conversational_speech_ar` | `kyutai/moshiko-pytorch-bf16` |
| P2 | `tts` | `kyutai/tts-1.6b-en_fr` |
| P2 | `gradium_phonon_tts` | `gradium/phonon-40m-multilingual` |
| P2 | `gradium_phonon_tts` | `gradium/phonon-40m-en` |
| P2 | `csm` | `sesame/csm-1b` |
| P2 | `stt` | `kyutai/stt-2.6b-en` |

#### `audio.neural_codec_rvq_fsq` — Neural Audio Codec (Mimi / EnCodec / DAC / LiquidCodec) (4 HF repos, 4 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `generative.vq_latent` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Streaming Causal SEANet Conv1d + Snake/ELU Downsampler -> Optional Semantic Transformer Bottleneck (Mimi Split-RVQ) -> Multi-Book RVQ / Split-RVQ / FSQ Vector Quantizer -> Mirrored SEANet ConvTranspose1d / Vocos Waveform Decoder
- **Shared Architecture Keys:** `dac`, `encodec`, `mimi`, `neucodec`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `mimi` | `kyutai/mimi` |
| P2 | `dac` | `descript/dac_44khz` |
| P2 | `neucodec` | `neuphonic/neucodec` |
| P2 | `encodec` | `facebook/encodec_24khz` |

#### `audio.neural_vocoder` — Neural Vocoder & Harmonic-Plus-iSTFT Synthesis (Kokoro / HiFi-GAN / BigVGAN) (2 HF repos, 1 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.vocoder`
- **Common Subfamily Pipeline:** Acoustic / Style / PLBERT Duration Conditioning Pre-Net -> BiGRU / ConvNeXt Prosody & Pre-Vocoder Feature Refiner -> Multi-Period & Multi-Scale Residual Generator (HiFi-GAN / BigVGAN) -> Final Phase Reconstruction / iSTFT / Wave Limiter Head
- **Shared Architecture Keys:** `audio.neural_vocoder`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `audio.neural_vocoder` | `hexgrad/Kokoro-82M` |
| P2 | `audio.neural_vocoder` | `nvidia/bigvgan_v2_24khz_100band_256x` |

#### `audio.fastconformer_aed` — FastConformer Attention Encoder-Decoder (Canary) (1 HF repos, 1 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** 8x Depthwise FastConformer Subsampling + Task/Lang Prompts -> FastConformer Bidirectional Encoder Stack (Canary) -> Multitask Cross-Attention Transformer Decoder (ASR / AST) -> Multi-Language SentencePiece Transcript & Translation Head
- **Shared Architecture Keys:** `canary`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `canary` | `nvidia/canary-1b-v2` |

#### `audio.mel_patch_encoder` — Spectrogram 2D Patch Encoder (AST / BEATs / HTSAT) (1 HF repos, 1 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.sequence_classification, head.embedding_pooling`
- **Common Subfamily Pipeline:** 2D Time-Frequency 16x16 Spectrogram Patch Tokenizer -> Bidirectional Audio Spectrogram ViT Encoder (AST / BEATs) -> Discrete Acoustic Tokenizer Supervision (BEATs Iteratives) -> Multi-Label AudioSet Event Classification / Embedding Head
- **Shared Architecture Keys:** `audio-spectrogram-transformer`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `audio-spectrogram-transformer` | `MIT/ast-finetuned-audioset-10-10-0.4593` |

#### `audio.diffusion_latent_and_dit` — Latent Audio & Music Diffusion DiT (Stable Audio / ACE-Step / AudioLDM) (17 HF repos, 8 arch keys)

- **Priority:** `P4` | **Status:** `supported` | **Paradigm:** `generative.diffusion_score, generative.flow_matching` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Text Prompt (T5/CLAP) + Lyric + Timing Conditioners -> Continuous Audio Flow / Diffusion Noise Schedule -> Oobleck / DCAE 1D Stereo Audio Latent Autoencoder -> 1D Audio DiT / Linear-Attention Backbone (Stable Audio / ACE-Step) -> Oobleck 1D Stereo VAE Decoder Waveform Reconstruction
- **Shared Architecture Keys:** `ACEStepTransformer2DModel`, `AudioLDM2Pipeline`, `AudioLDMPipeline`, `MossSoundEffectPipeline`, `acestep`, `audio.diffusion_latent_and_dit`, `diffrhythm`, `minimax_music3`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P2 | `acestep` | `ACE-Music/Ace-Step1.5` |
| P2 | `audio.diffusion_latent_and_dit` | `stabilityai/stable-audio-3-medium` |
| P2 | `audio.diffusion_latent_and_dit` | `google/magenta-realtime-2` |
| P3 | `audio.diffusion_latent_and_dit` | `stabilityai/stable-audio-open-1.0` |
| P3 | `audio.diffusion_latent_and_dit` | `stabilityai/stable-audio-open-small` |
| P3 | `AudioLDM2Pipeline` | `cvssp/audioldm2` |
| P3 | `MossSoundEffectPipeline` | `OpenMOSS-Team/MOSS-SoundEffect-v2.0` |
| P3 | `minimax_music3` | `MiniMaxAI/MiniMax-Music3` |
| P4 | `audio.diffusion_latent_and_dit` | `ACE-Music/ACE-Music-V1-Flash` |
| P4 | `AudioLDMPipeline` | `cvssp/audioldm-s-full-v2` |
| P4 | `AudioLDMPipeline` | `cvssp/audioldm-m-full` |
| P4 | `diffrhythm` | `ASLP-lab/DiffRhythm-base` |
| P4 | `diffrhythm` | `ASLP-lab/DiffRhythm-full` |
| P4 | `audio.diffusion_latent_and_dit` | `declare-lab/tango2` |
| P4 | `ACEStepTransformer2DModel` | `ACE-Step/ACE-Step-v1-3.5B` |
| P4 | `audio.diffusion_latent_and_dit` | `facebook/jasco-chords-drums-400M` |
| P4 | `audio.diffusion_latent_and_dit` | `hkchengrex/MMAudio` |

#### `audio.speaker_diarization_vad` — SincNet / ECAPA-TDNN Speaker Verification & VAD (PyAnnote / SpeechBrain / WeSpeaker) (7 HF repos, 1 arch keys)

- **Priority:** `P6` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.embedding_pooling`
- **Common Subfamily Pipeline:** Parametric SincNet Filterbank / FBank Waveform Front-End -> Multi-Scale SE-Res2Block TDNN / Dilated Temporal Pyramid -> Channel- & Context-Dependent Attentive Statistics Pooling -> 192-d L2 Speaker Embedding or Framewise Powerset VAD Head
- **Shared Architecture Keys:** `audio.speaker_diarization_vad`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `audio.speaker_diarization_vad` | `pyannote/speaker-diarization-3.1` |
| P0 | `audio.speaker_diarization_vad` | `pyannote/speaker-diarization-community-1` |
| P0 | `audio.speaker_diarization_vad` | `pyannote/wespeaker-voxceleb-resnet34-LM` |
| P0 | `audio.speaker_diarization_vad` | `pyannote/segmentation-3.0` |
| P0 | `audio.speaker_diarization_vad` | `speechbrain/spkrec-ecapa-voxceleb` |
| P4 | `audio.speaker_diarization_vad` | `speechbrain/tts-tacotron2-ljspeech` |
| P4 | `audio.speaker_diarization_vad` | `speechbrain/asr-crdnn-rnnlm-librispeech` |

#### `audio.enhancement_separation` — Hybrid Time-Freq Audio Source Separation & Denoising (HTDemucs / BS-RoFormer) (2 HF repos, 1 arch keys)

- **Priority:** `P6` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Time-Domain Waveform U-Net Conv Branch (Phase Preserved) -> Complex STFT Band-Split / Spectrogram U-Net Branch -> Dual-Path Time <-> Frequency Cross-Transformer & RoPE Stack -> K-Stem Complex Wiener Mask + Dual Decoder Reconstruction
- **Shared Architecture Keys:** `audio.enhancement_separation`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P2 | `audio.enhancement_separation` | `inworld/voice-isolator` |
| P3 | `audio.enhancement_separation` | `google/magenta-realtime-3` |

#### `audio.speech_unified_prepost` — Unified Pre/Post-Net Speech-Text Seq2Seq (SpeechT5) (2 HF repos, 1 arch keys)

- **Priority:** `P6` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `head.tts_acoustic`
- **Common Subfamily Pipeline:** Modality-Specific Speech/Text Pre-Nets + X-Vector Speaker Proj -> Shared Cross-Modal Relative-Pos Transformer Encoder -> Shared Cross-Attention Transformer Decoder -> Mel-Spectrogram Conv PostNet + Vocoder or Text Output Head
- **Shared Architecture Keys:** `speecht5`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `speecht5` | `microsoft/speecht5_tts` |
| P4 | `speecht5` | `microsoft/speecht5_asr` |

#### `audio.speech_emotion_prosody` — Speech Emotion & Global Style Token Prosody Encoder (SER / GST) (1 HF repos, 1 arch keys)

- **Priority:** `P6` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.sequence_classification, head.embedding_pooling`
- **Common Subfamily Pipeline:** Log-Mel Spectrogram & Low-Level Acoustic Frame Stem -> 6-Conv2d Spectral Reference Encoder + Terminal GRU -> Global Style Token (GST) Multi-Head Bank Decomposition -> Valence / Arousal / Dominance & Categorical Emotion Head
- **Shared Architecture Keys:** `audio.speech_emotion_prosody`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P4 | `audio.speech_emotion_prosody` | `microsoft/OmniParser-v2.0` |

#### `audio.voice_conversion` — Disentangled Content + Timbre Zero-Shot Voice Conversion (RVC / Seed-VC / So-VITS) (1 HF repos, 1 arch keys)

- **Priority:** `P6` | **Status:** `supported` | **Paradigm:** `generative.flow_matching, generative.gan` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Speaker-Agnostic Linguistic Content + Normalized F0 Pitch Encoder -> Target Speaker Timbre Conditioning Vector (ECAPA / CAM++) -> Conditional Flow / Normalizing Flow Acoustic Alignment (CFM / VITS) -> F0-Conditioned NSF-HiFiGAN Waveform Resynthesis
- **Shared Architecture Keys:** `audio.voice_conversion`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P5 | `audio.voice_conversion` | `Plachta/Seed-VC` |

### Family: Video & Spatiotemporal Models (`video`)

#### `video.diffusion_dit_flow_generation` — 3D-RoPE Spatiotemporal Video Flow DiT (Wan / LTX / CogVideoX / HunyuanVideo) (39 HF repos, 18 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `generative.flow_matching` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Long-Context Text Prompt Encoder (UMT5 / T5 / LLaMA) -> Flow Timestep Sinusoidal Schedule & Frame-Rate Cond -> 3D Causal Spatio-Temporal VAE Video Compressor -> 3D Axial RoPE Spatio-Temporal DiT + Flow Stack -> 3D Causal VAE Video Decoder (+ Audio Vocoder)
- **Shared Architecture Keys:** `AllegroPipeline`, `CogVideoXImageToVideoPipeline`, `CogVideoXPipeline`, `HunyuanVideoPipeline`, `HunyuanVideoTransformer3DModel`, `HunyuanVideoTransformer3DModelPacked`, `HunyuanVideo_1_5_Pipeline`, `LTX2Pipeline`, `LTXPipeline`, `StepVideoPipeline`, `WanPipeline`, `i2v` (+6 more)

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `video.diffusion_dit_flow_generation` | `Lightricks/LTX-2.5` |
| P0 | `LTXPipeline` | `Lightricks/LTX-Video` |
| P0 | `video.diffusion_dit_flow_generation` | `Lightricks/LTX-2.3` |
| P1 | `LTX2Pipeline` | `Lightricks/LTX-2` |
| P1 | `HunyuanVideoTransformer3DModelPacked` | `lllyasviel/FramePackI2V_HY` |
| P1 | `WanPipeline` | `Wan-AI/Wan2.2-TI2V-5B-Diffusers` |
| P1 | `WanPipeline` | `Wan-AI/Wan2.2-T2V-A14B-Diffusers` |
| P1 | `i2v` | `Wan-AI/Wan2.1-I2V-14B-480P` |
| P1 | `t2v` | `Wan-AI/Wan2.1-T2V-14B` |
| P2 | `vace` | `Wan-AI/Wan2.1-VACE-14B` |
| P2 | `HunyuanVideoTransformer3DModelPacked` | `lllyasviel/FramePack_F1_I2V_HY_20250503` |
| P2 | `t2v` | `Wan-AI/Wan2.1-T2V-1.3B` |
| P2 | `video.diffusion_dit_flow_generation` | `Lightricks/LTX-2.5-Diffusers` |
| P2 | `i2v` | `Wan-AI/Wan2.1-I2V-14B-720P` |
| P2 | `ti2v` | `Wan-AI/Wan2.2-TI2V-5B` |
| P2 | `video.diffusion_dit_flow_generation` | `tencent/HunyuanVideo` |
| P2 | `HunyuanVideoPipeline` | `hunyuanvideo-community/HunyuanVideo` |
| P2 | `CogVideoXPipeline` | `THUDM/CogVideoX-2b` |
| P2 | `CogVideoXPipeline` | `zai-org/CogVideoX-2b` |
| P2 | `video.diffusion_dit_flow_generation` | `Wan-AI/Wan2.2-I2V-A14B` |
| P2 | `video.diffusion_dit_flow_generation` | `Wan-AI/Wan2.2-T2V-A14B` |
| P2 | `video.diffusion_dit_flow_generation` | `hpcai-tech/Open-Sora-v2` |
| P2 | `CogVideoXPipeline` | `THUDM/CogVideoX-5b` |
| P2 | `CogVideoXPipeline` | `zai-org/CogVideoX-5b` |
| P2 | `CogVideoXImageToVideoPipeline` | `THUDM/CogVideoX-5b-I2V` |
| P2 | `HunyuanVideoTransformer3DModel` | `Skywork/SkyReels-V1-Hunyuan-T2V` |
| P2 | `HunyuanVideo_1_5_Pipeline` | `tencent/HunyuanVideo-1.5` |
| P2 | `video.diffusion_dit_flow_generation` | `tencent/HunyuanVideo-I2V` |
| P2 | `stdit3` | `hpcai-tech/OpenSora-STDiT-v3` |
| P2 | `motif` | `Motif-Technologies/Motif-3-Beta` |
| P2 | `AllegroPipeline` | `rhymes-ai/Allegro` |
| P2 | `video.diffusion_dit_flow_generation` | `nvidia/DreamDojo` |
| P2 | `StepVideoPipeline` | `stepfun-ai/stepvideo-t2v` |
| P2 | `t2v` | `Skywork/SkyReels-V2-DF-14B-540P` |
| P2 | `video.diffusion_dit_flow_generation` | `nvidia/Cosmos-1.0-Diffusion-7B-Text2World` |
| P2 | `video.diffusion_dit_flow_generation` | `LanguageBind/Open-Sora-Plan-v1.3.0` |
| P2 | `video.diffusion_dit_flow_generation` | `sand-ai/MAGI-1` |
| P2 | `video.diffusion_dit_flow_generation` | `stabilityai/sv3d` |
| P2 | `video.diffusion_dit_flow_generation` | `tencent/MimicMotion` |

#### `video.diffusion_unet_temporal` — Spatio-Temporal Motion U-Net (SVD / AnimateDiff / I2VGenXL) (12 HF repos, 5 arch keys)

- **Priority:** `P2` | **Status:** `supported` | **Paradigm:** `generative.diffusion_score` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** CLIP Image / Text Conditioning & Motion Bucket -> Diffusion Timestep Schedule MLP -> Factorized Spatial 2D + 1D Motion U-Net Down -> Skip-Connected 3D U-Net Up + Denoising Loop -> Video / Image KL-VAE Decoder
- **Shared Architecture Keys:** `I2VGenXLPipeline`, `MotionAdapter`, `StableVideoDiffusionPipeline`, `TextToVideoSDPipeline`, `video.diffusion_unet_temporal`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `StableVideoDiffusionPipeline` | `stabilityai/stable-video-diffusion-img2vid-xt` |
| P2 | `video.diffusion_unet_temporal` | `ByteDance/AnimateDiff-Lightning` |
| P2 | `StableVideoDiffusionPipeline` | `stabilityai/stable-video-diffusion-img2vid` |
| P2 | `MotionAdapter` | `guoyww/animatediff-motion-adapter-v1-5-2` |
| P2 | `video.diffusion_unet_temporal` | `KwaiVGI/LivePortrait` |
| P2 | `video.diffusion_unet_temporal` | `fudan-generative-ai/hallo` |
| P2 | `TextToVideoSDPipeline` | `damo-vilab/text-to-video-ms-1.7b` |
| P2 | `TextToVideoSDPipeline` | `cerspense/zeroscope_v2_576w` |
| P2 | `I2VGenXLPipeline` | `ali-vilab/i2vgen-xl` |
| P2 | `video.diffusion_unet_temporal` | `BadToBest/EchoMimic` |
| P2 | `video.diffusion_unet_temporal` | `fudan-generative-ai/hallo2` |
| P2 | `video.diffusion_unet_temporal` | `TMElyralab/MuseTalk` |

#### `video.streaming_memory` — Streaming Video Memory Attention (SAM 2 Video / Cutie / XMem) (4 HF repos, 2 arch keys)

- **Priority:** `P3` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.instance_segmentation`
- **Common Subfamily Pipeline:** Streaming Frame Visual Encoder -> Memory Cross-Attention Against Rolling Frame Bank -> Prompted Two-Way Mask Prediction Decoder -> Memory Encoder & Rolling FIFO Ring Update
- **Shared Architecture Keys:** `sam2_video`, `sam3_video`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `sam3_video` | `facebook/sam3` |
| P1 | `sam2_video` | `facebook/sam2.1-hiera-large` |
| P2 | `sam2_video` | `facebook/sam2.1-hiera-base-plus` |
| P3 | `sam2_video` | `facebook/sam2-hiera-large` |

#### `video.factorized_spatiotemporal_transformer` — Divided Space-Time Video Transformer (TimeSformer) (1 HF repos, 1 arch keys)

- **Priority:** `P3` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.sequence_classification, head.embedding_pooling`
- **Common Subfamily Pipeline:** Frame Patchify + Spatial & Temporal Pos Embed -> Divided Temporal Self-Attention (Same Coordinate Across T) -> Divided Spatial Self-Attention + FFN Stack -> [CLS] Video Summary & Action Classification Head
- **Shared Architecture Keys:** `timesformer`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P3 | `timesformer` | `facebook/timesformer-base-finetuned-k400` |

#### `video.joint_spatiotemporal_transformer` — Joint Spatiotemporal Tubelet Transformer (ViViT / VideoPrism / XCLIP) (1 HF repos, 1 arch keys)

- **Priority:** `P3` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.sequence_classification, head.embedding_pooling`
- **Common Subfamily Pipeline:** 3D Spatio-Temporal Tubelet Conv3D Stem -> Joint 3D Spatio-Temporal Multi-Head Attention Stack -> Attentive / Mean Spatio-Temporal Token Pooler -> Action / Contrastive Video-Text Align Head
- **Shared Architecture Keys:** `video.joint_spatiotemporal_transformer`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P3 | `video.joint_spatiotemporal_transformer` | `OpenGVLab/InternVideo2-Stage2_1B-224p-f4` |

#### `video.masked_video_pretraining` — Masked Tube Video Pretraining (VideoMAE / VideoMAE-v2 / MaskFeat) (1 HF repos, 1 arch keys)

- **Priority:** `P3` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** 3D Tube Masking Stem (Keep ~10% Unmasked) -> Asymmetric Deep 3D ViT Visible Encoder -> Shallow Masked Tube Reconstruction Decoder -> RGB Cube / Motion Pixel Regression Head
- **Shared Architecture Keys:** `videomae`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P3 | `videomae` | `MCG-NJU/videomae-base` |

### Family: 3D Geometry, Reconstruction & Generation (`spatial_3d`)

#### `spatial_3d.3d_shape_generation` — Structured 3D Asset Diffusion & Reconstruction (TRELLIS / TripoSR / Shap-E) (25 HF repos, 9 arch keys)

- **Priority:** `P5` | **Status:** `supported` | **Paradigm:** `generative.flow_matching, generative.diffusion_score` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Single-Image DINOv2 / Text Conditioning Encoder -> Rectified-Flow / Diffusion Denoising Step Schedule -> Two-Stage Sparse Structure -> SLat Flow-DiT Generator (TRELLIS) -> Multi-Format Sparse 3D Decoder (Mesh / 3D Gaussians / Radiance)
- **Shared Architecture Keys:** `DetailGen3DPipeline`, `MVDiffusionImagePipeline`, `ShapEPipeline`, `StableUnCLIPImg2ImgPipeline`, `TripoSGPipeline`, `Zero123Pipeline`, `Zero123PlusPipeline`, `shape_opt`, `spatial_3d.3d_shape_generation`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `spatial_3d.3d_shape_generation` | `microsoft/TRELLIS.2-4B` |
| P0 | `spatial_3d.3d_shape_generation` | `microsoft/TRELLIS-image-large` |
| P0 | `spatial_3d.3d_shape_generation` | `stabilityai/stable-fast-3d` |
| P1 | `spatial_3d.3d_shape_generation` | `TencentARC/InstantMesh` |
| P1 | `spatial_3d.3d_shape_generation` | `stabilityai/TripoSR` |
| P1 | `spatial_3d.3d_shape_generation` | `tencent/Hunyuan3D-2` |
| P1 | `spatial_3d.3d_shape_generation` | `yyfz233/Pi3` |
| P1 | `spatial_3d.3d_shape_generation` | `tencent/Hunyuan3D-2.1` |
| P2 | `spatial_3d.3d_shape_generation` | `tencent/Hunyuan3D-2mini` |
| P3 | `spatial_3d.3d_shape_generation` | `apple/Sharp` |
| P3 | `spatial_3d.3d_shape_generation` | `Stable-X/trellis-normal-v0-1` |
| P3 | `TripoSGPipeline` | `VAST-AI/TripoSG` |
| P3 | `Zero123PlusPipeline` | `sudo-ai/zero123plus-v1.2` |
| P4 | `ShapEPipeline` | `openai/shap-e` |
| P4 | `spatial_3d.3d_shape_generation` | `stabilityai/stable-point-aware-3d` |
| P4 | `spatial_3d.3d_shape_generation` | `tencent/HY-World-2.0` |
| P4 | `shape_opt` | `Yiwen-ntu/MeshAnythingV2` |
| P4 | `MVDiffusionImagePipeline` | `flamehaze1115/wonder3d-v1.0` |
| P4 | `Zero123Pipeline` | `ashawkey/zero123-xl-diffusers` |
| P4 | `spatial_3d.3d_shape_generation` | `tencent/Hunyuan3D-1` |
| P5 | `DetailGen3DPipeline` | `VAST-AI/DetailGen3D` |
| P5 | `StableUnCLIPImg2ImgPipeline` | `pengHTYX/MacLab-Era3D-512-6view` |
| P5 | `spatial_3d.3d_shape_generation` | `stabilityai/stable-zero123` |
| P5 | `spatial_3d.3d_shape_generation` | `stepfun-ai/Step1X-3D` |
| P5 | `spatial_3d.3d_shape_generation` | `Zhengyi/CRM` |

#### `spatial_3d.multiview_reconstruction` — Feed-Forward Multi-View 3D Reconstruction (DUSt3R / MASt3R / VGGT) (6 HF repos, 1 arch keys)

- **Priority:** `P5` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.depth_normal`
- **Common Subfamily Pipeline:** Multi-View Shared ViT Geometric Patch Encoder (CroCo / DINO) -> Cross-View Alternating Frame & Global Epipolar Attention (DUSt3R / VGGT) -> Canonical World Pointmap & Camera Pose Metric Estimator -> Dense Pointmaps (XYZ + Confidence) & 3D Mesh/Pose Output
- **Shared Architecture Keys:** `spatial_3d.multiview_reconstruction`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `spatial_3d.multiview_reconstruction` | `facebook/VGGT-1B` |
| P2 | `spatial_3d.multiview_reconstruction` | `facebook/map-anything-apache` |
| P2 | `spatial_3d.multiview_reconstruction` | `naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric` |
| P2 | `spatial_3d.multiview_reconstruction` | `facebook/map-anything` |
| P3 | `spatial_3d.multiview_reconstruction` | `naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt` |
| P5 | `spatial_3d.multiview_reconstruction` | `Ruicheng/moge-2-vitl` |

#### `spatial_3d.gaussian_splatting` — Explicit Anisotropic 3D Gaussian Splatting (3DGS) (1 HF repos, 1 arch keys)

- **Priority:** `P5` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.depth_normal`
- **Common Subfamily Pipeline:** Anisotropic 3D Gaussian Primitive Cloud (XYZ, Cov, Opacity, SH) -> EWA Jacobian 3D -> 2D Screen Covariance Projection & Tile Cull -> Per-Tile Radix Depth Sort & Parallel Visibility Dispatch -> Tile-Based Differentiable Alpha-Blending Pixel Rasterizer
- **Shared Architecture Keys:** `spatial_3d.gaussian_splatting`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P5 | `spatial_3d.gaussian_splatting` | `ashawkey/LGM` |

### Family: Biology, Protein & Omics (`bio_omics`)

#### `bio_omics.protein_language_model` — Evolutionary Protein Sequence & Multi-Track LM (ESM-2 / ESM-C / ESM3 / ProGen2) (17 HF repos, 6 arch keys)

- **Priority:** `P5` | **Status:** `supported` | **Paradigm:** `generative.autoregressive, generative.discrete_diffusion` | **Task Heads:** `head.molecular_coordinates, head.sequence_classification`
- **Common Subfamily Pipeline:** Amino-Acid Token Vocabulary & Structural / ESM RoPE Stem -> Bidirectional Evolutionary Protein Transformer (ESM-2 / ESM-C) -> Symmetric Attention Contact-Map & Epistatic Context Bridge -> Masked Amino-Acid Logits, Variant Fitness & Function Readout Head
- **Shared Architecture Keys:** `BertForMaskedLM`, `EsmForMaskedLM`, `bio_omics.protein_language_model`, `esm`, `molformer`, `progen`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `esm` | `facebook/esm2_t33_650M_UR50D` |
| P1 | `esm` | `facebook/esm2_t6_8M_UR50D` |
| P1 | `esm` | `facebook/esm2_t12_35M_UR50D` |
| P1 | `esm` | `biohub/esmfold_v1` |
| P1 | `esm` | `facebook/esmfold_v1` |
| P2 | `BertForMaskedLM` | `Rostlab/prot_bert` |
| P2 | `molformer` | `ibm-research/MoLFormer-XL-both-10pct` |
| P2 | `molformer` | `ibm/MoLFormer-XL-both-10pct` |
| P2 | `esm` | `facebook/esm2_t36_3B_UR50D` |
| P3 | `esm` | `facebook/esm1v_t33_650M_UR90S_1` |
| P3 | `EsmForMaskedLM` | `InstaDeepAI/nucleotide-transformer-v2-500m-multi-species` |
| P4 | `bio_omics.protein_language_model` | `EvolutionaryScale/esmc-300m-2024-12` |
| P4 | `bio_omics.protein_language_model` | `biohub/esm3-sm-open-v1` |
| P4 | `bio_omics.protein_language_model` | `EvolutionaryScale/esm3-sm-open-v1` |
| P4 | `esm` | `facebook/esm2_t48_15B_UR50D` |
| P4 | `bio_omics.protein_language_model` | `EvolutionaryScale/esmc-600m-2024-12` |
| P4 | `progen` | `hugohrban/progen2-large` |

#### `bio_omics.dna_genomic_language_model` — Long-Context & RC-Equivariant DNA Foundation LM (Evo 2 / HyenaDNA / DNABERT-2 / Caduceus) (6 HF repos, 3 arch keys)

- **Priority:** `P5` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `head.sequence_classification, head.token_classification`
- **Common Subfamily Pipeline:** Single-Nucleotide (A,C,G,T,N) / K-Mer / Genomic BPE Tokenizer -> Implicit Long-Convolution StripedHyena / Mamba Genomic Operators -> Sparse Global Rotary Attention Interleaved Anchors -> Base-Resolution Nucleotide Generation, Variant & Chromatin Head
- **Shared Architecture Keys:** `bio_omics.dna_genomic_language_model`, `enformer`, `hyenadna`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P2 | `bio_omics.dna_genomic_language_model` | `zhihan1996/DNABERT-2-117M` |
| P2 | `bio_omics.dna_genomic_language_model` | `arcinstitute/evo2_40b` |
| P3 | `enformer` | `EleutherAI/enformer-official-rough` |
| P4 | `hyenadna` | `LongSafari/hyenadna-large-1m-seqlen-hf` |
| P4 | `bio_omics.dna_genomic_language_model` | `arcinstitute/evo2_7b` |
| P4 | `hyenadna` | `LongSafari/hyenadna-medium-160k-seqlen-hf` |

#### `bio_omics.protein_structure_prediction` — Pairformer & SE(3) All-Atom Protein Folding (AlphaFold2/3 / ESMFold2 / Boltz-1) (3 HF repos, 1 arch keys)

- **Priority:** `P5` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.molecular_coordinates`
- **Common Subfamily Pipeline:** Single Sequence / MSA Representation + Pairwise Residue Matrix Init -> Pairformer / Evoformer Triangle Multiplicative Update & Triangle Attention -> SE(3) Invariant Point Attention (IPA) or All-Atom Diffusion Frame Module -> All-Atom 3D Coordinates, pLDDT Local Confidence & PAE Matrix Head
- **Shared Architecture Keys:** `bio_omics.protein_structure_prediction`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P5 | `bio_omics.protein_structure_prediction` | `boltz-community/boltz-1` |
| P5 | `bio_omics.protein_structure_prediction` | `boltz-community/boltz-2` |
| P5 | `bio_omics.protein_structure_prediction` | `chaidiscovery/chai-1` |

### Family: Time-Series Forecasting & Anomaly Detection (`time_series`)

#### `time_series.encoder_forecaster` — Time-Series Patch Encoder Forecaster (Chronos-2 / Moirai) (4 HF repos, 1 arch keys)

- **Priority:** `P1` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.forecast_distribution`
- **Common Subfamily Pipeline:** Historical Time Series Context -> Time + Variate Attention Stack -> Quantile Patch Output Head
- **Shared Architecture Keys:** `t5`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `t5` | `autogluon/chronos-2` |
| P0 | `t5` | `amazon/chronos-2` |
| P0 | `t5` | `amazon/chronos-bolt-small` |
| P1 | `t5` | `amazon/chronos-bolt-base` |

#### `time_series.seq2seq_forecaster` — Foundation Patched Seq2Seq / Decoder Forecaster (TimesFM / Lag-Llama / TTM) (11 HF repos, 3 arch keys)

- **Priority:** `P4` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `head.forecast_distribution, head.forecast_point`
- **Common Subfamily Pipeline:** Instance RevIN Normalization & Causal Patch Embedding -> Autoregressive Patched Decoder Stack (TimesFM / Lag-Llama) -> Optional Cross-Horizon / Exogenous Feature Refinement -> Multi-Horizon & Quantile Reverse-RevIN Output Head
- **Shared Architecture Keys:** `time_series.seq2seq_forecaster`, `timesfm`, `tinytimemixer`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P0 | `timesfm` | `google/timesfm-2.5-200m-pytorch` |
| P2 | `tinytimemixer` | `ibm-granite/granite-timeseries-ttm-r2` |
| P2 | `time_series.seq2seq_forecaster` | `AutonLab/MOMENT-1-large` |
| P2 | `time_series.seq2seq_forecaster` | `Salesforce/moirai-1.1-R-small` |
| P2 | `time_series.seq2seq_forecaster` | `Datadog/Toto-Open-Base-1.0` |
| P3 | `timesfm` | `google/timesfm-2.0-500m-pytorch` |
| P3 | `time_series.seq2seq_forecaster` | `Salesforce/moirai-1.0-R-base` |
| P3 | `time_series.seq2seq_forecaster` | `Salesforce/moirai-1.1-R-large` |
| P4 | `time_series.seq2seq_forecaster` | `Salesforce/moirai-1.0-R-large` |
| P4 | `time_series.seq2seq_forecaster` | `google/timesfm-1.0-200m` |
| P4 | `time_series.seq2seq_forecaster` | `time-series-foundation-models/Lag-Llama` |

#### `time_series.patch_transformer_forecaster` — Channel-Independent Patch Transformer (PatchTST) (1 HF repos, 1 arch keys)

- **Priority:** `P4` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.forecast_point, head.forecast_distribution`
- **Common Subfamily Pipeline:** Channel-Independent RevIN & Overlapping Patch Tokenizer -> Local Intra-Patch Temporal Feature Stem -> Shared Bidirectional PatchTST Transformer Encoder -> Flattened Horizon Linear / Student-t Prediction Head
- **Shared Architecture Keys:** `patchtst`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P4 | `patchtst` | `ibm-granite/granite-timeseries-patchtst` |

### Family: Robotics, VLA & Control Policies (`robotics_control`)

#### `robotics_control.vla_robotics` — Tokenized Vision-Language-Action Backbone (OpenVLA / RT-2 / Octo / SmolVLA) (10 HF repos, 4 arch keys)

- **Priority:** `P5` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `head.action_sequence`
- **Common Subfamily Pipeline:** Multi-Camera Wrist + Third-Person ViT Stem & Projector -> Natural-Language Instruction + Proprioceptive Joint State Stem -> Pretrained Vision-Language Causal Backbone Stack (OpenVLA) -> Discretized 256-Bin 7-DoF Robot Action Detokenizer Head
- **Shared Architecture Keys:** `gr00t_n1`, `gr00t_n1_5`, `openvla`, `robotics_control.vla_robotics`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P2 | `robotics_control.vla_robotics` | `lerobot/smolvla_base` |
| P2 | `openvla` | `openvla/openvla-7b` |
| P2 | `robotics_control.vla_robotics` | `lerobot/pi05_libero_finetuned_v044` |
| P3 | `robotics_control.vla_robotics` | `lerobot/act_aloha_sim_transfer_cube_human` |
| P4 | `gr00t_n1_5` | `nvidia/GR00T-N1.5-3B` |
| P4 | `robotics_control.vla_robotics` | `SteelmanLabs/Dexter-1-0.8B` |
| P4 | `gr00t_n1` | `nvidia/GR00T-N1-2B` |
| P4 | `robotics_control.vla_robotics` | `rail-berkeley/octo-base-1.5` |
| P5 | `robotics_control.vla_robotics` | `lerobot/pi0` |
| P5 | `robotics_control.vla_robotics` | `physical-intelligence/fast` |

#### `robotics_control.offline_rl_policy` — Return-Conditioned Trajectory Transformer & Offline RL (Decision Transformer / IQL) (1 HF repos, 1 arch keys)

- **Priority:** `P5` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `head.action_sequence, head.reward_value`
- **Common Subfamily Pipeline:** Return-to-Go (RTG), Observation State & Action Triplet Interleave -> Causal GPT-Style Return-Conditioned Trajectory Transformer (DT) -> Optional Prompt-Trajectory Cross-Attention / In-Context Task Spec -> Autoregressive Action Prediction Head (Conditioned on Target RTG)
- **Shared Architecture Keys:** `decision_transformer`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P4 | `decision_transformer` | `edbeeching/decision-transformer-gym-hopper-medium` |

### Family: Medical Imaging & Clinical AI (`medical`)

#### `medical.whole_slide_pathology` — Gigapixel Whole-Slide MIL Transformer (Prov-GigaPath / HIPT / UNI) (4 HF repos, 1 arch keys)

- **Priority:** `P6` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.sequence_classification, head.survival_hazard`
- **Common Subfamily Pipeline:** Gigapixel Tile Grid Slicing (256x256 @ 20x) + Frozen Patch ViT -> Slide-Level LongNet / Spatial Slide Transformer (Prov-GigaPath / CHIEF) -> Gated Multiple Instance Learning (ABMIL) Evidence Attention Pool -> Whole-Slide Cancer Grading, Mutation Status & Biomarker Head
- **Shared Architecture Keys:** `medical.whole_slide_pathology`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `medical.whole_slide_pathology` | `MahmoodLab/CONCH` |
| P2 | `medical.whole_slide_pathology` | `MahmoodLab/UNI` |
| P2 | `medical.whole_slide_pathology` | `paige-ai/Virchow2` |
| P5 | `medical.whole_slide_pathology` | `dptech/Uni-Mol-Models` |

#### `medical.medical_segmentation` — Volumetric Skip U-Net & 3D SwinUNETR Segmentation (nnU-Net / SwinUNETR / UNETR) (3 HF repos, 1 arch keys)

- **Priority:** `P6` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.semantic_segmentation`
- **Common Subfamily Pipeline:** Anisotropic Self-Configuring Medical Spacing Stem (nnU-Net) -> Multi-Scale 3D U-Net / SwinUNETR Hierarchical Encoder Pyramid -> Deeply Supervised Multi-Resolution 3D Skip Localization Decoder -> Multi-Organ Voxelwise Dice + Cross-Entropy Mask Head
- **Shared Architecture Keys:** `medical.medical_segmentation`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P3 | `medical.medical_segmentation` | `microsoft/BiomedParse` |
| P5 | `medical.medical_segmentation` | `MONAI/maisi_ct_generative` |
| P5 | `medical.medical_segmentation` | `MONAI/vista3d` |

#### `medical.radiology_vision_language` — Biomedical Contrastive & Radiology Report VLM (MedCLIP / BioViL / CheXagent) (2 HF repos, 2 arch keys)

- **Priority:** `P6` | **Status:** `supported` | **Paradigm:** `generative.autoregressive` | **Task Heads:** `head.embedding_pooling`
- **Common Subfamily Pipeline:** Medical Vision Tower (BiomedCLIP / CheXagent ViT) + Proj -> Clinical Indication, Prior Study & Terminology Prompt Stem -> Cross-Modal Grounded Radiology Transformer / Causal Decoder -> Grounded Findings / Structured Report & Contrastive Retrieval Head
- **Shared Architecture Keys:** `chexagent`, `medical.radiology_vision_language`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P4 | `chexagent` | `StanfordAIMI/CheXagent-8b` |
| P5 | `medical.radiology_vision_language` | `lion-ai/MedImageInsights` |

### Family: Scientific ML & Physics Surrogates (`science_physics`)

#### `science_physics.graph_neural_operator` — Irregular Mesh Graph Integral Operator (MeshGraphNets / GNO / Geo-FNO) (3 HF repos, 1 arch keys)

- **Priority:** `P5` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Irregular Mesh Graph + World Proximity Edge Builder (MeshGraphNets) -> K-Step Multi-Edge Integral Kernel Processor (Edge + Node MPNN) -> Momentum, Boundary & Stress Field Consistency Block -> Next-Step Velocity / Acceleration / Stress Delta Integrator Head
- **Shared Architecture Keys:** `science_physics.graph_neural_operator`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P5 | `science_physics.graph_neural_operator` | `facebook/UMA` |
| P5 | `science_physics.graph_neural_operator` | `facebook/OMol25` |
| P5 | `science_physics.graph_neural_operator` | `microsoft/mattergen` |

#### `science_physics.weather_climate_model` — Icosahedral Mesh Weather & Climate Model (GraphCast / WeatherNext2 / Pangu / Aurora) (2 HF repos, 1 arch keys)

- **Priority:** `P5` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.forecast_distribution, head.forecast_point`
- **Common Subfamily Pipeline:** Lat-Lon Pressure-Level Weather Grid -> Icosahedral Mesh Encoder -> Multi-Mesh Hierarchical Earth Processor / 3D Earth Swin Stack -> Spherical Harmonic & Energy-Consistent Time Integration Step -> Mesh-to-Grid Autoregressive State Rollout Head
- **Shared Architecture Keys:** `science_physics.weather_climate_model`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P5 | `science_physics.weather_climate_model` | `microsoft/aurora` |
| P5 | `science_physics.weather_climate_model` | `tungnd/climax` |

### Family: Geospatial & Earth Observation (`geospatial`)

#### `geospatial.geospatial_foundation_model` — Unified Earth Coordinate + Wavelength + Time Foundation (Prithvi-EO-2 / Clay) (5 HF repos, 2 arch keys)

- **Priority:** `P6` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.semantic_segmentation, head.embedding_pooling`
- **Common Subfamily Pipeline:** Dynamic-GSD Multi-Sensor Input Stem (Scale-MAE / Clay / DOFA) -> Scale-Consistent Earth Observation MAE / JEPA ViT Stack -> Optional Multi-Resolution Reconstruction / UPerNet Dense Adapter -> Global Vector Embeddings, Segmentation & Earth Analytics Head
- **Shared Architecture Keys:** `geospatial.geospatial_foundation_model`, `geovit+dofa`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P3 | `geospatial.geospatial_foundation_model` | `ibm-esa-geospatial/TerraMind-1.0-base` |
| P3 | `geospatial.geospatial_foundation_model` | `ibm-nasa-geospatial/Prithvi-EO-2.0-300M` |
| P3 | `geospatial.geospatial_foundation_model` | `ibm-nasa-geospatial/Prithvi-EO-2.0-600M` |
| P4 | `geospatial.geospatial_foundation_model` | `ibm-nasa-geospatial/Prithvi-EO-1.0-100M` |
| P5 | `geovit+dofa` | `made-with-clay/Clay` |

### Family: World Models & Interactive Simulators (`world_models`)

#### `world_models.joint_embedding_predictive` — Joint-Embedding Predictive World Model (I-JEPA / V-JEPA / V-JEPA 2) (2 HF repos, 2 arch keys)

- **Priority:** `P5` | **Status:** `supported` | **Paradigm:** `generative.latent_world_model` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** Unmasked Visible Patch Context ViT Encoder (I-JEPA / V-JEPA) -> Stop-Gradient Momentum EMA Target Encoder Branch (Zero Collapse) -> Conditioned Mask-Query Predictor Transformer in Abstract Latent Space -> L1/Smooth-L1 Latent Representation Regression & Rollout Loss Head
- **Shared Architecture Keys:** `ijepa`, `vjepa2`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P1 | `vjepa2` | `facebook/vjepa2-vitl-fpc64-256` |
| P3 | `ijepa` | `facebook/ijepa_vith14_1k` |

#### `world_models.video_diffusion_dynamics` — Action-Conditioned Frame Diffusion Simulator (DIAMOND / GameNGen) (1 HF repos, 1 arch keys)

- **Priority:** `P5` | **Status:** `supported` | **Paradigm:** `generative.diffusion_score, generative.latent_world_model` | **Task Heads:** `backbone`
- **Common Subfamily Pipeline:** History Observation Frames + Control Action / Timestep Pack (DIAMOND) -> EDM Preconditioned Diffusion Sigma & Action AdaGN Modulation -> Action-Conditioned Diffusion UNet (Fast 3-Step Sampling World Engine) -> Synthesized Next Interactive Environment Frame & RL Horizon Head
- **Shared Architecture Keys:** `world_models.video_diffusion_dynamics`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P5 | `world_models.video_diffusion_dynamics` | `Etched/oasis-500m` |

### Family: Tabular Deep Learning & Foundation Models (`tabular`)

#### `tabular.row_column_pfn` — In-Context Prior-Fitted Tabular Network (TabPFN / TabPFN-v2 / TabICL) (3 HF repos, 2 arch keys)

- **Priority:** `P4` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.sequence_classification`
- **Common Subfamily Pipeline:** In-Context Train Support Set (X_tr, y_tr) + Query Table Row Stem -> Row-Wise Within-Row Feature Attention Layer (Column Mixing) -> Asymmetric Support -> Query Cross-Row In-Context Attention (TabPFN) -> Zero-Shot Posterior Predictive Distribution (PPD) Classifier Head
- **Shared Architecture Keys:** `tabfm`, `tabular.row_column_pfn`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P2 | `tabular.row_column_pfn` | `Prior-Labs/TabPFN-v2-reg` |
| P2 | `tabular.row_column_pfn` | `Prior-Labs/TabPFN-v2-clf` |
| P3 | `tabfm` | `google/tabfm-1.0.0-pytorch` |

### Family: Physiological Signals & BCI (ECG / EEG / EMG) (`biosignal`)

#### `biosignal.ecg_encoder` — 12-Lead Cardiac ECG Masked/ResNet Encoder (ECG-FM) (1 HF repos, 1 arch keys)

- **Priority:** `P6` | **Status:** `supported` | **Paradigm:** `general` | **Task Heads:** `head.sequence_classification, head.anomaly_score`
- **Common Subfamily Pipeline:** 12-Lead Cardiac Filterbank & Morphological Conv1d Tokenizer (P-QRS-T) -> 1D Residual Dilated Beat-Morphology Feature Pyramid -> Rhythm & Beat-Interval Cardiac Transformer Encoder -> Multi-Label Arrhythmia, STEMI & Ejection-Fraction Clinical Head
- **Shared Architecture Keys:** `biosignal.ecg_encoder`

| Priority | Arch Key | Verified HF Repo ID |
| --- | --- | --- |
| P5 | `biosignal.ecg_encoder` | `wanglab/ecg-fm` |

### Family: Graph & Geometric Relational Networks (`graph`)

No user-list Hugging Face repos mapped into this family yet; flagship synthetic presets cover its subfamilies in the 268-subfamily test suite.

### Family: Recommendation & Ranking Systems (`recommendation`)

No user-list Hugging Face repos mapped into this family yet; flagship synthetic presets cover its subfamilies in the 268-subfamily test suite.

### Family: Classical ML & Probabilistic Graphical Models (`classical_ml`)

No user-list Hugging Face repos mapped into this family yet; flagship synthetic presets cover its subfamilies in the 268-subfamily test suite.

