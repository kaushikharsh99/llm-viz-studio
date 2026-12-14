/**
 * Custom per-architecture specifications for Multimodal, VLM, Any-to-Any & Audio-Language architectures.
 */
import type { CustomArchitectureSpec } from './types'

type PartialCustom = Omit<CustomArchitectureSpec, 'archKey' | 'family' | 'isCustomCurated'>

const RAW_MM_SPECS: Record<string, PartialCustom> = {
  qwen2_5_vl: {
    displayName: 'Qwen2.5-VL Dynamic Windowed ViT + Spatial Merger VLM',
    paperOrFamily: 'Alibaba Qwen Team (Qwen2.5-VL)',
    architectureSummary: 'Pairs a Conv3d native-dynamic vision transformer alternating local windowed attention and full global blocks with a 2x2 Spatial Merger into an M-RoPE Qwen2.5 decoder.',
    distinctiveMechanisms: ['Windowed + Periodic Full ViT attention', '2x2 Spatial Merger (4x visual token compression)', '3D Multimodal RoPE (M-RoPE: T/H/W)'],
  },
  qwen3_vl: {
    displayName: 'Qwen3-VL DeepStack Spatial-Merger VLM',
    paperOrFamily: 'Alibaba Qwen Team (Qwen3-VL)',
    architectureSummary: 'Fuses multi-level intermediate DeepStack vision features alongside a 2x2 Spatial Merger into QK-Norm Qwen3 attention with interleaved M-RoPE.',
    distinctiveMechanisms: ['DeepStack multi-layer vision feature injection', '2x2 Spatial Merger MLP', 'QK-Norm LLM + M-RoPE'],
  },
  qwen3_vl_moe: {
    displayName: 'Qwen3-VL-MoE Sparse Vision-Language MoE',
    paperOrFamily: 'Alibaba Qwen Team (Qwen3-VL-30B-A3B / 235B-A22B)',
    architectureSummary: 'Combines Conv3d Vision Transformer + 2x2 Spatial Merger with a 128-expert Top-K MoE Qwen3 language backbone.',
    distinctiveMechanisms: ['Conv3d patchify + 2x2 Spatial Merger', '128-expert Top-K MoE backbone', '3D M-RoPE multimodal attention'],
  },
  gemma3: {
    displayName: 'Gemma 3 SigLIP AvgPool Prefix-Bidirectional VLM',
    paperOrFamily: 'Google DeepMind (Gemma 3 Multimodal 4B / 12B / 27B)',
    architectureSummary: 'Pools SigLIP patch tokens via AvgPool2d into 256 embeddings and concatenates them into a 4-norm sandwich Gemma 3 decoder using bidirectional prefix masks on images.',
    distinctiveMechanisms: ['SigLIP ViT + AvgPool2d -> 256 visual tokens', 'Bidirectional mask across image span', '5 local : 1 global QK-Norm attention'],
  },
  gemma4_unified: {
    displayName: 'Gemma 4 Native Any-to-Any Unified Multimodal',
    paperOrFamily: 'Google DeepMind (Gemma 4 12B / 27B / 31B)',
    architectureSummary: 'Unifies vision, audio, and long-context text inside one shared hybrid local/global decoder with per-modality soft embeddings and MatFormer scaling.',
    distinctiveMechanisms: ['Unified text + vision + audio early fusion', 'Hybrid sliding + global attention with PLE', 'Bi-directional media token spans'],
  },
  mllama: {
    displayName: 'Llama-3.2-Vision Cross-Attention Adapter VLM',
    paperOrFamily: 'Meta AI (Llama-3.2-11B / 90B Vision)',
    architectureSummary: 'Keeps text self-attention weights frozen/intact and injects vision features from a tiled global+local ViT via tanh-gated Cross-Attention layers.',
    distinctiveMechanisms: ['Gated Cross-Attention layers (xattn gate scalars)', 'Aspect-ratio 4-tile + global ViT encoder', 'Pure text path when image absent'],
  },
  mistral3: {
    displayName: 'Mistral 3 / Pixtral Patch-Merger VLM',
    paperOrFamily: 'Mistral AI (Mistral-Small-3.1 / Pixtral)',
    architectureSummary: 'Feeds a 2D-RoPE SwiGLU Pixtral vision encoder through a 2x2 patch-merging projection directly into Mistral GQA blocks.',
    distinctiveMechanisms: ['2D-RoPE non-square aspect Pixtral ViT', '2x2 spatial patch merger + RMSNorm', 'High-throughput Mistral GQA text decoder'],
  },
  llava: {
    displayName: 'LLaVA CLIP/SigLIP + MLP2x Token-Concat VLM',
    paperOrFamily: 'Haotian Liu et al. (LLaVA-1.5 / 1.6)',
    architectureSummary: 'Maps frozen CLIP ViT patch embeddings through a 2-layer GELU MLP connector and prepends image tokens directly before text tokens.',
    distinctiveMechanisms: ['CLIP ViT-L/14 penultimate grid features', '2-layer GELU linear connector', 'Unified causal token concatenation'],
  },
  internvl_chat: {
    displayName: 'InternVL 2.5 / 3 Pixel-Unshuffle Dynamic-Tile VLM',
    paperOrFamily: 'OpenGVLab (InternVL2.5 / InternVL3)',
    architectureSummary: 'Applies 2x2 pixel-unshuffle (4x token downsampling) over dynamic aspect-ratio InternViT tiles and aligns via a normalized 2-layer MLP into Qwen2/InternLM.',
    distinctiveMechanisms: ['Dynamic tiling + Pixel-Unshuffle 4x downsampling', 'InternViT LayerScale + QK-Norm tower', 'High-res OCR & chart fidelity'],
  },
  qwen2_5_omni: {
    displayName: 'Qwen2.5-Omni / Qwen3-Omni Thinker-Talker',
    paperOrFamily: 'Alibaba Qwen Team (Qwen2.5-Omni / Qwen3-Omni)',
    architectureSummary: 'Separates reasoning into a multimodal Thinker LLM and streaming speech synthesis into a Talker + BigVGAN/codec audio head using TMRoPE time-aligned rotary embeddings.',
    distinctiveMechanisms: ['Dual Thinker (text/reasoning) + Talker (speech)', 'TMRoPE time-aligned audio/video/text rotary', 'Streaming codec + block-wise vocoder'],
  },
  phi4mm: {
    displayName: 'Phi-4-Multimodal Unified Vision-Audio-Text LoRA Router',
    paperOrFamily: 'Microsoft Research (Phi-4-Multimodal-Instruct)',
    architectureSummary: 'Routes SigLIP vision and Conformer speech encoders through modality-specific LoRA adapters inside one unified 5.6B Phi-4 backbone.',
    distinctiveMechanisms: ['Shared Phi-4 backbone + modality LoRAs', 'SigLIP dynamic crop ViT + Conformer ASR encoder', 'Zero-interference multi-task switching'],
  },
  bagel: {
    displayName: 'BAGEL Mixture-of-Transformers (MoT) Unified Multimodal',
    paperOrFamily: 'ByteDance-Seed (BAGEL-7B-MoT)',
    architectureSummary: 'Dedicated dual parameter sets (Understanding vs Generation Transformer experts) communicate in shared attention to do both VLM reasoning and rectified-flow image synthesis.',
    distinctiveMechanisms: ['Mixture-of-Transformers (MoT) dual experts', 'Unified causal understanding + flow generation', 'VAE + ViT dual visual encoders'],
  },
  multi_modality: {
    displayName: 'DeepSeek Janus-Pro Decoupled Visual Pathways',
    paperOrFamily: 'DeepSeek-AI (Janus-Pro-7B)',
    architectureSummary: 'Decouples visual encoding into a SigLIP tower for understanding and a VQGAN codebook tokenizer for autoregressive image generation inside a unified LLM.',
    distinctiveMechanisms: ['Separate SigLIP (understand) + VQ codebook (generate)', 'Unified autoregressive transformer trunk', 'Zero task-conflict representation'],
  },
  clip: {
    displayName: 'CLIP Dual-Encoder Contrastive Alignment',
    paperOrFamily: 'OpenAI / MetaCLIP / LAION CLIP',
    architectureSummary: 'Trains paired image ViT and causal text Transformer encoders jointly via symmetric InfoNCE contrastive loss over cosine-normalized projections.',
    distinctiveMechanisms: ['Dual symmetric Vision + Text towers', 'Learnable temperature-scaled InfoNCE alignment', '[CLS] linear projection head'],
  },
  siglip: {
    displayName: 'SigLIP Sigmoid-Loss MAP-Pool Vision-Language Encoder',
    paperOrFamily: 'Google Research (SigLIP / SigLIP2)',
    architectureSummary: 'Replaces global softmax contrastive loss with pairwise Sigmoid binary loss and swaps [CLS] tokens for Multihead Attention Pooling (MAP).',
    distinctiveMechanisms: ['Pairwise Sigmoid contrastive objective', 'No [CLS] token — uses Attention Pooling (MAP)', 'Batch-size resilient zero-shot alignment'],
  },
  colpali: {
    displayName: 'ColPali / ColQwen2 Late-Interaction Visual Retriever',
    paperOrFamily: 'ViDoRe / Illuin (ColPali / ColQwen2)',
    architectureSummary: 'Projects every image patch token from PaliGemma/Qwen2-VL to a compact 128-dim multi-vector representation scored at retrieval via late MaxSim.',
    distinctiveMechanisms: ['OCR-free raw page image patch indexing', 'Per-patch 128-dim multi-vector embeddings', 'ColBERT MaxSim late interaction scoring'],
  },
  qwen4_moe: {
    displayName: 'Qwen 4 Unified Native VLM + Hybrid Gated DeltaNet MoE',
    paperOrFamily: 'Alibaba Qwen Team (Qwen4-35B-A3B)',
    architectureSummary: 'Unifies a 2x2 spatial-merger ViT vision encoder with a 3:1 Gated DeltaNet + periodic full GQA hybrid decoder carrying 256 routed + 1 shared MoE experts and hyper-connection residual streams.',
    distinctiveMechanisms: ['3:1 Gated DeltaNet O(1) linear recurrence + GQA', 'Top-8 of 256 routed + 1 shared MoE FFN', 'Conv3d patchify + 2x2 Spatial Merger vision tower'],
  },
  qwen4_exp: {
    displayName: 'Qwen 3.8-Flash Hybrid DeltaNet Experimental VLM',
    paperOrFamily: 'Alibaba Qwen Team (Qwen3.8-Flash-Next)',
    architectureSummary: 'Pairs dynamic-resolution vision patching and spatial merging with high-efficiency Gated DeltaNet linear recurrence interleaved with periodic GQA layers.',
    distinctiveMechanisms: ['Gated DeltaNet + periodic GQA recall', 'M-RoPE multimodal positional rotation', 'Spatial Merger vision-language connector'],
  },
  qwen3_5: {
    displayName: 'Qwen 3.5 / 3.6 / 3.8 Native Multimodal DeltaNet Hybrid',
    paperOrFamily: 'Alibaba Qwen Team (Qwen3.5 / Qwen3.6 / Qwen3.8)',
    architectureSummary: 'Combines Conv3d spatial-merged native vision encoding with an interleaved 3:1 Gated DeltaNet + GQA causal backbone and shared M-RoPE coordinates.',
    distinctiveMechanisms: ['3:1 Gated DeltaNet + GQA hybrid stack', '2x2 Spatial Merger visual token compression', 'M-RoPE unified text+image+video positioning'],
  },
  qwen3_5_moe: {
    displayName: 'Qwen 3.5 / 3.6 MoE Native Multimodal DeltaNet Architecture',
    paperOrFamily: 'Alibaba Qwen Team (Qwen3.5-397B-A17B / Qwen3.6-35B-A3B)',
    architectureSummary: 'Scales unified vision-language modeling with Conv3d+2x2 Spatial Merger vision encoding, Gated DeltaNet hybrid layers, and ultra-sparse routed + shared MoE experts.',
    distinctiveMechanisms: ['Ultra-sparse routed + shared MoE FFN', 'Gated DeltaNet linear recurrence + GQA', 'Native Conv3d Vision Transformer + M-RoPE'],
  },
  deepseek_v41: {
    displayName: 'DeepSeek-V4.1 Multimodal MLA + DSA + MoE',
    paperOrFamily: 'DeepSeek-AI (DeepSeek-V4.1-Flash)',
    architectureSummary: 'Pairs visual token ingestion with compressed Multi-Head Latent Attention (MLA), DeepSeek Sparse Indexer Attention (DSA), and fine-grained shared+routed MoE.',
    distinctiveMechanisms: ['KV-compressed Multi-Head Latent Attention (MLA)', 'DeepSeek Sparse Indexer (DSA) top-k recall', 'Vision tower + FP8 quantized routed MoE'],
  },
  kimi_k3: {
    displayName: 'Kimi-K3 / K3.1 MoonViT + MLA Multimodal MoE',
    paperOrFamily: 'Moonshot AI (Kimi-K3 / K3.1-Pro)',
    architectureSummary: 'Connects a native-resolution MoonViT spatial encoder into an MLA-compressed DeepSeek-lineage MoE decoder engineered for trillion-scale multimodal agentic reasoning.',
    distinctiveMechanisms: ['MoonViT 2D-RoPE patch encoder + MLP merger', 'Low-rank MLA latent KV compression', 'Fine-grained sparse routed + shared MoE'],
  },
  kimi_k31: {
    displayName: 'Kimi-K3.1 Pro Multimodal MLA MoE',
    paperOrFamily: 'Moonshot AI (Kimi-K3.1-Pro)',
    architectureSummary: 'Upgrades Kimi-K3 with deeper MoonViT visual grounding, compressed MLA attention, and scaled sparse MoE expert routing.',
    distinctiveMechanisms: ['MoonViT spatial vision encoder + merger', 'Compressed MLA KV-cache attention', 'Sparse routed + shared MoE FFN'],
  },
  mistral_large4: {
    displayName: 'Mistral Large 4 1T-A52B Multimodal MoE',
    paperOrFamily: 'Mistral AI (Mistral-Large-4-1T-A52B)',
    architectureSummary: 'Routes a native Pixtral vision encoder + spatial patch merger into a 1T-class sparse Mixture-of-Experts Mistral decoder activation-budgeted at 52B active parameters.',
    distinctiveMechanisms: ['Pixtral 2D-RoPE vision tower + patch merger', 'Sparse routed + shared MoE (52B active)', 'GQA/MLA long-context Mistral decoder'],
  },
  hy_v4_flash: {
    displayName: 'Hunyuan V4 Flash Multimodal Cross-Layer MoE',
    paperOrFamily: 'Tencent Hunyuan (Hy4-flash)',
    architectureSummary: 'Couples vision token projection with Hunyuan Cross-Layer Attention KV sharing and high-sparsity routed + shared MoE layers.',
    distinctiveMechanisms: ['Cross-Layer Attention (CLA) KV sharing', 'Fine-grained sparse MoE FFN', 'Native vision-language token fusion'],
  },
  muse_glimmer: {
    displayName: 'Muse-Glimmer-30B Multimodal MoE',
    paperOrFamily: 'Meta-Models (Muse-Glimmer-30B)',
    architectureSummary: 'Integrates visual token embeddings into a 30B sparse routed Mixture-of-Experts decoder with QK-Norm attention.',
    distinctiveMechanisms: ['Multimodal vision-to-LM projection', 'Sparse top-K routed MoE experts', 'QK-Norm Pre-RMSNorm decoder blocks'],
  },
  pro_v: {
    displayName: 'LongCat-2.5 Multimodal Shortcut MoE',
    paperOrFamily: 'Meituan LongCat (LongCat-2.5)',
    architectureSummary: 'Pairs dynamic-tile vision encoding with zero-compute skip/shortcut routed MoE blocks for high-throughput multimodal generation.',
    distinctiveMechanisms: ['Dynamic-tile vision projector', 'Shortcut / zero-compute expert routing', 'Pre-RMSNorm GQA backbone'],
  },
  inkling2: {
    displayName: 'Inkling-2 Hybrid Linear-Attention Multimodal Model',
    paperOrFamily: 'Thinking Machines (Inkling-2-Small)',
    architectureSummary: 'Blends visual prefix encoding with hybrid linear recurrence and sparse/gated attention layers for sub-quadratic long-context reasoning.',
    distinctiveMechanisms: ['Hybrid linear + softmax attention interleaving', 'Multimodal vision prefix projection', 'Pre-RMSNorm gated FFN stack'],
  },
  inkling2_loop: {
    displayName: 'Inkling-2 Looped Recurrent-Depth Multimodal Model',
    paperOrFamily: 'Thinking Machines (Inkling-2-Mini)',
    architectureSummary: 'Uses weight-tied looped recurrent middle Transformer blocks over fused vision+text representations to scale test-time latent compute depth.',
    distinctiveMechanisms: ['Weight-tied recurrent depth looping (n_recurrent_loops)', 'Vision + text unified token sequence', 'Compact footprint with deep iterative refinement'],
  },
}

export function resolveMultimodalCustomizer(
  archKey: string,
  subfamilyId: string
): CustomArchitectureSpec | null {
  const low = archKey.toLowerCase()
  const exact = RAW_MM_SPECS[low]
  if (exact) {
    return {
      archKey,
      family: 'multimodal',
      isCustomCurated: true,
      ...exact,
    }
  }
  if (/qwen.*omni|minicpmo|personaplex/i.test(low)) {
    return {
      archKey,
      displayName: `End-to-End Omni Multimodal (${archKey})`,
      family: 'multimodal',
      paperOrFamily: `${archKey} Omni Thinker-Talker`,
      architectureSummary: 'Streams synchronized vision, audio, and text tokens into a unified reasoning trunk coupled with low-latency neural speech synthesis.',
      distinctiveMechanisms: ['Multimodal continuous + discrete codec tokens', 'Real-time streaming voice synthesis', 'Cross-modal temporal synchronization'],
      isCustomCurated: true,
    }
  }
  if (/ultravox|audio|whisper|qwen2_audio|voxtral/i.test(low)) {
    return {
      archKey,
      displayName: `Audio-Language Adapter Transformer (${archKey})`,
      family: 'multimodal',
      paperOrFamily: `${archKey} Audio-Text Model`,
      architectureSummary: 'Connects a Whisper/Conformer acoustic encoder via temporal downsampling adapter directly into an instruction-tuned LLM decoder.',
      distinctiveMechanisms: ['Continuous acoustic frame encoder', 'Temporal stride audio-to-LLM projector', 'End-to-end audio+text instruction reasoning'],
      isCustomCurated: true,
    }
  }
  return {
    archKey,
    displayName: `${archKey} Multimodal Architecture`,
    family: 'multimodal',
    paperOrFamily: `${subfamilyId} curated multimodal architecture`,
    architectureSummary: 'Projects heterogeneous visual, spatial, or acoustic inputs through an alignment connector into a unified multimodal backbone.',
    distinctiveMechanisms: ['Dedicated modality encoder tower(s)', 'Cross-modal feature projection / attention', `Subfamily topology: ${subfamilyId}`],
    isCustomCurated: true,
  }
}
