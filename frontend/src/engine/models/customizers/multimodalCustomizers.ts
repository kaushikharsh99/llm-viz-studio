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
