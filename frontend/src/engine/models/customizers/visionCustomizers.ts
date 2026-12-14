/**
 * Custom per-architecture specifications for Computer Vision encoders, segmenters, detectors,
 * CNNs, and Rectified-Flow / U-Net image diffusion models.
 */
import type { CustomArchitectureSpec } from './types'

type PartialCustom = Omit<CustomArchitectureSpec, 'archKey' | 'family' | 'isCustomCurated'>

const RAW_VISION_SPECS: Record<string, PartialCustom> = {
  vit: {
    displayName: 'ViT Isotropic Patch Vision Transformer',
    paperOrFamily: 'Dosovitskiy et al. (ViT-Base / Large / EVA02)',
    architectureSummary: 'Splits RGB images into non-overlapping Conv2d patches, prepends a learnable [CLS] token + absolute position embeddings, and applies bidirectional Pre-LN attention.',
    distinctiveMechanisms: ['Conv2d stride-P patch embedding', 'Learnable [CLS] global classification token', 'Uniform bidirectional self-attention'],
  },
  dinov2: {
    displayName: 'DINOv2 Self-Distilled Foundation ViT (+ Registers)',
    paperOrFamily: 'Meta AI (DINOv2 / DINOv2-Registers)',
    architectureSummary: 'Trained purely via self-supervised teacher-student distillation (iBOT + DINO) with optional learnable register tokens to absorb background norm artifacts.',
    distinctiveMechanisms: ['4 register tokens absorbing outlier norms', 'LayerScale residual scaling scalars (gamma)', 'Self-distilled dense spatial correspondences'],
  },
  swin: {
    displayName: 'Swin Shifted-Window Hierarchical ViT',
    paperOrFamily: 'Microsoft Research (Swin / SwinV2)',
    architectureSummary: 'Builds a 4-stage spatial pyramid (H/4 -> H/32) alternating regular and shifted M x M local windows with Patch Merging between stages.',
    distinctiveMechanisms: ['O(N) shifted local window attention', '2x2 Patch Merging multi-scale hierarchy', 'Relative position bias table'],
  },
  sam2: {
    displayName: 'SAM 2 Streaming Memory Mask Transformer',
    paperOrFamily: 'Meta AI (Segment Anything 2 / Hiera)',
    architectureSummary: 'Pairs a hierarchical Hiera FPN backbone with two-way prompt cross-attention and a causal memory bank attending across video frames.',
    distinctiveMechanisms: ['Hiera hierarchical multi-scale backbone', 'Two-way point/box/mask prompt cross-attention', 'Streaming memory bank for video tracking'],
  },
  FluxPipeline: {
    displayName: 'FLUX.1 12B Hybrid Dual/Single-Stream MMDiT',
    paperOrFamily: 'Black Forest Labs (FLUX.1-dev / schnell)',
    architectureSummary: 'Processes latent patches and T5/CLIP text tokens through 19 dual-stream MMDiT blocks (separate weights, joint attention) followed by 38 single-stream parallel blocks using 3D RoPE and rectified flow matching.',
    distinctiveMechanisms: ['19 Dual-Stream + 38 Single-Stream DiT stack', 'Dual CLIP-L + T5-XXL + timestep AdaLN', '16-channel Flux KL-VAE + Rectified Flow'],
    stageDeltas: {
      dit_flow_core: { badge: '19x MMDiT + 38x Single', callout: 'Dual-stream blocks isolate visual/text QKV before 38 unified single-stream layers' },
    },
  },
  Flux2Pipeline: {
    displayName: 'FLUX.2 Next-Gen High-Res Rectified-Flow MMDiT',
    paperOrFamily: 'Black Forest Labs (FLUX.2-dev / Klein)',
    architectureSummary: 'Next-generation FLUX rectified-flow transformer upgrading latent representation depth, multi-reference spatial conditioning, and fast step-distilled sampling.',
    distinctiveMechanisms: ['High-capacity MMDiT rectified flow', 'Multi-reference spatial Kontext conditioning', 'Deep spatial latent autoencoder'],
  },
  StableDiffusionXLPipeline: {
    displayName: 'SDXL 2.6B Cascaded Dual-Text-Encoder Latent U-Net',
    paperOrFamily: 'Stability AI (Stable Diffusion XL 1.0)',
    architectureSummary: 'Conditions an asymmetric 3-stage Latent U-Net (heavy transformer blocks at lower H/16 & H/32 scales) with pooled OpenCLIP-bigG + CLIP-L plus micro-conditioning size/crop vectors.',
    distinctiveMechanisms: ['Dual OpenCLIP-bigG + CLIP-L conditioning', 'Asymmetric transformer-heavy mid U-Net stages', 'Micro-conditioning Fourier resolution embeds'],
  },
  StableDiffusion3Pipeline: {
    displayName: 'SD3 / SD3.5 Triple-Text-Encoder MMDiT Flow',
    paperOrFamily: 'Stability AI (SD3 Medium / SD3.5 Large)',
    architectureSummary: 'Uses 3 frozen text encoders (CLIP-L, OpenCLIP-G, T5-XXL) and dual-stream MMDiT blocks with QK-Norm and 16-channel rectified-flow VAE.',
    distinctiveMechanisms: ['Triple text encoders -> joint 4096-d conditioning', 'Per-stream QK-Norm inside MMDiT', 'Logit-normal rectified flow ODE sampling'],
  },
  SanaPipeline: {
    displayName: 'SANA O(N) Linear-Attention DiT + F32 DC-AE',
    paperOrFamily: 'NVIDIA / MIT (SANA-1.6B / SANA-1.5)',
    architectureSummary: 'Replaces quadratic softmax attention with ReLU Linear Attention and pairs with a 32x Deep-Compression Autoencoder (DC-AE) + Gemma-2 text encoder for 4K real-time synthesis.',
    distinctiveMechanisms: ['32x spatial DC-AE compression (32x fewer tokens)', 'O(N) Linear Attention (no softmax matrix)', 'Mix-FFN with 3x3 depthwise convolution'],
  },
  QwenImagePipeline: {
    displayName: 'Qwen-Image Native Text-Rendering MMDiT',
    paperOrFamily: 'Alibaba Qwen Team (Qwen-Image / 2512)',
    architectureSummary: 'Leverages a Qwen2.5-VL multimodal encoder to feed bilingual semantic+typography representations into a 60-block dual-stream MMDiT with MSRoPE.',
    distinctiveMechanisms: ['Qwen2.5-VL semantic text/image conditioning', '60-layer MMDiT with multimodal RoPE (MSRoPE)', 'High-fidelity bilingual glyph rendering'],
  },
  ZImagePipeline: {
    displayName: 'Z-Image-Turbo Single-Stream Scalable Flow DiT',
    paperOrFamily: 'Tongyi-MAI (Z-Image-Turbo)',
    architectureSummary: 'Adopts a streamlined single-stream Scalable Diffusion Transformer (S3-DiT) unifying Qwen3 text tokens and VAE image latents in one 3D-RoPE backbone distilled to 8 NFEs.',
    distinctiveMechanisms: ['Unified Single-Stream S3-DiT backbone', 'Qwen3-4B text conditioning', 'Decoupled-DMD 8-step turbo distillation'],
  },
  omnigen: {
    displayName: 'OmniGen Unified Multimodal Phi-3 Diffusion Transformer',
    paperOrFamily: 'VectorSpaceLab (OmniGen-v1)',
    architectureSummary: 'Eliminates separate CLIP/T5 encoders and ControlNet adapters by unifying noisy VAE image patches and text tokens inside a single Phi-3 Transformer under rectified flow matching.',
    distinctiveMechanisms: ['Single unified Transformer (no separate text encoder / ControlNet)', 'Joint bidirectional image + causal text attention mask', 'Continuous latent flow matching + SDXL-VAE'],
  },
  NomicVisionModel: {
    displayName: 'Nomic Embed Vision Shared-Latent ViT',
    paperOrFamily: 'Nomic AI (nomic-embed-vision-v1.5)',
    architectureSummary: '224px Conv2d patch ViT aligned directly into the nomic-embed-text-v1.5 semantic vector space with SwiGLU MLPs and rotary spatial encodings.',
    distinctiveMechanisms: ['Shared multimodal embedding alignment with nomic-embed-text', 'SwiGLU FFN + Rotary 2D vision attention', 'L2-normalized [CLS] / dense spatial pooling'],
  },
}

export function resolveVisionCustomizer(
  archKey: string,
  subfamilyId: string
): CustomArchitectureSpec | null {
  const low = archKey.toLowerCase()
  for (const [k, v] of Object.entries(RAW_VISION_SPECS)) {
    if (k.toLowerCase() === low) {
      return { archKey, family: 'vision', isCustomCurated: true, ...v }
    }
  }
  if (/yolo/i.test(low)) {
    return {
      archKey,
      displayName: `YOLO Real-Time One-Stage Detector (${archKey})`,
      family: 'vision',
      paperOrFamily: 'Ultralytics Real-Time CSP / PANet Detector',
      architectureSummary: 'Combines CSPDarknet/C2f/C3k2 backbone with a PAN-FPN multi-scale neck and anchor-free decoupled classification+box DFL heads.',
      distinctiveMechanisms: ['Multi-scale P3/P4/P5 PANet feature pyramid', 'Decoupled box regression (DFL) + classification heads', 'NMS-free / one-shot spatial inference'],
      isCustomCurated: true,
    }
  }
  if (/flux|sd3|qwenimage|zimage|auraflow|chroma|hidream|lumina|pixart|hunyuandit|kandinsky/i.test(low)) {
    return {
      archKey,
      displayName: `${archKey.replace(/Pipeline$/, '')} Diffusion / Flow Generator`,
      family: 'vision',
      paperOrFamily: `${archKey} Visual Generation`,
      architectureSummary: 'Synthesizes high-resolution imagery via iterative flow-matching / denoising trajectories in compressed VAE latent space conditioned by frozen language encoders.',
      distinctiveMechanisms: ['Text encoder + timestep AdaLN-Zero conditioning', 'Iterative latent DiT / U-Net denoiser stack', 'Continuous spatial KL-VAE pixel decoder'],
      isCustomCurated: true,
    }
  }
  return {
    archKey,
    displayName: `${archKey} Vision Architecture`,
    family: 'vision',
    paperOrFamily: `${subfamilyId} vision backbone`,
    architectureSummary: 'Extracts hierarchical spatial representations or dense pixel masks from RGB tensors using multi-stage attention or depthwise convolution.',
    distinctiveMechanisms: ['Multi-scale spatial feature extraction', 'Domain-tailored vision stem & task head', `Subfamily topology: ${subfamilyId}`],
    isCustomCurated: true,
  }
}
