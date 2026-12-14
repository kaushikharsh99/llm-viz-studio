/**
 * Custom per-architecture specifications for Video, World Models, and Spatial 3D architectures.
 */
import type { CustomArchitectureSpec } from './types'

type PartialCustom = Omit<CustomArchitectureSpec, 'archKey' | 'family' | 'isCustomCurated'>

const RAW_VIDEO_3D_SPECS: Record<string, PartialCustom> = {
  WanPipeline: {
    displayName: 'Wan2.1 / Wan2.2 3D Causal VAE + Spatiotemporal Flow DiT',
    paperOrFamily: 'Alibaba Tongyi Wan Team (Wan2.1 / Wan2.2)',
    architectureSummary: 'Compresses video 4x8x8 via a 3D causal spatio-temporal VAE and denoises latent tubelets using 3D Axial RoPE DiT blocks conditioned by umT5 text embeddings.',
    distinctiveMechanisms: ['3D Causal Spatio-Temporal VAE (no future bleed)', '3D Axial RoPE across [T, H, W]', 'High-noise + Low-noise MoE DiT stages (Wan2.2)'],
  },
  ti2v: {
    displayName: 'Wan2.2-TI2V Unified Text+Image-to-Video 5B DiT',
    paperOrFamily: 'Alibaba Tongyi Wan Team (Wan2.2 TI2V-5B)',
    architectureSummary: 'High-compression 16x16x4 3D causal VAE feeds a unified 30-layer spatiotemporal DiT supporting both Text-to-Video and Image-to-Video in one 5B checkpoint.',
    distinctiveMechanisms: ['16x16x4 ultra-compact causal video VAE', 'Channel-concatenated keyframe conditioning', 'Flow matching continuous velocity field'],
  },
  CogVideoXPipeline: {
    displayName: 'CogVideoX 3D Adaptive-LN Expert Transformer',
    paperOrFamily: 'Zhipu AI (CogVideoX-2B / 5B)',
    architectureSummary: 'Concatenates T5 text embeddings directly with 3D spatiotemporal video patch tokens using Expert Adaptive LayerNorm (Modulation) inside every 3D-RoPE layer.',
    distinctiveMechanisms: ['Expert AdaLN modality-specific norm scales', '3D full spatiotemporal self-attention', '3D causal temporal compression VAE'],
  },
  HunyuanVideoPipeline: {
    displayName: 'HunyuanVideo 13B Dual+Single Stream MLLM-Conditioned DiT',
    paperOrFamily: 'Tencent (HunyuanVideo / FramePack)',
    architectureSummary: 'Replaces CLIP/T5 with a Multimodal LLM text encoder guiding 20 dual-stream + 40 single-stream 3D-RoPE rectified-flow blocks over causal 3D VAE latents.',
    distinctiveMechanisms: ['MLLM Llama text+instruction conditioning', 'Dual-Stream -> Single-Stream 3D Flow DiT', 'Causal 3D VAE with spatial-temporal tiling'],
  },
  LTXPipeline: {
    displayName: 'LTX-Video / LTX-2 Audio-Video Latent DiT',
    paperOrFamily: 'Lightricks (LTX-Video / LTX-2)',
    architectureSummary: 'Pushes VAE compression directly into pixel-space decoding (Video-VAE performs denoising+upsampling jointly) for faster-than-real-time spatiotemporal generation.',
    distinctiveMechanisms: ['High-ratio spatio-temporal 32x32x8 VAE', 'Transformer directly in deep patchified latent', 'Joint audio-video DiT (LTX-2)'],
  },
  vjepa2: {
    displayName: 'V-JEPA 2 Self-Supervised Spatiotemporal World Predictor',
    paperOrFamily: 'Meta FAIR (V-JEPA / V-JEPA 2)',
    architectureSummary: 'Predicts masked future spatiotemporal representations directly in abstract EMA-target latent space instead of reconstructing pixels, with action-conditioned planning heads.',
    distinctiveMechanisms: ['Latent-space masked tubelet prediction (no pixels)', 'Stop-gradient EMA target encoder', 'Action-conditioned rollout predictor'],
  },
  trellis: {
    displayName: 'TRELLIS Structured Latent (SLAT) 3D Generator',
    paperOrFamily: 'Microsoft Research (TRELLIS / TRELLIS.2)',
    architectureSummary: 'Decodes images/prompts into sparse active 3D voxel coordinates populated with local structured latents (SLAT), decoding flexibly to 3DGS, Radiance Fields, or PBR meshes.',
    distinctiveMechanisms: ['Two-stage Sparse Structure -> SLAT Flow DiT', '3D Rectified Flow over sparse octree voxels', 'Multi-format decoders (Mesh / 3DGS / NeRF)'],
  },
  Zero123PlusPipeline: {
    displayName: 'Zero123++ / Wonder3D Consistent Multi-View Diffusion',
    paperOrFamily: 'SudoAI / Wonder3D / Step1X-3D',
    architectureSummary: 'Tiles 6 canonical azimuth/elevation views into a unified latent canvas with Reference Self-Attention so views cross-attend geometry consistently prior to 3D reconstruction.',
    distinctiveMechanisms: ['Scaled-dot Reference Attention across views', '3x2 multi-view synchronized grid denoising', 'Normal + RGB joint multi-view prediction'],
  },
}

export function resolveVideoAnd3dCustomizer(
  archKey: string,
  family: 'video' | 'world_models' | 'spatial_3d',
  subfamilyId: string
): CustomArchitectureSpec | null {
  const low = archKey.toLowerCase()
  for (const [k, v] of Object.entries(RAW_VIDEO_3D_SPECS)) {
    if (k.toLowerCase() === low) {
      return { archKey, family, isCustomCurated: true, ...v }
    }
  }
  if (family === 'spatial_3d' || /dust3r|mast3r|vggt|pi3|triposr|hunyuan3d|mesh/i.test(low)) {
    return {
      archKey,
      displayName: `${archKey.replace(/Pipeline$/, '')} 3D Geometric Reconstruction / Generation`,
      family: 'spatial_3d',
      paperOrFamily: `${subfamilyId} 3D representation`,
      architectureSummary: 'Synthesizes explicit 3D pointmaps, orthogonal triplanes, Gaussian splats, or watertight meshes via multi-view cross-attention or sparse voxel flow.',
      distinctiveMechanisms: ['Multi-view epipolar / alternating frame attention', 'Triplane / SLAT / Pointmap 3D latent decoding', 'Differentiable mesh or Gaussian rasterization'],
      isCustomCurated: true,
    }
  }
  if (family === 'world_models' || /oasis|jePA/i.test(low)) {
    return {
      archKey,
      displayName: `${archKey} Interactive Action-Conditioned World Model`,
      family: 'world_models',
      paperOrFamily: `${subfamilyId} Simulator`,
      architectureSummary: 'Rolls out coherent interactive state transitions conditioned on keyboard/action/trajectory controls via causal spatiotemporal diffusion or JEPA latent dynamics.',
      distinctiveMechanisms: ['Action-conditioned causal transition dynamics', 'Temporal latent memory horizon', 'Closed-loop rollout stability'],
      isCustomCurated: true,
    }
  }
  return {
    archKey,
    displayName: `${archKey.replace(/Pipeline$/, '')} Spatiotemporal Video Architecture`,
    family,
    paperOrFamily: `${subfamilyId} Video Backbone`,
    architectureSummary: 'Processes temporal frame sequences via 3D tubelet embeddings, causal video VAEs, and 3D rotary spatiotemporal attention.',
    distinctiveMechanisms: ['3D Causal VAE temporal compression', '3D Axial RoPE / Divided space-time attention', `Subfamily topology: ${subfamilyId}`],
    isCustomCurated: true,
  }
}
