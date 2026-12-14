import type { ProjectorSpec } from '../spec'
import type { ArchFamilyPlugin } from './types'

export const gemmaFamily: ArchFamilyPlugin = {
  id: 'gemma',
  modelTypes: ['gemma2', 'gemma3', 'gemma3_text', 'gemma3n', 'gemma3n_text', 'gemma4_unified'],
  applyTextOverrides({ mt, cfg, layers }) {
    const isGemma2Sliding = mt === 'gemma2' && cfg.sliding_window != null
    return {
      normMode: 'sandwich',
      ...(isGemma2Sliding && layers
        ? {
            slidingPattern: '1 local : 1 global',
            layerTypes: Array.from({ length: layers }, (_, i) =>
              i % 2 === 0 ? 'sliding_attention' : 'full_attention'
            ),
          }
        : {}),
      ...(mt.startsWith('gemma3n')
        ? { diffNote: 'Gemma 3n Per-Layer Embeddings (PLE) + MatFormer Elastic Feed-Forward' }
        : mt.startsWith('gemma4')
          ? { diffNote: 'Gemma 4 Unified Multimodal + Hybrid Local/Global Attention' }
          : {}),
    }
  },
  applyVisionOverrides() {
    return { hasClsToken: false }
  },
  buildProjector({ mt, rawCfg, vision, textSpec, estimateParams }) {
    if (mt !== 'gemma3') return null
    const tokensPerImage = rawCfg.mm_tokens_per_image ?? 256
    const mergeSize =
      vision.num_patches != null && tokensPerImage > 0
        ? Math.max(1, Math.round(Math.sqrt(vision.num_patches / tokensPerImage)))
        : 4
    const spec: ProjectorSpec = {
      kind: 'gemma3_avg_pool_proj',
      in_dim: vision.hidden_size,
      hidden_dim: null,
      out_dim: textSpec.hidden_size,
      spatial_merge_size: mergeSize,
      downsample_ratio: null,
      vision_feature_layer: null,
      vision_feature_select_strategy: null,
      tokens_per_image: tokensPerImage,
      activation: null,
      has_norm: true,
      estimated_params: 0,
    }
    spec.estimated_params = estimateParams(spec, vision.hidden_size)
    return spec
  },
  buildFusion(rawCfg) {
    const mt = String(rawCfg.model_type || '').toLowerCase()
    if (mt !== 'gemma3') return null
    return {
      strategy: 'token_concat',
      cross_attention_layers: [],
      image_token_bidirectional: true,
      mrope_section: null,
      image_token_index: rawCfg.image_token_index ?? rawCfg.image_token_id ?? null,
    }
  },
}
