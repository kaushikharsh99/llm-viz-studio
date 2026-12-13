import type { ArchSpec, DeltaSpec, NgramTable, ProjectorSpec } from '../spec'
import type { ArchFamilyPlugin } from './types'

export const QWEN_HYBRID_TYPES = new Set([
  'qwen3_5',
  'qwen3_5_moe',
  'qwen4_moe',
  'qwen3_5_vision',
  'qwen3_5_moe_vision',
  'qwen4_moe_vision',
])

export const QWEN_VL_MODEL_TYPES = new Set([
  'qwen2_vl',
  'qwen2_5_vl',
  'qwen3_vl',
  'qwen3_vl_vision',
  'qwen3_vl_moe',
  'qwen3_vl_moe_vision',
  ...QWEN_HYBRID_TYPES,
])

const QWEN2_BIAS_TYPES = new Set([
  'qwen2',
  'qwen2_5',
  'qwen2.5',
  'qwen2_moe',
  'qwen2_vl',
  'qwen2_5_vl',
])

export function parseQwenTables(cfg: Record<string, any>): NgramTable[] {
  const {
    ple_layer_ids: ids,
    ngram_size: order,
    heads_per_ngram: headsPerOrder,
    ngram_vocab_size_base: base,
    make_ngram_vocab_size_divisible_by: pad,
    ple_embed_dim: dim,
    split_ngram_parts: shards = 1,
    ple_conv_kernel_size: kernel,
  } = cfg
  if (
    !Array.isArray(ids) ||
    !ids.length ||
    ids.length > 256 ||
    !ids.every(id => Number.isInteger(id) && id > 0 && id <= cfg.num_hidden_layers) ||
    ![order, headsPerOrder, base, pad, dim, shards, kernel].every(
      n => Number.isInteger(n) && n > 0 && n <= 2 ** 31
    )
  ) {
    return []
  }
  const heads = (order - 1) * headsPerOrder
  if (!heads || heads * ids.length > 1024 || dim % heads) return []
  function prime(n: number) {
    if (n < 2 || n % 2 === 0) return n === 2
    for (let i = 3; i * i <= n; i += 2) if (n % i === 0) return false
    return true
  }
  let bucket = base - 1
  return ids.map(id => {
    let total = 0
    for (let i = 0; i < heads; i++) {
      do {
        bucket++
      } while (!prime(bucket))
      total += bucket
    }
    return {
      layer: id - 1,
      order,
      headsPerOrder,
      rows: Math.ceil(total / pad) * pad,
      width: dim / heads,
      shards,
      kernel,
    }
  })
}

export function completeTable(table: NgramTable, weights: { name: string; is_verified_shape?: boolean; shape?: number[] | null }[]): boolean {
  if (weights.length !== table.shards) return false
  const ids = new Set<number>()
  for (const t of weights) {
    const match = /shard_(\d+)\.weight$/.exec(t.name)
    if (
      !match ||
      Number(match[1]) >= table.shards ||
      !t.is_verified_shape ||
      t.shape?.length !== 2 ||
      t.shape[0] !== table.rows / table.shards ||
      t.shape[1] !== table.width
    ) {
      return false
    }
    ids.add(Number(match[1]))
  }
  return ids.size === table.shards
}

export function tableAt(spec: ArchSpec, layer: number): NgramTable | undefined {
  return spec.delta?.tables.find(t => t.layer === layer)
}

export function parseQwenDelta(cfg: Record<string, any>, modelType: string): DeltaSpec | null {
  if (!/^qwen(?:4_moe|3_5(?:_moe)?)(?:_text)?$/.test(modelType)) return null
  const {
    linear_num_key_heads: keyHeads,
    linear_num_value_heads: valueHeads,
    linear_key_head_dim: keyDim,
    linear_value_head_dim: valueDim,
    linear_conv_kernel_dim: kernel,
  } = cfg
  if (![keyHeads, valueHeads, keyDim, valueDim, kernel].every(x => Number.isInteger(x) && x > 0)) return null
  return {
    keyHeads,
    valueHeads,
    keyDim,
    valueDim,
    kernel,
    streams: cfg.hc_count ?? null,
    indexBudget: cfg.indexer_budget ?? null,
    tables: parseQwenTables(cfg),
  }
}

export function deltaAt(spec: ArchSpec, layer: number): DeltaSpec | null {
  return spec.layer_types?.[layer] === 'linear_attention' ? spec.delta ?? null : null
}

export function deltaParams(d: DeltaSpec, h: number): number {
  const v = d.valueHeads * d.valueDim
  const qkv = 2 * d.keyHeads * d.keyDim + v
  return h * (qkv + 2 * v + 2 * d.valueHeads) + d.kernel * qkv + 2 * d.valueHeads + d.valueDim
}

export const qwenFamily: ArchFamilyPlugin = {
  id: 'qwen',
  modelTypes: [
    'qwen2',
    'qwen2_5',
    'qwen2.5',
    'qwen2_moe',
    'qwen3',
    'qwen3_moe',
    'qwen3_next',
    ...QWEN_VL_MODEL_TYPES,
    'qwen4_moe_text',
    'qwen3_5_text',
    'qwen3_5_moe_text',
    'qwen3_vl_text',
    'qwen3_vl_moe_text',
  ],
  applyTextOverrides({ mt, outerMt, cfg }) {
    const qwenAttnBias = QWEN2_BIAS_TYPES.has(mt) || QWEN2_BIAS_TYPES.has(outerMt)
    const delta = parseQwenDelta(cfg, mt)
    const ov: Record<string, any> = {}
    if (qwenAttnBias) {
      ov.attentionBiasDefault = true
      ov.oProjBiasDefault = false
    }
    if (delta) {
      ov.delta = delta
    }
    return ov
  },
  matchesVision: vmt => QWEN_VL_MODEL_TYPES.has(vmt),
  applyVisionOverrides({ vmt, vcfg }) {
    const act = vcfg.hidden_act ?? vcfg.hidden_activation ?? 'gelu'
    return {
      temporalPatchSize: vcfg.temporal_patch_size ?? 2,
      hasClsToken: false,
      positional: 'rope_2d',
      mlpType: vcfg.use_swiglu_ffn === true || (vmt !== 'qwen2_vl' && act === 'silu') ? 'swiglu' : 'mlp',
      normType: !QWEN_HYBRID_TYPES.has(vmt) ? 'rmsnorm' : undefined,
      qkvFused: true,
      attentionBiasDefault: true,
    }
  },
  buildProjector({ mt, vcfg, vision, textSpec, estimateParams }) {
    if (!QWEN_VL_MODEL_TYPES.has(mt)) return null
    const mergeSize = vcfg.spatial_merge_size ?? 2
    const inDim = vision.hidden_size * mergeSize * mergeSize
    const projOut = vcfg.out_hidden_size ?? textSpec.hidden_size
    const spec: ProjectorSpec = {
      kind: 'qwen_spatial_merger',
      in_dim: inDim,
      hidden_dim: inDim,
      out_dim: projOut,
      spatial_merge_size: mergeSize,
      downsample_ratio: null,
      vision_feature_layer: null,
      vision_feature_select_strategy: null,
      tokens_per_image: vision.num_patches != null ? Math.floor(vision.num_patches / (mergeSize * mergeSize)) : null,
      activation: 'gelu',
      has_norm: true,
      estimated_params: 0,
    }
    spec.estimated_params = estimateParams(spec, vision.hidden_size)
    return spec
  },
}
