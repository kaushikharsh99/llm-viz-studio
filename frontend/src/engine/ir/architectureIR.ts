import { isLayerMoe, usesRope, type ArchSpec, type ModelModality, type VisionSpec } from '../spec'
import type { DomainClassification, PerLayerSchedule, SubfamilyEngineIR } from '../domains/types'

export type IRTowerKind = 'vision' | 'projector' | 'encoder' | 'decoder' | 'structural'

export type IRMaskKind =
  | 'causal'
  | 'sliding_window'
  | 'bidirectional'
  | 'windowed'
  | 'prefix_bidirectional'
  | 'cross_attention'

export interface IRTowerCrossAttention {
  sourceTower: 'encoder' | 'vision'
  numHeads: number
  numKvHeads: number
  headDim: number
  everyLayer: boolean
  layerIndexes?: number[]
}

export interface IRTower {
  id: IRTowerKind
  label: string
  layers: number
  selectedLayer: number
  hiddenSize: number
  intermediateSize: number
  normType: string
  normMode: ArchSpec['norm_mode']
  positional: ArchSpec['positional'] | VisionSpec['positional'] | 'mrope'
  usesRopeAtSelectedLayer: boolean
  attention: {
    kind: ArchSpec['attention']['kind'] | 'bidirectional' | 'windowed'
    numHeads: number
    numKvHeads: number
    headDim: number
    isCausal: boolean
    maskMode: IRMaskKind
    slidingWindow: number | null
    qkNorm: boolean
    qkNormPerHead: boolean
    bias: boolean
    oProjBias: boolean
    qkvFused: boolean
    mla: ArchSpec['attention']['mla']
  }
  crossAttention: IRTowerCrossAttention | null
  ffn: {
    gated: boolean
    activation: string
    isMoe: boolean
    bias: boolean
  }
  head: {
    kind: 'lm_head' | 'masked_lm' | 'classifier' | 'pooler' | 'forecast_head' | 'vision_head' | 'encoder_output' | 'none'
    label: string
    vocabSize: number | null
    tiedEmbeddings: boolean
    numLabels: number | null
  }
}

export interface ArchitectureIR {
  modelName: string
  modelType: string
  architecture: string
  modality: ModelModality
  hasVision: boolean
  hasProjector: boolean
  hasEncoder: boolean
  hasDecoder: boolean
  isEncoderDecoder: boolean
  isStructural: boolean
  towers: IRTower[]
  visionTower: IRTower | null
  projectorTower: IRTower | null
  encoderTower: IRTower | null
  decoderTower: IRTower | null
  primaryTextTower: IRTower | null
  domainClassification?: DomainClassification | null
  subfamilyGraph?: SubfamilyEngineIR | null
  perLayerSchedule?: PerLayerSchedule | null
}

function clampLayer(layer: number | undefined, count: number): number {
  const max = Math.max(0, count - 1)
  return Math.max(0, Math.min(max, layer ?? 0))
}

function buildVisionTower(spec: ArchSpec, selectedVisionLayer: number): IRTower | null {
  const v = spec.vision
  if (!v) return null
  const sel = clampLayer(selectedVisionLayer, v.num_layers)
  const isWindowed =
    v.attention.attention_mode === 'windowed_plus_full' &&
    !(v.attention.fullatt_block_indexes ?? []).includes(sel)
  const isBlockDiag = v.attention.attention_mode === 'block_diagonal'
  const maskMode: IRMaskKind = isWindowed || isBlockDiag ? 'windowed' : 'bidirectional'
  return {
    id: 'vision',
    label: 'Vision Encoder',
    layers: v.num_layers,
    selectedLayer: sel,
    hiddenSize: v.hidden_size,
    intermediateSize: v.intermediate_size,
    normType: v.norm_type,
    normMode: v.pre_norm ? 'pre' : 'pre',
    positional: v.positional,
    usesRopeAtSelectedLayer: v.positional === 'rope_2d',
    attention: {
      kind: v.attention.kind,
      numHeads: v.attention.num_heads,
      numKvHeads: v.attention.num_kv_heads,
      headDim: v.attention.head_dim,
      isCausal: false,
      maskMode,
      slidingWindow: v.attention.window_size,
      qkNorm: v.attention.qk_norm,
      qkNormPerHead: true,
      bias: v.attention.bias,
      oProjBias: v.attention.bias,
      qkvFused: v.attention.qkv_fused,
      mla: null,
    },
    crossAttention: null,
    ffn: {
      gated: v.mlp_type === 'swiglu',
      activation: v.activation,
      isMoe: false,
      bias: v.mlp_type === 'mlp' && v.attention.bias,
    },
    head: {
      kind: 'vision_head',
      label: v.head_type,
      vocabSize: null,
      tiedEmbeddings: false,
      numLabels: v.num_labels,
    },
  }
}

function buildProjectorTower(spec: ArchSpec): IRTower | null {
  const p = spec.projector
  if (!p) return null
  return {
    id: 'projector',
    label: `Projector (${p.kind.replace(/_/g, ' ')})`,
    layers: 1,
    selectedLayer: 0,
    hiddenSize: p.out_dim,
    intermediateSize: p.hidden_dim ?? p.out_dim,
    normType: p.has_norm ? spec.norm_type : 'none',
    normMode: 'pre',
    positional: 'nope',
    usesRopeAtSelectedLayer: false,
    attention: {
      kind: 'MHA',
      numHeads: 1,
      numKvHeads: 1,
      headDim: p.out_dim,
      isCausal: false,
      maskMode: 'bidirectional',
      slidingWindow: null,
      qkNorm: false,
      qkNormPerHead: false,
      bias: false,
      oProjBias: false,
      qkvFused: false,
      mla: null,
    },
    crossAttention: null,
    ffn: {
      gated: false,
      activation: p.activation ?? 'gelu',
      isMoe: false,
      bias: false,
    },
    head: {
      kind: 'none',
      label: p.kind,
      vocabSize: null,
      tiedEmbeddings: false,
      numLabels: null,
    },
  }
}

function resolveTextMaskMode(spec: ArchSpec, isCausal: boolean, selectedLayer: number): IRMaskKind {
  if (!isCausal) {
    const sw = spec.attention.sliding_window
    const lt = spec.layer_types?.[selectedLayer]
    if (sw && (!lt || lt === 'sliding_attention')) {
      return 'sliding_window'
    }
    return 'bidirectional'
  }
  if (spec.modality === 'vlm' && spec.fusion?.image_token_bidirectional) {
    return 'prefix_bidirectional'
  }
  const lt = spec.layer_types?.[selectedLayer]
  if (lt === 'sliding_attention' || (!lt && spec.attention.sliding_window)) {
    return 'sliding_window'
  }
  return 'causal'
}

function resolveTextHead(spec: ArchSpec, role: 'encoder' | 'decoder'): IRTower['head'] {
  if (spec.modality === 'encoder_decoder') {
    if (role === 'encoder') {
      return {
        kind: 'encoder_output',
        label: 'Encoder Memory States',
        vocabSize: null,
        tiedEmbeddings: false,
        numLabels: null,
      }
    }
    const isChronos = Boolean(spec.encoder_decoder?.chronos)
    return {
      kind: isChronos ? 'forecast_head' : 'lm_head',
      label: isChronos ? 'Quantile Forecast Head' : 'LM Head',
      vocabSize: spec.vocab_size,
      tiedEmbeddings: spec.tied_embeddings,
      numLabels: null,
    }
  }
  if (spec.modality === 'encoder_only') {
    const kind = spec.encoder_head_type === 'masked_lm'
      ? 'masked_lm'
      : spec.encoder_head_type === 'classifier'
        ? 'classifier'
        : 'pooler'
    return {
      kind,
      label:
        kind === 'masked_lm'
          ? 'Masked LM Head'
          : kind === 'classifier'
            ? 'Classification / Reranker Head'
            : 'Pooler / Sequence Output',
      vocabSize: spec.vocab_size,
      tiedEmbeddings: spec.tied_embeddings,
      numLabels: spec.num_labels ?? null,
    }
  }
  return {
    kind: 'lm_head',
    label: 'LM Head',
    vocabSize: spec.vocab_size,
    tiedEmbeddings: spec.tied_embeddings,
    numLabels: null,
  }
}

/** Builds a unified ArchitectureIR shared across 2D semantic trees, 3D WebGL Atlas, and Live Flow Simulation. */
export function buildArchitectureIR(
  spec: ArchSpec,
  opts?: {
    selectedLayer?: number
    selectedVisionLayer?: number
    selectedEncoderLayer?: number
  },
): ArchitectureIR {
  if (spec.modality === 'structural' && spec.structural) {
    const st: IRTower = {
      id: 'structural',
      label: 'Checkpoint Modules',
      layers: spec.structural.root.children.length,
      selectedLayer: 0,
      hiddenSize: spec.hidden_size,
      intermediateSize: spec.intermediate_size,
      normType: spec.norm_type,
      normMode: spec.norm_mode,
      positional: spec.positional,
      usesRopeAtSelectedLayer: false,
      attention: {
        kind: 'MHA',
        numHeads: 1,
        numKvHeads: 1,
        headDim: spec.hidden_size,
        isCausal: false,
        maskMode: 'bidirectional',
        slidingWindow: null,
        qkNorm: false,
        qkNormPerHead: false,
        bias: false,
        oProjBias: false,
        qkvFused: false,
        mla: null,
      },
      crossAttention: null,
      ffn: {
        gated: false,
        activation: spec.activation,
        isMoe: false,
        bias: false,
      },
      head: {
        kind: 'none',
        label: 'Checkpoint Output',
        vocabSize: null,
        tiedEmbeddings: false,
        numLabels: null,
      },
    }
    return {
      modelName: spec.name,
      modelType: spec.model_type,
      architecture: spec.architecture,
      modality: spec.modality,
      hasVision: false,
      hasProjector: false,
      hasEncoder: false,
      hasDecoder: false,
      isEncoderDecoder: false,
      isStructural: true,
      towers: [st],
      visionTower: null,
      projectorTower: null,
      encoderTower: null,
    decoderTower: null,
    primaryTextTower: null,
    domainClassification: spec.domainClassification ?? null,
    subfamilyGraph: spec.subfamilyGraph ?? null,
    perLayerSchedule: spec.perLayerSchedule ?? null,
  }
}

  const visionTower = buildVisionTower(spec, opts?.selectedVisionLayer ?? 0)
  const projectorTower = spec.projector ? buildProjectorTower(spec) : null

  const towers: IRTower[] = []
  if (visionTower) towers.push(visionTower)
  if (projectorTower) towers.push(projectorTower)

  let encoderTower: IRTower | null = null
  let decoderTower: IRTower | null = null

  const posEncoding: IRTower['positional'] = spec.fusion?.mrope_section ? 'mrope' : spec.positional
  const gatedFfn = Boolean(spec.is_gated_mlp ?? ['silu', 'swiglu', 'geglu', 'reglu'].includes(spec.activation))

  if (spec.modality === 'encoder_only') {
    const sel = clampLayer(opts?.selectedLayer, spec.num_layers)
    encoderTower = {
      id: 'encoder',
      label: 'Text Encoder',
      layers: spec.num_layers,
      selectedLayer: sel,
      hiddenSize: spec.hidden_size,
      intermediateSize: spec.intermediate_size,
      normType: spec.norm_type,
      normMode: spec.norm_mode,
      positional: posEncoding,
      usesRopeAtSelectedLayer: usesRope(spec, sel),
      attention: {
        kind: spec.attention.kind,
        numHeads: spec.attention.num_heads,
        numKvHeads: spec.attention.num_kv_heads,
        headDim: spec.attention.head_dim,
        isCausal: false,
        maskMode: resolveTextMaskMode(spec, false, sel),
        slidingWindow: spec.attention.sliding_window,
        qkNorm: spec.attention.qk_norm,
        qkNormPerHead: spec.attention.qk_norm_per_head !== false,
        bias: spec.attention.attention_bias,
        oProjBias: Boolean(spec.attention.o_proj_bias ?? spec.attention.attention_bias),
        qkvFused: Boolean(spec.attention.qkv_fused),
        mla: spec.attention.mla,
      },
      crossAttention: null,
      ffn: {
        gated: gatedFfn,
        activation: spec.activation,
        isMoe: isLayerMoe(spec, sel),
        bias: Boolean(spec.mlp_bias),
      },
      head: resolveTextHead(spec, 'encoder'),
    }
    towers.push(encoderTower)
  } else if (spec.modality === 'encoder_decoder') {
    const ed = spec.encoder_decoder
    const encLayers = ed?.encoder_layers ?? spec.num_layers
    const decLayers = ed?.decoder_layers ?? spec.num_layers
    const selEnc = clampLayer(opts?.selectedEncoderLayer ?? opts?.selectedLayer, encLayers)
    const selDec = clampLayer(opts?.selectedLayer, decLayers)
    const encH = ed?.encoder_hidden_size ?? spec.hidden_size
    const decH = ed?.decoder_hidden_size ?? spec.hidden_size

    encoderTower = {
      id: 'encoder',
      label: 'Encoder Stack',
      layers: encLayers,
      selectedLayer: selEnc,
      hiddenSize: encH,
      intermediateSize: ed?.encoder_intermediate_size ?? spec.intermediate_size,
      normType: spec.norm_type,
      normMode: spec.norm_mode,
      positional: posEncoding,
      usesRopeAtSelectedLayer: usesRope(spec, selEnc),
      attention: {
        kind: spec.attention.kind,
        numHeads: ed?.encoder_heads ?? spec.attention.num_heads,
        numKvHeads: ed?.encoder_kv_heads ?? spec.attention.num_kv_heads,
        headDim: spec.attention.head_dim,
        isCausal: false,
        maskMode: 'bidirectional',
        slidingWindow: spec.attention.sliding_window,
        qkNorm: spec.attention.qk_norm,
        qkNormPerHead: spec.attention.qk_norm_per_head !== false,
        bias: spec.attention.attention_bias,
        oProjBias: Boolean(spec.attention.o_proj_bias ?? spec.attention.attention_bias),
        qkvFused: Boolean(spec.attention.qkv_fused),
        mla: null,
      },
      crossAttention: null,
      ffn: {
        gated: gatedFfn,
        activation: spec.activation,
        isMoe: false,
        bias: Boolean(spec.mlp_bias),
      },
      head: resolveTextHead(spec, 'encoder'),
    }

    decoderTower = {
      id: 'decoder',
      label: 'Decoder Stack',
      layers: decLayers,
      selectedLayer: selDec,
      hiddenSize: decH,
      intermediateSize: ed?.decoder_intermediate_size ?? spec.intermediate_size,
      normType: spec.norm_type,
      normMode: spec.norm_mode,
      positional: posEncoding,
      usesRopeAtSelectedLayer: usesRope(spec, selDec),
      attention: {
        kind: spec.attention.kind,
        numHeads: ed?.decoder_heads ?? spec.attention.num_heads,
        numKvHeads: ed?.decoder_kv_heads ?? spec.attention.num_kv_heads,
        headDim: spec.attention.head_dim,
        isCausal: true,
        maskMode: 'causal',
        slidingWindow: spec.attention.sliding_window,
        qkNorm: spec.attention.qk_norm,
        qkNormPerHead: spec.attention.qk_norm_per_head !== false,
        bias: spec.attention.attention_bias,
        oProjBias: Boolean(spec.attention.o_proj_bias ?? spec.attention.attention_bias),
        qkvFused: Boolean(spec.attention.qkv_fused),
        mla: spec.attention.mla,
      },
      crossAttention: {
        sourceTower: 'encoder',
        numHeads: ed?.decoder_heads ?? spec.attention.num_heads,
        numKvHeads: ed?.decoder_kv_heads ?? spec.attention.num_kv_heads,
        headDim: spec.attention.head_dim,
        everyLayer: true,
      },
      ffn: {
        gated: gatedFfn,
        activation: spec.activation,
        isMoe: false,
        bias: Boolean(spec.mlp_bias),
      },
      head: resolveTextHead(spec, 'decoder'),
    }
    towers.push(encoderTower, decoderTower)
  } else if (spec.modality === 'llm' || spec.modality === 'vlm') {
    const sel = clampLayer(opts?.selectedLayer, spec.num_layers)
    const crossLayers = spec.fusion?.strategy === 'cross_attention' ? spec.fusion.cross_attention_layers : []
    decoderTower = {
      id: 'decoder',
      label: 'Text Decoder',
      layers: spec.num_layers,
      selectedLayer: sel,
      hiddenSize: spec.hidden_size,
      intermediateSize: spec.intermediate_size,
      normType: spec.norm_type,
      normMode: spec.norm_mode,
      positional: posEncoding,
      usesRopeAtSelectedLayer: usesRope(spec, sel),
      attention: {
        kind: spec.attention.kind,
        numHeads: spec.attention.num_heads,
        numKvHeads: spec.attention.num_kv_heads,
        headDim: spec.attention.head_dim,
        isCausal: true,
        maskMode: resolveTextMaskMode(spec, true, sel),
        slidingWindow: spec.attention.sliding_window,
        qkNorm: spec.attention.qk_norm,
        qkNormPerHead: spec.attention.qk_norm_per_head !== false,
        bias: spec.attention.attention_bias,
        oProjBias: Boolean(spec.attention.o_proj_bias ?? spec.attention.attention_bias),
        qkvFused: Boolean(spec.attention.qkv_fused),
        mla: spec.attention.mla,
      },
      crossAttention: crossLayers.length
        ? {
            sourceTower: 'vision',
            numHeads: spec.attention.num_heads,
            numKvHeads: spec.attention.num_kv_heads,
            headDim: spec.attention.head_dim,
            everyLayer: false,
            layerIndexes: crossLayers,
          }
        : null,
      ffn: {
        gated: gatedFfn,
        activation: spec.activation,
        isMoe: isLayerMoe(spec, sel),
        bias: Boolean(spec.mlp_bias),
      },
      head: resolveTextHead(spec, 'decoder'),
    }
    towers.push(decoderTower)
  }

  return {
    modelName: spec.name,
    modelType: spec.model_type,
    architecture: spec.architecture,
    modality: spec.modality,
    hasVision: Boolean(visionTower),
    hasProjector: Boolean(projectorTower),
    hasEncoder: Boolean(encoderTower),
    hasDecoder: Boolean(decoderTower),
    isEncoderDecoder: spec.modality === 'encoder_decoder',
    isStructural: false,
    towers,
    visionTower,
    projectorTower,
    encoderTower,
    decoderTower,
    primaryTextTower: decoderTower ?? encoderTower,
    domainClassification: spec.domainClassification ?? null,
    subfamilyGraph: spec.subfamilyGraph ?? null,
    perLayerSchedule: spec.perLayerSchedule ?? null,
  }
}
