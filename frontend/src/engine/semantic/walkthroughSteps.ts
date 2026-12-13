import { isLayerMoe, type ArchSpec } from '../spec'
import { buildComposableWalkthroughSteps } from '../domains/composableRenderer'
import { resolveMaskMode, type MaskMode, type TensorRole } from './tensorScene'
import type { DetailPreset, DiagramLayout, SemanticNode } from './types'

export interface WalkthroughTokenPill {
  label: string
  role: TensorRole | 'dim'
}

export interface WalkthroughTensorEvidence {
  name: string
  shape: number[] | null
  dtype: string | null
  numel: number | null
  verified: boolean
}

export interface WalkthroughStep {
  id: string
  phase: string
  title: string
  nodeId?: string
  component: 'vision' | 'projector' | 'text' | 'head' | 'io'
  summary: string
  formula: string
  inputShape: string
  outputShape: string
  pills: WalkthroughTokenPill[]
  tensors: WalkthroughTensorEvidence[]
  flopsPerToken: number | null
  kvCacheBytesPerToken: number | null
  maskMode?: MaskMode
  previewMatrix?: {
    name: string
    values: number[][]
    rowLabels?: string[]
    columnLabels?: string[]
    probability?: boolean
    formula: string
  }
}

function collectTreeNodes(node: SemanticNode | null | undefined): SemanticNode[] {
  if (!node) return []
  const out: SemanticNode[] = [node]
  for (const child of node.children ?? []) {
    out.push(...collectTreeNodes(child))
  }
  return out
}

function collectEvidence(nodes: SemanticNode[], kinds: string[]): WalkthroughTensorEvidence[] {
  const seen = new Set<string>()
  const out: WalkthroughTensorEvidence[] = []
  const kindSet = new Set(kinds)
  for (const node of nodes) {
    if (!kindSet.has(node.kind)) continue
    for (const ref of node.tensors ?? []) {
      if (seen.has(ref.name)) continue
      seen.add(ref.name)
      out.push({
        name: ref.name,
        shape: ref.shape ?? null,
        dtype: ref.dtype ?? null,
        numel: ref.numel ?? null,
        verified: Boolean(ref.shape),
      })
    }
  }
  return out.slice(0, 10)
}

function buildPreviewMatrix(
  kind: 'mask' | 'embed' | 'norm' | 'ffn' | 'merger' | 'head',
  maskMode: MaskMode = 'causal',
  spec?: ArchSpec | null,
): WalkthroughStep['previewMatrix'] {
  const size = 6
  const labels = Array.from({ length: size }, (_, i) => `t${i}`)
  if (kind === 'mask') {
    const values = Array.from({ length: size }, (_, r) =>
      Array.from({ length: size }, (_, c) => {
        if (maskMode === 'causal' && c > r) return -Infinity
        if (maskMode === 'sliding_window' && (c > r || r - c > 2)) return -Infinity
        if (maskMode === 'windowed_vision' && Math.floor(r / 3) !== Math.floor(c / 3)) return -Infinity
        if (maskMode === 'prefix_bidirectional' && !(r < 2 && c < 2) && c > r) return -Infinity
        return Number(((size - Math.abs(r - c)) / size - 0.15).toFixed(3))
      }),
    )
    const formulaMap: Record<MaskMode, string> = {
      causal: 'softmax((Q · Kᵀ) / √d_k + M_causal) · V, where M[i, j] = −∞ for j > i',
      sliding_window: 'softmax((Q · Kᵀ) / √d_k + M_swa) · V, window W = ' + (spec?.attention?.sliding_window ?? 'W'),
      bidirectional: 'softmax((Q · Kᵀ) / √d_k) · V — Full bidirectional patch attention (no causal mask)',
      windowed_vision: 'softmax((Q · Kᵀ) / √d_k + M_window) · V — Block-diagonal window attention',
      prefix_bidirectional: 'Image prefix [0..P) bidirectional + text tokens causal',
      cross_attention: 'softmax((Q_text · K_visᵀ) / √d_k) · V_vis — Full cross-attention over vision keys',
    }
    return {
      name: `Attention Score Geometry (${maskMode.replace(/_/g, ' ')})`,
      values,
      rowLabels: labels,
      columnLabels: maskMode === 'cross_attention' ? labels.map((_, i) => `v${i}`) : labels,
      formula: formulaMap[maskMode],
    }
  }
  if (kind === 'norm') {
    const values = Array.from({ length: 4 }, (_, r) =>
      Array.from({ length: 6 }, (_, c) => Number((Math.sin((r + 1) * (c + 0.7)) * 0.85).toFixed(3))),
    )
    return {
      name: spec?.norm_type === 'rmsnorm' ? 'RMSNorm Output Slice [4 × 6]' : 'LayerNorm Output Slice [4 × 6]',
      values,
      rowLabels: ['t0', 't1', 't2', 't3'],
      columnLabels: ['c0', 'c1', 'c2', 'c3', 'c4', 'c5'],
      formula:
        spec?.norm_type === 'rmsnorm'
          ? 'y = (x / √(mean(x²) + ε)) ⊙ γ'
          : 'y = ((x − μ) / √(σ² + ε)) ⊙ γ + β',
    }
  }
  if (kind === 'merger') {
    const m = spec?.projector?.spatial_merge_size ?? 2
    const values = Array.from({ length: 4 }, (_, r) =>
      Array.from({ length: 6 }, (_, c) => Number((Math.cos(r * 1.1 - c * 0.6) * 0.72).toFixed(3))),
    )
    return {
      name: `Spatial Merger / Projector Slice (${m}×${m} → D_llm)`,
      values,
      rowLabels: ['p0', 'p1', 'p2', 'p3'],
      columnLabels: ['d0', 'd1', 'd2', 'd3', 'd4', 'd5'],
      formula: `Reshape [N_p, D_v] → [N_p / ${m * m}, ${m * m}·D_v] → Linear/MLP → [N_merged, D_llm]`,
    }
  }
  if (kind === 'ffn') {
    const values = Array.from({ length: 4 }, (_, r) =>
      Array.from({ length: 6 }, (_, c) => {
        const raw = Math.sin(r * 1.4 + c * 0.9)
        return Number((spec?.is_gated_mlp !== false ? raw / (1 + Math.exp(-raw)) : Math.max(0, raw)).toFixed(3))
      }),
    )
    return {
      name: spec?.moe ? 'MoE Routed Activation Slice' : 'FFN Intermediate Activation Slice',
      values,
      rowLabels: ['t0', 't1', 't2', 't3'],
      columnLabels: ['i0', 'i1', 'i2', 'i3', 'i4', 'i5'],
      formula:
        spec?.is_gated_mlp === false
          ? 'FFN(x) = W_fc2 · act(W_fc1 · x)'
          : 'SwiGLU(x) = (SiLU(x · W_gateᵀ) ⊙ (x · W_upᵀ)) · W_downᵀ',
    }
  }
  if (kind === 'head') {
    const raw = [1.4, 2.9, 0.8, 4.1, 1.9, 0.4]
    const peak = Math.max(...raw)
    const exp = raw.map(v => Math.exp(v - peak))
    const sum = exp.reduce((a, b) => a + b, 0)
    const probs = exp.map(v => Number((v / sum).toFixed(4)))
    return {
      name: 'Next-Token Output Distribution Slice',
      values: [probs],
      rowLabels: ['pos S-1'],
      columnLabels: ['v0', 'v1', 'v2', 'v3*', 'v4', 'v5'],
      probability: true,
      formula: 'P(w_t | w_<t) = softmax(Norm(h) · W_headᵀ)',
    }
  }
  const values = Array.from({ length: 4 }, (_, r) =>
    Array.from({ length: 6 }, (_, c) => Number(Math.sin((r + 0.5) * (c + 1) * 0.55).toFixed(3))),
  )
  return {
    name: 'Embedding Tensor Slice [4 × 6]',
    values,
    rowLabels: ['t0', 't1', 't2', 't3'],
    columnLabels: ['d0', 'd1', 'd2', 'd3', 'd4', 'd5'],
    formula: 'X_0 = E[token_id] (+ P_pos if learned absolute)',
  }
}

function usesRope(spec: ArchSpec, layer: number): boolean {
  return spec.positional === 'rope' && spec.rope_layers?.[layer] !== false
}

/** Builds guided interactive tour walkthrough steps for a model architecture. */
export function getWalkthroughSteps(
  spec: ArchSpec,
  tree?: SemanticNode | null,
  _layout?: DiagramLayout | null,
  _preset: DetailPreset = 2,
  selectedLayer = 0,
  selectedVisionLayer = 0,
): WalkthroughStep[] {
  const nodes = collectTreeNodes(tree)
  const findNodeId = (kinds: string[]) => nodes.find(n => kinds.includes(n.kind))?.id
  const steps: WalkthroughStep[] = []
  const H = spec.hidden_size
  const I = spec.intermediate_size
  const V = spec.vocab_size
  const Hq = spec.attention?.num_heads ?? 1
  const Hkv = spec.attention?.num_kv_heads ?? Hq
  const headDim = spec.attention?.head_dim ?? Math.floor(H / Math.max(1, Hq))
  const kvBytes = spec.kv_cache_per_token_bytes ?? 0

  if (spec.modality === 'vision' || spec.modality === 'vlm' || (spec.modality === 'encoder_decoder' && spec.vision)) {
    const vis = spec.vision
    const Dv = vis?.hidden_size ?? H
    const P = vis?.patch_size ?? 14
    const C = vis?.num_channels ?? 3
    const Np = vis?.num_patches
    const Nv = vis?.num_vision_tokens ?? Np
    const vHeads = vis?.attention?.num_heads ?? Hq
    const vHeadDim = vis?.attention?.head_dim ?? Math.floor(Dv / Math.max(1, vHeads))
    const vI = vis?.intermediate_size ?? Dv * 4
    const visMask: MaskMode =
      vis?.attention?.attention_mode === 'windowed_plus_full' &&
      !(vis.attention.fullatt_block_indexes ?? []).includes(selectedVisionLayer)
        ? 'windowed_vision'
        : 'bidirectional'

    const imgH = Array.isArray(vis?.image_size) ? vis.image_size[0] : (vis?.image_size ?? 'H')
    const imgW = Array.isArray(vis?.image_size) ? vis.image_size[1] : (vis?.image_size ?? 'W')
    const hasSpecialToks = Boolean(vis?.has_cls_token || (vis?.num_register_tokens ?? 0) > 0)

    steps.push({
      id: 'tour_vision_patch',
      phase: 'Vision Input',
      title: 'Patchify & Vision Embeddings',
      nodeId: findNodeId(['patch_embed', 'image_input']),
      component: 'vision',
      summary: `${vis?.patch_embed_kind === 'conv3d' ? 'Conv3d spatio-temporal patch projection' : vis?.patch_embed_kind === 'linear' ? 'Linear flattened patch projection' : 'Conv2d patch projection'} converts input pixels into ${Np ?? 'N_p'} patches of width D_v=${Dv}${vis?.has_cls_token ? ' plus [CLS]' : ''}${vis?.num_register_tokens ? ` + ${vis.num_register_tokens} register tokens` : ''}.`,
      formula:
        vis?.patch_embed_kind === 'conv3d'
          ? `Conv3d(C=${C}, D_v=${Dv}, k=[${vis.temporal_patch_size ?? 2}, ${P}, ${P}]) → [B, ${Np ?? 'N_p'}, ${Dv}]`
          : vis?.patch_embed_kind === 'linear'
            ? `Linear(${C}×${P}×${P} → ${Dv}) → [B, ${Np ?? 'N_p'}, ${Dv}]${hasSpecialToks ? ` (+special → ${Nv ?? 'N_v'})` : ''}`
            : `Conv2d(C=${C}, D_v=${Dv}, k=${P}, s=${P}) → Flatten → [B, ${Np ?? 'N_p'}, ${Dv}]${hasSpecialToks ? ` (+special → ${Nv ?? 'N_v'})` : ''}`,
      inputShape:
        vis?.patch_embed_kind === 'conv3d'
          ? `[B, ${C}, T, ${imgH}, ${imgW}]`
          : `[B, ${C}, ${imgH}, ${imgW}]`,
      outputShape: `[B, ${Nv ?? 'N_v'}, ${Dv}]`,
      pills: [
        { label: `P=${P}`, role: 'dim' },
        { label: `D_v=${Dv}`, role: 'dim' },
        { label: vis?.positional === 'rope_2d' ? '2D RoPE' : 'Pos Embed', role: 'vision' },
      ],
      tensors: collectEvidence(nodes, ['patch_embed', 'vision_cls_reg', 'vision_pos_embed']),
      flopsPerToken: P ? 2 * C * P * P * Dv : null,
      kvCacheBytesPerToken: 0,
      previewMatrix: buildPreviewMatrix('embed', visMask, spec),
    })

    steps.push({
      id: 'tour_vision_attn',
      phase: `Vision Layer ${selectedVisionLayer}`,
      title: `Bidirectional Vision Attention (${visMask === 'windowed_vision' ? 'Windowed' : 'Full'})`,
      nodeId: findNodeId(['vision_attention']),
      component: 'vision',
      summary: `Vision encoder block ${selectedVisionLayer} applies ${visMask === 'windowed_vision' ? 'windowed self-attention' : 'full bidirectional self-attention'} across all patch tokens — NO causal mask is applied.`,
      formula:
        visMask === 'windowed_vision'
          ? `Attn(Q, K, V) = softmax((Q·Kᵀ)/√${vHeadDim} + M_win) · V`
          : `Attn(Q, K, V) = softmax((Q·Kᵀ)/√${vHeadDim}) · V  (Bidirectional, No Causal Mask)`,
      inputShape: `[B, ${Nv ?? 'N_p'}, ${Dv}]`,
      outputShape: `[B, ${Nv ?? 'N_p'}, ${Dv}]`,
      pills: [
        { label: `H_v=${vHeads}`, role: 'dim' },
        { label: `d_v=${vHeadDim}`, role: 'dim' },
        { label: 'Bidirectional', role: 'vision' },
        { label: 'Q/K/V/O Weights', role: 'weights' },
      ],
      tensors: collectEvidence(nodes, ['vision_attention', 'vision_qkv_fused', 'vision_q_proj', 'vision_k_proj', 'vision_v_proj', 'vision_o_proj']),
      flopsPerToken: 8 * Dv * Dv,
      kvCacheBytesPerToken: 0,
      maskMode: visMask,
      previewMatrix: buildPreviewMatrix('mask', visMask, spec),
    })

    steps.push({
      id: 'tour_vision_mlp',
      phase: `Vision Layer ${selectedVisionLayer}`,
      title: `Vision MLP (${vis?.mlp_type === 'swiglu' ? 'SwiGLU' : '2-Layer MLP'})`,
      nodeId: findNodeId(['vision_ffn']),
      component: 'vision',
      summary: `Projects patch representations from D_v=${Dv} to I_v=${vI} and back to D_v=${Dv}${vis?.layerscale ? ' with LayerScale λ scaling' : ''}.`,
      formula:
        vis?.mlp_type === 'swiglu'
          ? `y = (SiLU(x W_gateᵀ) ⊙ (x W_upᵀ)) W_downᵀ`
          : `y = W_fc2 · ${vis?.activation ?? 'GELU'}(W_fc1 · x)`,
      inputShape: `[B, ${Nv ?? 'N_p'}, ${Dv}]`,
      outputShape: `[B, ${Nv ?? 'N_p'}, ${Dv}]`,
      pills: [
        { label: `I_v=${vI}`, role: 'dim' },
        { label: vis?.activation ?? 'gelu', role: 'activation' },
      ],
      tensors: collectEvidence(nodes, ['vision_ffn', 'vision_fc1', 'vision_fc2', 'vision_gate_proj', 'vision_up_proj', 'vision_down_proj']),
      flopsPerToken: vis?.mlp_type === 'swiglu' ? 6 * Dv * vI : 4 * Dv * vI,
      kvCacheBytesPerToken: 0,
      previewMatrix: buildPreviewMatrix('ffn', visMask, spec),
    })
  }

  if (spec.projector && (spec.modality === 'vlm' || spec.modality === 'encoder_decoder')) {
    const proj = spec.projector
    const m = proj.spatial_merge_size
    steps.push({
      id: 'tour_projector',
      phase: 'Multimodal Bridge',
      title: `Projector & Spatial Merger (${proj.kind.replace(/_/g, ' ')})`,
      nodeId: findNodeId(['projector', 'spatial_merge', 'pixel_unshuffle', 'avg_pool_2d']),
      component: 'projector',
      summary: `Aligns vision features (${proj.in_dim}) into the LLM hidden space (D_llm=${proj.out_dim})${m > 1 ? ` while merging ${m}×${m} patches (${m * m}:1 token compression)` : ''}.`,
      formula:
        m > 1
          ? `PatchMerge([N_p, D_v]) → [N_p/${m * m}, ${proj.in_dim}] → MLP → [N_merged, ${proj.out_dim}]`
          : `Projector: [${proj.in_dim}] → [${proj.out_dim}]`,
      inputShape: `[B, N_vis, ${spec.vision?.hidden_size ?? proj.in_dim}]`,
      outputShape: `[B, ${proj.tokens_per_image ?? 'N_merged'}, ${proj.out_dim}]`,
      pills: [
        ...(m > 1 ? [{ label: `${m}×${m} Merge`, role: 'adapter' as const }] : [{ label: proj.kind.replace(/_/g, ' '), role: 'adapter' as const }]),
        { label: `D_llm=${proj.out_dim}`, role: 'dim' },
      ],
      tensors: collectEvidence(nodes, ['projector', 'spatial_merge', 'pixel_unshuffle', 'avg_pool_2d']),
      flopsPerToken: 2 * proj.in_dim * (proj.hidden_dim ?? proj.out_dim),
      kvCacheBytesPerToken: 0,
      previewMatrix: buildPreviewMatrix('merger', 'bidirectional', spec),
    })
  }

  if (spec.modality === 'structural' && spec.structural) {
    const st = spec.structural
    const topComps = st.root.children
      .slice(0, 6)
      .map(c => `${c.name} (${c.tensorCount} tensors)`)
      .join(', ')
    const sourceTitle = st.pipelineClass || (st.sourceKind === 'hf_diffusers' ? 'Diffusers Pipeline' : st.sourceKind === 'local_safetensors' ? 'Local SafeTensors' : 'SafeTensors Auto-Discovery')
    steps.push({
      id: 'tour_structural_overview',
      phase: st.sourceKind === 'hf_diffusers' ? 'Diffusers Pipeline' : 'Structural Auto-Discovery',
      title: `${sourceTitle} (${st.componentNames.length} component${st.componentNames.length === 1 ? '' : 's'})`,
      nodeId: nodes[0]?.id,
      component: 'io',
      summary: `Discovered ${st.tensorCount.toLocaleString()} verified SafeTensors directly from checkpoint headers: ${topComps || st.componentNames.join(', ')}.`,
      formula: `Total Params = ${(spec.total_params / 1e6).toFixed(1)}M across ${st.componentNames.length} component(s)`,
      inputShape: `${st.componentNames.length} component tree(s)`,
      outputShape: `${st.tensorCount.toLocaleString()} verified tensors`,
      pills: [
        { label: `${st.componentNames.length} components`, role: 'dim' },
        { label: `${st.tensorCount.toLocaleString()} tensors`, role: 'weights' },
        { label: 'SafeTensors Auto-Discovery', role: 'aggregate' },
      ],
      tensors: [],
      flopsPerToken: null,
      kvCacheBytesPerToken: 0,
      previewMatrix: buildPreviewMatrix('embed', 'bidirectional', spec),
    })
    if (spec.subfamilyGraph) {
      steps.push(...buildComposableWalkthroughSteps(spec))
    }
    return steps
  }

  if (spec.subfamilyGraph) {
    return buildComposableWalkthroughSteps(spec)
  }

  if (spec.modality === 'llm' || spec.modality === 'encoder_only' || spec.modality === 'encoder_decoder' || spec.modality === 'vlm') {
    const isEncoder = spec.modality === 'encoder_only'
    const isSeq2Seq = spec.modality === 'encoder_decoder'
    if (isSeq2Seq && spec.encoder_decoder) {
      const ed = spec.encoder_decoder
      steps.push({
        id: 'tour_seq2seq_encoder',
        phase: `Encoder Stack (${ed.encoder_layers} layers)`,
        title: `Bidirectional Encoder Memory (d_model=${ed.encoder_hidden_size})`,
        nodeId: nodes.find(n => n.id === 'enc_layers_container' || n.id === 'enc_final_norm')?.id,
        component: 'text',
        summary: `Processes source sequence bidirectionally across ${ed.encoder_layers} encoder blocks (${ed.encoder_heads} heads, FFN=${ed.encoder_intermediate_size}) to produce memory H_enc for decoder cross-attention.`,
        formula: `H_enc = EncNorm(EncoderBlocks(X_src)) ∈ ℝ^{B × S_enc × ${ed.encoder_hidden_size}}`,
        inputShape: `[B, S_enc, ${ed.encoder_hidden_size}]`,
        outputShape: `[B, S_enc, ${ed.encoder_hidden_size}]`,
        pills: [
          { label: `${ed.encoder_layers} Enc Layers`, role: 'dim' },
          { label: 'Bidirectional', role: 'aggregate' },
          { label: ed.chronos ? 'Time-Series Patch' : 'Cross-Attn Memory', role: 'adapter' },
        ],
        tensors: collectEvidence(nodes, ['enc_layers_container', 'enc_final_norm']),
        flopsPerToken: ed.encoder_layers * (8 * ed.encoder_hidden_size * ed.encoder_hidden_size + 4 * ed.encoder_hidden_size * ed.encoder_intermediate_size),
        kvCacheBytesPerToken: 0,
        maskMode: 'bidirectional',
        previewMatrix: buildPreviewMatrix('mask', 'bidirectional', spec),
      })
    }
    const isCurrentMoe = isLayerMoe(spec, selectedLayer)
    const isCrossLayer =
      spec.modality === 'vlm' &&
      spec.fusion?.strategy === 'cross_attention' &&
      spec.fusion.cross_attention_layers.includes(selectedLayer)
    const activeMask = resolveMaskMode(
      spec,
      isCrossLayer
        ? { kind: 'cross_attention', is_causal: false, component: 'text' }
        : { kind: 'attention', is_causal: true, component: 'text' },
      {
        preset: 3,
        expandedIds: new Set(),
        collapsedIds: new Set(),
        selectedLayer,
        selectedNodeId: null,
        focusedNodeId: null,
      },
    )

    steps.push({
      id: 'tour_text_embed',
      phase: spec.modality === 'vlm' ? 'Text & Fusion' : 'Input Embeddings',
      title: spec.modality === 'vlm' ? 'Token Embeddings & Multimodal Fusion' : 'Token Embeddings',
      nodeId: findNodeId(['mm_fusion', 'embedding']),
      component: 'io',
      summary:
        spec.modality === 'vlm'
          ? spec.fusion?.strategy === 'cross_attention'
            ? `Text tokens [B, S_t] embed into [B, S_t, ${H}]; vision features remain on a dedicated cross-attention bus.`
            : `Text token embeddings [B, S_t, ${H}] merge with projected visual tokens at <image> slots → [B, S_total, ${H}].`
          : `Lookup vocabulary table of size V=${V?.toLocaleString() ?? 'unknown'} into residual stream width H=${H}.`,
      formula:
        spec.modality === 'vlm' && spec.fusion?.strategy === 'token_concat'
          ? `X_mm = scatter(E[ids], <image> ← Z_vis_proj) ∈ ℝ^{B × S_total × ${H}}`
          : `X_0 = E[token_ids]${spec.positional === 'learned' ? ' + P_pos' : ''} ∈ ℝ^{B × S × ${H}}`,
      inputShape: `[B, S] (int64 IDs)`,
      outputShape: `[B, S, ${H}]`,
      pills: [
        { label: `V=${V ? V.toLocaleString() : '—'}`, role: 'dim' },
        { label: `H=${H}`, role: 'dim' },
        { label: 'Embed Table', role: 'weights' },
        ...(spec.modality === 'vlm' ? [{ label: spec.fusion?.strategy ?? 'fusion', role: 'adapter' as const }] : []),
      ],
      tensors: collectEvidence(nodes, ['embedding', 'pos_embedding', 'mm_fusion']),
      flopsPerToken: 0,
      kvCacheBytesPerToken: 0,
      previewMatrix: buildPreviewMatrix('embed', activeMask, spec),
    })

    steps.push({
      id: 'tour_norm',
      phase: `${isEncoder ? 'Encoder' : 'Decoder'} Layer ${selectedLayer}`,
      title: `Normalization (${spec.norm_type.toUpperCase()} · ${spec.norm_mode} mode)`,
      nodeId: findNodeId(['norm_1']),
      component: 'text',
      summary:
        spec.norm_mode === 'sandwich'
          ? `4-norm sandwich layer (Pre-Attn, Post-Attn, Pre-FFN, Post-FFN) stabilizes deep residual magnitude across H=${H}.`
          : `${spec.norm_mode}-norm ${spec.norm_type} standardizes each token vector across H=${H} before projection.`,
      formula:
        spec.norm_type === 'rmsnorm'
          ? `RMSNorm(x) = (x / √(mean(x²) + ε)) ⊙ γ`
          : `LayerNorm(x) = ((x − μ) / √(σ² + ε)) ⊙ γ + β`,
      inputShape: `[B, S, ${H}]`,
      outputShape: `[B, S, ${H}]`,
      pills: [
        { label: spec.norm_type, role: 'aggregate' },
        { label: `${spec.norm_mode} norm`, role: 'dim' },
        { label: `H=${H}`, role: 'dim' },
      ],
      tensors: collectEvidence(nodes, ['norm_1', 'post_attn_norm', 'norm_2', 'post_ffn_norm']),
      flopsPerToken: 4 * H,
      kvCacheBytesPerToken: 0,
      previewMatrix: buildPreviewMatrix('norm', activeMask, spec),
    })

    const mla = spec.attention?.mla
    const attnFlops = mla
      ? (mla.q_lora_rank
          ? 2 * H * mla.q_lora_rank + 2 * mla.q_lora_rank * Hq * (mla.qk_nope_head_dim + mla.qk_rope_head_dim)
          : 2 * H * Hq * (mla.qk_nope_head_dim + mla.qk_rope_head_dim)) +
        2 * H * (mla.kv_lora_rank + mla.qk_rope_head_dim) +
        2 * mla.kv_lora_rank * Hq * (mla.qk_nope_head_dim + mla.v_head_dim) +
        2 * Hq * mla.v_head_dim * H
      : 2 * H * (Hq * headDim + 2 * Hkv * headDim + Hq * headDim)

    const crossNodes = isCrossLayer
      ? nodes.filter(n => n.kind === 'cross_attention' || n.kind === 'cross_gate' || n.id.includes('cross_'))
      : nodes

    steps.push({
      id: 'tour_attn',
      phase: `${isEncoder ? 'Encoder' : 'Decoder'} Layer ${selectedLayer}`,
      title: isCrossLayer
        ? 'Cross-Attention (Q_text · K_visᵀ) + Gated Residual'
        : `${spec.attention.kind} Attention${spec.attention.qk_norm ? ' + QK-Norm' : ''}`,
      nodeId: findNodeId(isCrossLayer ? ['cross_attention'] : ['attention']),
      component: 'text',
      summary: isCrossLayer
        ? `Text queries [B, ${Hq}, S_t, ${headDim}] attend bidirectionally to projected vision keys/values [B, ${Hkv}, N_vis, ${headDim}] (no causal mask over vision keys), modulated by tanh(cross_attn_attn_gate).`
        : mla
          ? `Multi-Head Latent Attention compresses KV into rank ${mla.kv_lora_rank} + decoupled ${mla.qk_rope_head_dim} RoPE dims, then up-projects per head.`
          : `Projects H=${H} into ${Hq} Query heads and ${Hkv} KV groups (head_dim=${headDim})${spec.attention.qk_norm ? ', normalizes Q/K' : ''}${usesRope(spec, selectedLayer) ? `, applies ${spec.fusion?.mrope_section ? '3D M-RoPE' : 'RoPE'}` : ''}, and masks scores (${activeMask.replace(/_/g, ' ')}).`,
      formula: isCrossLayer
        ? `CrossAttn(Q_text, K_vis, V_vis) = tanh(g_attn) · softmax((Q_text · K_visᵀ)/√${headDim}) · V_vis`
        : mla
          ? `c_KV = W_kv_a · x (${mla.kv_lora_rank}d), k_rope = RoPE(W_kr · x), Attn = softmax(Q·Kᵀ/√d + M) · V`
          : `Attn(Q,K,V) = softmax((Q·Kᵀ)/√${headDim} + M_${activeMask}) · V`,
      inputShape: isCrossLayer ? `[B, S_t, ${H}] + [B, N_vis, ${H}]` : `[B, S, ${H}]`,
      outputShape: isCrossLayer ? `[B, S_t, ${H}]` : `[B, S, ${H}]`,
      pills: [
        { label: `H_q=${Hq}`, role: 'dim' },
        { label: `H_kv=${Hkv}`, role: 'dim' },
        { label: `d=${headDim}`, role: 'dim' },
        { label: isCrossLayer ? 'Cross-Attention' : spec.attention.kind, role: isCrossLayer ? 'adapter' : 'weights' },
        { label: activeMask.replace(/_/g, ' '), role: 'aggregate' },
      ],
      tensors: collectEvidence(
        crossNodes,
        isCrossLayer
          ? ['cross_attention', 'q_proj', 'k_proj', 'v_proj', 'o_proj', 'q_norm', 'k_norm', 'cross_gate']
          : [
              'attention',
              'q_proj',
              'k_proj',
              'v_proj',
              'qkv_fused',
              'q_norm',
              'k_norm',
              'qk_norm',
              'o_proj',
              'q_a_proj',
              'q_b_proj',
              'kv_a_proj',
              'kv_b_proj',
            ],
      ),
      flopsPerToken: attnFlops,
      kvCacheBytesPerToken: isCrossLayer ? 0 : kvBytes,
      maskMode: activeMask,
      previewMatrix: buildPreviewMatrix('mask', activeMask, spec),
    })

    if (isSeq2Seq && spec.encoder_decoder) {
      const ed = spec.encoder_decoder
      steps.push({
        id: 'tour_seq2seq_cross_attn',
        phase: `Decoder Layer ${selectedLayer}`,
        title: `Encoder-Decoder Cross-Attention (${ed.decoder_heads} heads)`,
        nodeId: findNodeId(['cross_attention']),
        component: 'text',
        summary: `Decoder queries Q_dec [${ed.decoder_heads} × ${headDim}] attend bidirectionally over static encoder memory keys K_enc and values V_enc (${ed.encoder_hidden_size}d).`,
        formula: `CrossAttn(Q_dec, K_enc, V_enc) = softmax((Q_dec · K_encᵀ)/√${headDim}) · V_enc`,
        inputShape: `[B, S_dec, ${ed.decoder_hidden_size}] + H_enc [B, S_enc, ${ed.encoder_hidden_size}]`,
        outputShape: `[B, S_dec, ${ed.decoder_hidden_size}]`,
        pills: [
          { label: `H_q=${ed.decoder_heads}`, role: 'dim' },
          { label: `H_kv=${ed.decoder_kv_heads}`, role: 'dim' },
          { label: 'Cross-Attention', role: 'adapter' },
          { label: 'No causal mask', role: 'aggregate' },
        ],
        tensors: collectEvidence(nodes, ['cross_attention', 'cross_attn', 'q_proj', 'k_proj', 'v_proj', 'o_proj']),
        flopsPerToken: 2 * ed.decoder_hidden_size * (ed.decoder_heads * headDim + ed.decoder_heads * headDim),
        kvCacheBytesPerToken: 0,
        maskMode: 'cross_attention',
        previewMatrix: buildPreviewMatrix('mask', 'cross_attention', spec),
      })
    }

    const moe = spec.moe
    const sharedI = moe?.shared_expert_intermediate_size ?? moe?.moe_intermediate_size ?? I
    steps.push({
      id: 'tour_ffn',
      phase: `${isEncoder ? 'Encoder' : 'Decoder'} Layer ${selectedLayer}`,
      title: isCurrentMoe && moe
        ? `Mixture of Experts (${moe.experts_per_tok}/${moe.num_experts} active)`
        : spec.is_gated_mlp === false
          ? `Feed-Forward MLP (${spec.activation.toUpperCase()})`
          : `Gated FFN (${spec.activation.toUpperCase()}GLU)`,
      nodeId: findNodeId(['moe', 'ffn']),
      component: 'text',
      summary: isCurrentMoe && moe
        ? `Router selects top-${moe.experts_per_tok} of ${moe.num_experts} experts (I_exp=${moe.moe_intermediate_size})${moe.shared_experts ? ` + ${moe.shared_experts} shared expert(s)` : ''}.`
        : spec.is_gated_mlp === false
          ? `Expands H=${H} → I=${I} via W_fc1, applies ${spec.activation}, and projects back to H=${H}.`
          : `Projects H=${H} → I=${I} through parallel gate & up matrices, multiplies elementwise, and down-projects to H=${H}.`,
      formula: isCurrentMoe && moe
        ? `y = Σ_{e ∈ TopK(${moe.experts_per_tok})} p_e · Expert_e(x)${moe.shared_experts ? ' + Shared(x)' : ''}`
        : spec.is_gated_mlp === false
          ? `FFN(x) = W_fc2 · ${spec.activation}(W_fc1 · x)`
          : `FFN(x) = (${spec.activation}(x W_gateᵀ) ⊙ (x W_upᵀ)) W_downᵀ`,
      inputShape: `[B, S, ${H}]`,
      outputShape: `[B, S, ${H}]`,
      pills: [
        { label: `I=${isCurrentMoe && moe ? moe.moe_intermediate_size : I}`, role: 'dim' },
        { label: spec.activation, role: 'activation' },
        ...(isCurrentMoe && moe ? [{ label: `Top-${moe.experts_per_tok} Router`, role: 'aggregate' as const }] : []),
      ],
      tensors: collectEvidence(nodes, ['ffn', 'gate_proj', 'up_proj', 'gate_up_fused', 'down_proj', 'fc1', 'fc2', 'moe', 'moe_router', 'moe_expert', 'moe_shared']),
      flopsPerToken: isCurrentMoe && moe
        ? 6 * H * (moe.moe_intermediate_size * moe.experts_per_tok + sharedI * (moe.shared_experts ?? 0))
        : spec.is_gated_mlp === false
          ? 4 * H * I
          : 6 * H * I,
      kvCacheBytesPerToken: 0,
      previewMatrix: buildPreviewMatrix('ffn', activeMask, spec),
    })

    if (isEncoder && spec.encoder_head_type !== 'masked_lm') {
      const isCls = spec.encoder_head_type === 'classifier'
      const nl = spec.num_labels ?? 2
      steps.push({
        id: 'tour_output',
        phase: 'Encoder Output',
        title: isCls ? 'Classification / Reranker Head' : 'Sequence Pooling & Contextual Output',
        nodeId: findNodeId(['lm_head', 'final_norm']),
        component: 'head',
        summary: isCls
          ? `Pools contextual encoder hidden states [B, S, ${H}] and projects onto ${nl} output score${nl === 1 ? '' : 's'}.`
          : `Outputs contextualized token embeddings [B, S, ${H}] and pooled sequence vector.`,
        formula: isCls ? `logits = W_cls · Pool(h_final) ∈ ℝ^{B × ${nl}}` : `Z = Pool(h_final) ∈ ℝ^{B × ${H}}`,
        inputShape: `[B, S, ${H}]`,
        outputShape: isCls ? `[B, ${nl}]` : `[B, S, ${H}]`,
        pills: [
          { label: isCls ? `${nl} labels` : `H=${H}`, role: 'dim' },
          { label: isCls ? 'Classifier' : 'Pooler', role: 'weights' },
        ],
        tensors: collectEvidence(nodes, ['final_norm', 'lm_head', 'encoder_pooler']),
        flopsPerToken: isCls ? 2 * H * nl : null,
        kvCacheBytesPerToken: 0,
        previewMatrix: buildPreviewMatrix('head', activeMask, spec),
      })
    } else {
      steps.push({
        id: 'tour_output',
        phase: 'Output Head',
        title: isEncoder
          ? `Masked LM Head${spec.tied_embeddings ? ' (Weight-Tied)' : ''}`
          : `Final Norm & LM Head${spec.tied_embeddings ? ' (Weight-Tied)' : ''}`,
        nodeId: findNodeId(['lm_head', 'final_norm']),
        component: 'head',
        summary: spec.tied_embeddings
          ? `Normalizes final hidden state [B, S, ${H}] and multiplies by transposed token embeddings Eᵀ (0 unique head parameters).`
          : `Normalizes final hidden state [B, S, ${H}] and projects onto vocabulary V=${V?.toLocaleString() ?? 'unknown'} via independent lm_head.`,
        formula: `logits = Norm_final(h) · ${spec.tied_embeddings ? 'Eᵀ' : 'W_headᵀ'} ∈ ℝ^{B × S × ${V ?? 'V'}}`,
        inputShape: `[B, S, ${H}]`,
        outputShape: `[B, S, ${V ?? 'V'}]`,
        pills: [
          { label: `V=${V ? V.toLocaleString() : '—'}`, role: 'dim' },
          { label: spec.tied_embeddings ? 'Tied (0 unique params)' : 'Untied W_head', role: 'weights' },
        ],
        tensors: collectEvidence(nodes, ['final_norm', 'lm_head']),
        flopsPerToken: V ? 2 * H * V : null,
        kvCacheBytesPerToken: 0,
        previewMatrix: buildPreviewMatrix('head', activeMask, spec),
      })
    }
  } else {
    const vis = spec.vision
    const Dv = vis?.hidden_size ?? H
    steps.push({
      id: 'tour_vision_head',
      phase: 'Vision Output',
      title: `Post-Norm & Vision Head (${vis?.head_type ?? 'pooler'})`,
      nodeId: findNodeId(['vision_head', 'vision_post_norm']),
      component: 'head',
      summary: `Applies final normalization over [B, N_tok, ${Dv}] and outputs ${vis?.head_type === 'classifier' ? `${vis.num_labels ?? 'K'} class logits` : vis?.head_type === 'projection' ? `${vis.projection_dim ?? Dv}-d contrastive embedding` : 'pooled visual features'}.`,
      formula: `out = Head(Norm_post(h_vis))`,
      inputShape: `[B, N_tok, ${Dv}]`,
      outputShape: vis?.num_labels ? `[B, ${vis.num_labels}]` : `[B, ${vis?.projection_dim ?? Dv}]`,
      pills: [
        { label: vis?.head_type ?? 'pooler', role: 'vision' },
        { label: `D_v=${Dv}`, role: 'dim' },
      ],
      tensors: collectEvidence(nodes, ['vision_post_norm', 'vision_head']),
      flopsPerToken: null,
      kvCacheBytesPerToken: 0,
      previewMatrix: buildPreviewMatrix('head', 'bidirectional', spec),
    })
  }

  return steps
}
