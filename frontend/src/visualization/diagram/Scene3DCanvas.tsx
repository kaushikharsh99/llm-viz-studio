import { useEffect, useRef, useState, useMemo, useCallback } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import type { ArchSpec } from '../../engine/spec'
import type { DetailPreset, DiagramLayout, LayoutedNode } from '../../engine/semantic/types'
import {
  DEFAULT_FLOW_PROMPT,
  tokenizePrompt,
  type FlowAnimationKind,
  type FlowStage,
  type FlowToken,
  type VisionPatchGrid,
} from '../../engine/semantic/flowSimulation'
import { resolveMaskMode, visibleTensorNodes } from '../../engine/semantic/tensorScene'
import { fmtParams } from '../../shared/model-metadata/types'
import {
  ROLE_PALETTES,
  ResourceRegistry,
  buildAttentionHeadFanoutModel,
  buildClsRegisterCrystalModel,
  buildDimensionCallipersGroup,
  buildEmbeddingLutBedModel,
  buildGhostLayerStackModel,
  buildLayerBayFrame,
  buildMoeRouterManifoldModel,
  buildNormStripModel,
  buildOrthogonalConduitTube,
  buildOutputLogitHistogramModel,
  buildRingOpModel,
  buildRopeHelixModel,
  buildSoftmaxTerrainModel,
  buildSpatialMergerFunnelModel,
  buildTensorSlabModel,
  buildTokenStreamAndTokenizerModel,
  buildVisionImagePatchifyModel,
  classifyExtendedRole,
  resolveBlockDimensions,
  type SceneModelAnimHandle,
  type SoftmaxTerrainMetadata,
  type TokenDisplayItem,
  type VisionGridDisplay,
} from './scene3dModels'

export type { FlowStage, FlowToken, VisionPatchGrid }

export interface Scene3DCanvasProps {
  layout: DiagramLayout
  spec: ArchSpec
  preset: DetailPreset
  selectedLayer: number
  selectedVisionLayer?: number
  selectedNodeId: string | null
  onSelectNode: (id: string | null) => void
  flowTimeline: FlowStage[]
  flowTokens: FlowToken[]
  visionGrid?: VisionPatchGrid | null
  activeStageIndex: number
  isPlaying: boolean
  followCamera: boolean
  playbackSpeed: number
  resetTrigger?: number
  focusTrigger?: number
  onRegisterCapturePng?: (fn: (() => Promise<Blob | null>) | null) => void
}

interface HoverTooltipData {
  nodeId: string
  label: string
  role: string
  shape: string
  dataflow: string
  params: string | null
  formula: string | null
  cellProvenance?: {
    pair: string
    status: string
    isMasked: boolean
  }
  x: number
  y: number
}

interface FloatingLabelEntry {
  nodeId: string
  worldPos: THREE.Vector3
  title: string
  dimBadge: string | null
  roleColor: string
  priority: number
}

interface StageWalkthroughGuide {
  summary: string
  flowPills: Array<{ text: string; bg: string; fg: string }>
}

function describeFlowStageGuide(stage: FlowStage): StageWalkthroughGuide {
  const kind = stage.animationKind
  const pill = (text: string, role: 'act' | 'w' | 'agg' | 'vis' | 'adp') => {
    if (role === 'w') return { text, bg: '#e0e7ff', fg: '#3730a3' }
    if (role === 'act') return { text, bg: '#d1fae5', fg: '#065f46' }
    if (role === 'agg') return { text, bg: '#fef3c7', fg: '#92400e' }
    if (role === 'vis') return { text, bg: '#ede9fe', fg: '#5b21b6' }
    return { text, bg: '#fce7f3', fg: '#9d174d' }
  }
  switch (kind) {
    case 'tokens':
      return {
        summary: 'Splits your prompt into integer token IDs. Each column in the model corresponds to one token position.',
        flowPills: [pill('Text', 'act'), pill('Tokenizer', 'agg'), pill('Token IDs [S]', 'act')],
      }
    case 'embed':
      return {
        summary: 'Looks up each token ID as a row in the learned Embedding matrix, turning integers into dense float vectors.',
        flowPills: [pill('Token IDs', 'act'), pill('W_embed [V x H]', 'w'), pill('Residual [S, H]', 'act')],
      }
    case 'patchify':
      return {
        summary: 'Slices the RGB image into non-overlapping patches and projects each patch into a vision embedding vector.',
        flowPills: [pill('RGB Image', 'vis'), pill('Conv Patchify', 'w'), pill('Patch Tokens', 'vis')],
      }
    case 'norm':
      return {
        summary: 'Normalizes each token vector to stable variance and rescales by learned gamma weights before the next layer.',
        flowPills: [pill('Residual [S, H]', 'act'), pill('RMS / LayerNorm', 'agg'), pill('Normalized [S, H]', 'act')],
      }
    case 'qkv':
      return {
        summary: 'Multiplies each token by learned Q, K, and V weight matrices across parallel attention heads.',
        flowPills: [pill('X [S, H]', 'act'), pill('W_Q / W_K / W_V', 'w'), pill('Heads [H, S, d]', 'act')],
      }
    case 'rope':
      return {
        summary: 'Rotates pairs of Q and K dimensions by position-dependent angles so attention encodes relative distance.',
        flowPills: [pill('Q, K', 'act'), pill('RoPE Phase', 'vis'), pill('Rotated Q, K', 'act')],
      }
    case 'softmax':
      return {
        summary: 'Computes Q dot K similarity scores, applies the attention mask, normalizes rows to probabilities, and mixes V.',
        flowPills: [pill('Q dot K^T', 'agg'), pill('Mask + Softmax', 'agg'), pill('Weighted V', 'act')],
      }
    case 'swiglu':
      return {
        summary: 'Expands each token independently into a wider hidden space, applies a smooth nonlinear gate, and projects back.',
        flowPills: [pill('X [S, H]', 'act'), pill('Gate / Up MLP', 'w'), pill('Down Proj [S, H]', 'act')],
      }
    case 'moe':
      return {
        summary: 'A router scores every expert per token and sends each token only through its top-k active expert FFNs.',
        flowPills: [pill('Router Gate', 'agg'), pill('Top-k Experts', 'w'), pill('Weighted Sum', 'act')],
      }
    case 'merger':
      return {
        summary: 'Compresses spatial groups of vision patch tokens and projects them into the text decoder hidden dimension.',
        flowPills: [pill('Vision Tokens', 'vis'), pill('Spatial Merger', 'adp'), pill('Text Space', 'act')],
      }
    case 'residual':
      return {
        summary: 'Adds the layer update directly back onto the bypass residual stream so gradients and features flow cleanly.',
        flowPills: [pill('Bypass Stream', 'act'), pill('+ Layer Delta', 'agg'), pill('Updated Residual', 'act')],
      }
    case 'logits':
      return {
        summary: 'Projects the final hidden vector across the entire vocabulary to produce next-token probabilities.',
        flowPills: [pill('Final Hidden', 'act'), pill('LM Head [V x H]', 'w'), pill('Next Token Prob', 'act')],
      }
    default:
      return {
        summary: stage.subtitle || 'Transforms the active tensor representation along the forward pass.',
        flowPills: [pill('Input Tensor', 'act'), pill('Layer Op', 'w'), pill('Output Tensor', 'act')],
      }
  }
}

interface AnimatedConduit {
  curve: THREE.Curve<THREE.Vector3>
  material: THREE.MeshStandardMaterial
  baseColor: string
  fromId: string
  toId: string
  packets: Array<{ mesh: THREE.Mesh; offset: number }>
}

const SMALL_VECTOR_KINDS = new Set([
  'q_norm',
  'k_norm',
  'qk_norm',
  'mla_norm',
  'vision_layerscale',
  'cross_gate',
  'vision_cls_reg',
])

function checkWebGLSupport(): boolean {
  if (typeof document === 'undefined') return false
  try {
    const testCanvas = document.createElement('canvas')
    const gl = testCanvas.getContext('webgl2') || testCanvas.getContext('webgl')
    return Boolean(gl)
  } catch {
    return false
  }
}

function formatNodeShape(node: LayoutedNode): string {
  if (node.shape_str) return node.shape_str
  const tShape = node.tensors?.[0]?.shape
  if (tShape && tShape.length > 0) return `[${tShape.join(' x ')}]`
  if (node.out_dim != null && node.in_dim != null) return `[${node.out_dim} x ${node.in_dim}]`
  if (node.out_dim != null) return `[${node.out_dim}]`
  return node.sublabel || 'Activation tensor'
}

function formatNodeDataflow(node: LayoutedNode): string {
  if (node.in_dim != null && node.out_dim != null) {
    return `${node.in_dim} -> ${node.out_dim}`
  }
  if (node.sublabel) return node.sublabel
  return 'Residual stream flow'
}

type StreamKind = 'vision' | 'cross' | 'text'

function classifyNodeStream(node: LayoutedNode): StreamKind {
  if (node.id.includes('cross_') || node.kind === 'cross_attention') return 'cross'
  if (node.component === 'vision' || node.id.startsWith('vision_') || node.kind === 'softmax_bidir_op') {
    return 'vision'
  }
  return 'text'
}

function classifyStageStream(stage: FlowStage): StreamKind {
  if (stage.id.includes('cross') || stage.attentionMatrix?.mask === 'cross_attention') return 'cross'
  if (
    stage.role === 'vision' ||
    stage.id.startsWith('vision_') ||
    stage.attentionMatrix?.mask === 'bidirectional' ||
    stage.attentionMatrix?.mask === 'windowed'
  ) {
    return 'vision'
  }
  return 'text'
}

function buildFloatingDimBadge(
  node: LayoutedNode,
  spec: ArchSpec,
  preset: DetailPreset,
  selectedLayer: number,
  selectedVisionLayer?: number,
): string | null {
  if (preset < 3) return null
  if (node.shape_str) return node.shape_str
  if (node.kind === 'attn_scores' || node.kind === 'softmax_op' || node.kind === 'softmax_bidir_op') {
    const stream = classifyNodeStream(node)
    const heads =
      stream === 'vision'
        ? (spec.vision?.attention?.num_heads ?? spec.attention?.num_heads ?? 12)
        : (spec.attention?.num_heads ?? 16)
    const mode = resolveMaskMode(spec, node, {
      preset,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer,
      selectedVisionLayer,
      selectedNodeId: null,
      focusedNodeId: null,
    })
    return `${heads}H | ${mode.replace('_', ' ')}`
  }
  if (node.kind === 'moe' || node.kind === 'moe_router') {
    return spec.moe ? `${spec.moe.experts_per_tok}/${spec.moe.num_experts} experts` : null
  }
  if (node.out_dim != null && node.in_dim != null) {
    return `[${node.out_dim} x ${node.in_dim}]`
  }
  return null
}

function resolveAttentionHeadDim(spec: ArchSpec, isVision: boolean): number {
  if (isVision) return spec.vision?.attention?.head_dim ?? 64
  if (spec.attention?.kind === 'MLA' && spec.attention.mla) {
    return spec.attention.mla.qk_nope_head_dim + spec.attention.mla.qk_rope_head_dim
  }
  return spec.attention?.head_dim ?? 64
}

function resolveCalliperAxisLabels(
  node: LayoutedNode,
  spec: ArchSpec,
  tokens: TokenDisplayItem[],
  visionGrid: VisionGridDisplay,
): { x?: string; y?: string; z?: string } {
  const kind = node.kind
  const isVision = classifyNodeStream(node) === 'vision'
  const H = isVision ? (spec.vision?.hidden_size ?? spec.hidden_size) : spec.hidden_size
  const Hq = isVision ? (spec.vision?.attention?.num_heads ?? 12) : (spec.attention?.num_heads ?? 16)
  const Hkv = isVision ? (spec.vision?.attention?.num_kv_heads ?? Hq) : (spec.attention?.num_kv_heads ?? Hq)
  const headDim = resolveAttentionHeadDim(spec, isVision)
  const seqLen = isVision ? visionGrid.numPatches : Math.max(1, tokens.length)

  const mergedTok = Math.max(
    1,
    Math.floor(visionGrid.numPatches / Math.max(1, visionGrid.spatialMergeSize * visionGrid.spatialMergeSize)),
  )

  if (kind === 'embedding' || kind === 'lm_head') {
    const vocabTag = spec.vocab_size != null ? `V=${spec.vocab_size.toLocaleString()}` : 'V'
    return { x: vocabTag, y: `S=${seqLen}`, z: `H=${H}` }
  }
  if (kind === 'attn_scores' || kind === 'softmax_op' || kind === 'softmax_bidir_op') {
    const isCross = classifyNodeStream(node) === 'cross'
    return {
      x: isCross ? `K=${mergedTok} vis` : `K=${seqLen}`,
      y: 'p in [0,1]',
      z: `Q=${seqLen} (${Hq}H, d=${headDim})`,
    }
  }
  if (kind === 'qkv_fused' || kind === 'vision_qkv_fused') {
    return {
      x: `out=${node.out_dim ?? (Hq + 2 * Hkv) * headDim}`,
      y: `in=${node.in_dim ?? H}`,
      z: `${Hq}Q/${Hkv}KV x d=${headDim}`,
    }
  }
  if (kind === 'q_proj' || kind === 'k_proj' || kind === 'v_proj') {
    const heads = kind === 'k_proj' || kind === 'v_proj' ? Hkv : Hq
    return {
      x: `out=${node.out_dim ?? heads * headDim}`,
      y: `in=${node.in_dim ?? H}`,
      z: `${heads}H x d=${headDim}`,
    }
  }
  if (kind === 'o_proj') {
    const vDim =
      !isVision && spec.attention?.kind === 'MLA' && spec.attention.mla
        ? spec.attention.mla.v_head_dim
        : headDim
    return { x: `H=${H}`, y: `in=${node.in_dim ?? Hq * vDim}`, z: `${Hq}H` }
  }
  if (kind === 'moe_router') {
    return {
      x: `out=${node.out_dim ?? spec.moe?.num_experts ?? 8} exp`,
      y: `in=${node.in_dim ?? H}`,
      z: `top-${spec.moe?.experts_per_tok ?? 2}`,
    }
  }
  if (kind === 'moe' || kind === 'moe_expert_group') {
    return {
      x: `I=${spec.moe?.moe_intermediate_size ?? spec.intermediate_size}`,
      y: `H=${H}`,
      z: `${spec.moe?.experts_per_tok ?? 2}/${spec.moe?.num_experts ?? 8} exp`,
    }
  }
  if (kind === 'image_input' || kind === 'patch_embed') {
    return {
      x: `${visionGrid.cols}x${visionGrid.rows}`,
      y: `P=${visionGrid.patchSize}`,
      z: `Dv=${spec.vision?.hidden_size ?? H}`,
    }
  }
  if (kind === 'spatial_merge' || kind === 'pixel_unshuffle' || kind === 'avg_pool_2d' || kind === 'projector') {
    const projIn = node.in_dim ?? spec.projector?.in_dim ?? spec.vision?.hidden_size ?? H
    const projOut = node.out_dim ?? spec.projector?.out_dim ?? spec.hidden_size
    const xLabel =
      visionGrid.spatialMergeSize > 1
        ? `${visionGrid.spatialMergeSize}x${visionGrid.spatialMergeSize} merge`
        : (spec.projector?.kind ?? 'projector')
    return {
      x: xLabel,
      y: `${projIn}->${projOut}`,
      z: `${mergedTok} tok`,
    }
  }
  return {
    x: node.out_dim != null ? `out=${node.out_dim}` : `H=${H}`,
    y: node.in_dim != null ? `in=${node.in_dim}` : `S=${seqLen}`,
    z: `H=${H}`,
  }
}

/**
 * Computes a cohesive, orthogonal bbycroft-inspired 3D architectural layout:
 * - Tight vertical central residual spine(s) (dual-tower Vision + Text for VLMs)
 * - Structured orthogonal Attention / FFN / MoE / Projector wings beside their spine anchors
 * - Zero overlapping double-decker Softmax blocks, zero giant whitespace voids
 */
function computeArchitectural3DLayout(
  layout: DiagramLayout,
  visibleNodes: LayoutedNode[],
  dimsMap: Map<string, { width: number; height: number; depth: number; zOffset: number }>,
): Map<string, THREE.Vector3> {
  const positions = new Map<string, THREE.Vector3>()
  const insetChildIds = new Set<string>()
  for (const inset of layout.magnifiedInsets ?? []) {
    for (const ch of inset.children) insetChildIds.add(ch.id)
  }

  const spineNodes = visibleNodes.filter(n => !insetChildIds.has(n.id))
  const isVisionSpine = (n: LayoutedNode) =>
    n.component === 'vision' || n.id.startsWith('vision_') || n.kind === 'image_input' || n.kind === 'patch_embed'
  const isProjectorSpine = (n: LayoutedNode) =>
    n.component === 'projector' ||
    n.kind === 'projector' ||
    n.kind === 'spatial_merge' ||
    n.kind === 'pixel_unshuffle' ||
    n.kind === 'avg_pool_2d'

  const visionSpine = spineNodes.filter(n => isVisionSpine(n) && !isProjectorSpine(n))
  const projectorSpine = spineNodes.filter(n => isProjectorSpine(n))
  const textSpine = spineNodes.filter(n => !isVisionSpine(n) && !isProjectorSpine(n))
  const isDualTower = visionSpine.length > 0 && textSpine.length > 0

  const placeVerticalSpine = (nodes: LayoutedNode[], xCenter: number, startY = 0) => {
    const ordered = nodes.slice().sort((a, b) => b.y - a.y || a.x - b.x)
    let cursorY = startY
    for (let i = 0; i < ordered.length; i++) {
      const n = ordered[i]
      const d = dimsMap.get(n.id) ?? { width: 5, height: 1.8, depth: 2.4, zOffset: 0 }
      const extraGap =
        n.kind === 'embedding' || n.kind === 'lm_head' || n.kind === 'patch_embed' ? 2.2 : 1.55
      if (i > 0) {
        const prevD = dimsMap.get(ordered[i - 1].id) ?? { width: 5, height: 1.8, depth: 2.4, zOffset: 0 }
        cursorY += prevD.height * 0.5 + d.height * 0.5 + extraGap
      }
      positions.set(n.id, new THREE.Vector3(xCenter, cursorY, 0))
    }
    return cursorY
  }

  if (isDualTower) {
    const visTopY = placeVerticalSpine(visionSpine, -11.5, 0)
    placeVerticalSpine(textSpine, 11.5, 0)
    const projOrdered = projectorSpine.slice().sort((a, b) => b.y - a.y || a.x - b.x)
    projOrdered.forEach((n, idx) => {
      const t = projOrdered.length <= 1 ? 0.5 : idx / (projOrdered.length - 1)
      const px = -5.5 + t * 11.0
      const py = visTopY * 0.72 + idx * 1.8
      positions.set(n.id, new THREE.Vector3(px, py, 0))
    })
  } else {
    placeVerticalSpine(spineNodes, 0, 0)
  }

  // Place each MagnifiedInset as a tight, orthogonal 3D wing beside its spine anchor
  for (const inset of layout.magnifiedInsets ?? []) {
    const anchorPos = positions.get(inset.sourceNodeId)
    const anchorD = dimsMap.get(inset.sourceNodeId) ?? { width: 6, height: 1.8, depth: 2.6, zOffset: 0 }
    const basePos = anchorPos ? anchorPos.clone() : new THREE.Vector3(0, 0, 0)
    const dir = isDualTower && basePos.x < -1 ? -1 : 1
    const wingStart = basePos.x + dir * (anchorD.width * 0.5 + 5.8)

    if (inset.kind === 'attention' || inset.kind === 'vision_attention' || inset.kind === 'cross_attention') {
      const col1X = wingStart
      const col2X = wingStart + dir * 8.2
      const col3X = wingStart + dir * 15.2
      let extraIdx = 0
      for (const ch of inset.children) {
        const k = ch.kind
        if (k === 'q_proj') {
          positions.set(ch.id, new THREE.Vector3(col1X, basePos.y - 1.2, 3.8))
        } else if (k === 'k_proj') {
          positions.set(ch.id, new THREE.Vector3(col1X, basePos.y - 1.2, 0))
        } else if (k === 'v_proj') {
          positions.set(ch.id, new THREE.Vector3(col1X, basePos.y - 1.2, -3.8))
        } else if (k === 'qkv_fused' || k === 'vision_qkv_fused') {
          positions.set(ch.id, new THREE.Vector3(col1X, basePos.y - 1.0, 0))
        } else if (k === 'mla_latent' || k === 'mla_norm') {
          positions.set(ch.id, new THREE.Vector3(col1X, basePos.y - 2.8 + extraIdx * 1.6, -2.4))
          extraIdx += 1
        } else if (k === 'q_norm' || k === 'k_norm' || k === 'qk_norm') {
          positions.set(ch.id, new THREE.Vector3(col1X + dir * 4.2, basePos.y + 0.6, 2.2))
        } else if (k === 'rope_op' || k === 'rope_2d_op' || k === 'mrope_op' || k === 'decoupled_rope') {
          positions.set(ch.id, new THREE.Vector3(col1X + dir * 4.2, basePos.y - 1.4, 2.2))
        } else if (k === 'attn_scores') {
          positions.set(ch.id, new THREE.Vector3(col2X, basePos.y - 0.6, 3.2))
        } else if (k === 'softmax_op' || k === 'softmax_bidir_op') {
          positions.set(ch.id, new THREE.Vector3(col2X, basePos.y - 0.6, -3.0))
        } else if (k === 'attn_context') {
          positions.set(ch.id, new THREE.Vector3(col2X + dir * 4.4, basePos.y + 1.8, 0))
        } else if (k === 'o_proj' || k === 'cross_gate') {
          positions.set(ch.id, new THREE.Vector3(col3X, basePos.y + 2.0, 0))
        } else {
          positions.set(ch.id, new THREE.Vector3(col2X, basePos.y + 2.6 + extraIdx * 2.0, 0))
          extraIdx += 1
        }
      }
    } else if (inset.kind === 'ffn' || inset.kind === 'vision_ffn') {
      const col1X = wingStart
      const col2X = wingStart + dir * 7.6
      const col3X = wingStart + dir * 13.8
      let extraIdx = 0
      for (const ch of inset.children) {
        const k = ch.kind
        if (k === 'gate_proj') {
          positions.set(ch.id, new THREE.Vector3(col1X, basePos.y - 0.8, 2.8))
        } else if (k === 'up_proj') {
          positions.set(ch.id, new THREE.Vector3(col1X, basePos.y - 0.8, -2.8))
        } else if (k === 'fc1' || k === 'gate_up_fused') {
          positions.set(ch.id, new THREE.Vector3(col1X, basePos.y - 0.6, 0))
        } else if (k === 'act_op') {
          positions.set(ch.id, new THREE.Vector3(col2X, basePos.y + 0.2, 1.8))
        } else if (k === 'hadamard_op') {
          positions.set(ch.id, new THREE.Vector3(col2X, basePos.y + 0.2, -1.6))
        } else if (k === 'down_proj' || k === 'fc2') {
          positions.set(ch.id, new THREE.Vector3(col3X, basePos.y + 1.2, 0))
        } else {
          positions.set(ch.id, new THREE.Vector3(col2X, basePos.y + 2.4 + extraIdx * 1.9, 0))
          extraIdx += 1
        }
      }
    } else if (inset.kind === 'moe') {
      const col1X = wingStart
      const col2X = wingStart + dir * 8.4
      let extraIdx = 0
      for (const ch of inset.children) {
        const k = ch.kind
        if (k === 'moe_router') {
          positions.set(ch.id, new THREE.Vector3(col1X, basePos.y - 1.2, 0))
        } else if (k === 'moe_expert_group' || k === 'moe_expert') {
          positions.set(ch.id, new THREE.Vector3(col2X, basePos.y + 0.6, 0))
        } else if (k === 'moe_shared') {
          positions.set(ch.id, new THREE.Vector3(col2X, basePos.y + 0.6, 4.6))
        } else {
          positions.set(ch.id, new THREE.Vector3(col2X, basePos.y + 2.6 + extraIdx * 2.0, 0))
          extraIdx += 1
        }
      }
    } else {
      // Projector or generic inset: clean stepped horizontal/vertical chain
      const ordered = inset.children.slice().sort((a, b) => b.y - a.y || a.x - b.x)
      ordered.forEach((ch, idx) => {
        positions.set(ch.id, new THREE.Vector3(wingStart + dir * (idx * 5.2), basePos.y + idx * 1.2, 0))
      })
    }
  }

  return positions
}

export function Scene3DCanvas({
  layout,
  spec,
  preset,
  selectedLayer,
  selectedVisionLayer,
  selectedNodeId,
  onSelectNode,
  flowTimeline,
  flowTokens,
  visionGrid,
  activeStageIndex,
  isPlaying,
  followCamera,
  playbackSpeed,
  resetTrigger = 0,
  focusTrigger = 0,
  onRegisterCapturePng,
}: Scene3DCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const labelOverlayRef = useRef<HTMLDivElement | null>(null)
  const stageHudRef = useRef<HTMLDivElement | null>(null)
  const [webglUnavailable, setWebglUnavailable] = useState(false)
  const [contextLost, setContextLost] = useState(false)
  const [tooltip, setTooltip] = useState<HoverTooltipData | null>(null)

  const activeStage = flowTimeline[Math.max(0, Math.min(flowTimeline.length - 1, activeStageIndex))] ?? null

  // Keep latest reactive props in refs for the 60fps animation loop without rebuilding the WebGL scene
  const animStateRef = useRef({
    activeStage,
    activeStageIndex,
    selectedNodeId,
    isPlaying,
    followCamera,
    playbackSpeed,
    flowTokens,
  })
  animStateRef.current = {
    activeStage,
    activeStageIndex,
    selectedNodeId,
    isPlaying,
    followCamera,
    playbackSpeed,
    flowTokens,
  }

  const onSelectNodeRef = useRef(onSelectNode)
  onSelectNodeRef.current = onSelectNode
  const onRegisterCapturePngRef = useRef(onRegisterCapturePng)
  onRegisterCapturePngRef.current = onRegisterCapturePng

  // Camera control & yield state
  const cameraRefs = useRef<{
    camera: THREE.PerspectiveCamera | null
    controls: OrbitControls | null
    defaultPos: THREE.Vector3
    defaultTarget: THREE.Vector3
    lerpTargetPos: THREE.Vector3 | null
    lerpTargetLook: THREE.Vector3 | null
    userOverrideUntil: number
    isDragging: boolean
    forceLerp: boolean
  }>({
    camera: null,
    controls: null,
    defaultPos: new THREE.Vector3(24, 14, 46),
    defaultTarget: new THREE.Vector3(0, 0, 0),
    lerpTargetPos: null,
    lerpTargetLook: null,
    userOverrideUntil: 0,
    isDragging: false,
    forceLerp: false,
  })
  const prevFollowCameraRef = useRef(followCamera)
  const prevIsPlayingRef = useRef(isPlaying)

  const nodePositionsRef = useRef<Map<string, THREE.Vector3>>(new Map())
  const nodeDimsRef = useRef<Map<string, { width: number; height: number; depth: number }>>(new Map())
  const handlesRef = useRef<SceneModelAnimHandle[]>([])
  const focusTriggerRef = useRef(focusTrigger)
  focusTriggerRef.current = focusTrigger
  const prevFocusTriggerRef = useRef(focusTrigger)
  const prevResetTriggerRef = useRef(resetTrigger)

  // Normalized token display list (consistent with flowSimulation DEFAULT_FLOW_PROMPT fallback)
  const displayTokens: TokenDisplayItem[] = useMemo(() => {
    const src =
      flowTokens && flowTokens.length > 0
        ? flowTokens
        : tokenizePrompt(DEFAULT_FLOW_PROMPT, spec)
    return src.map(t => ({ index: t.index, text: t.text, tokenId: t.tokenId }))
  }, [flowTokens, spec])

  const displayVisionGrid: VisionGridDisplay = useMemo(() => {
    if (visionGrid) return visionGrid
    const p = spec.vision?.patch_size ?? 14
    const img = typeof spec.vision?.image_size === 'number' ? spec.vision.image_size : 224
    const side = Math.max(4, Math.min(16, Math.round(img / Math.max(1, p))))
    return {
      rows: side,
      cols: side,
      patchSize: p,
      numPatches: spec.vision?.num_patches ?? side * side,
      hasCls: spec.vision?.has_cls_token ?? false,
      numRegisters: spec.vision?.num_register_tokens ?? 0,
      spatialMergeSize: spec.projector?.spatial_merge_size ?? 2,
    }
  }, [visionGrid, spec])

  const displayTokensRef = useRef(displayTokens)
  displayTokensRef.current = displayTokens
  const displayVisionGridRef = useRef(displayVisionGrid)
  displayVisionGridRef.current = displayVisionGrid

  // Compute target camera goal above and zoomed into target working block(s)
  const focusCameraOnTargetIds = useCallback(
    (targetIds: string[], opts?: { immediate?: boolean; zoomClose?: boolean }) => {
      const camState = cameraRefs.current
      if (!camState.camera || !camState.controls) return
      const box = new THREE.Box3()
      let found = 0
      for (const id of targetIds) {
        const p = nodePositionsRef.current.get(id)
        if (!p) continue
        found += 1
        const d = nodeDimsRef.current.get(id) ?? { width: 5, height: 2, depth: 3 }
        const half = new THREE.Vector3(d.width * 0.5, d.height * 0.5, d.depth * 0.5)
        box.expandByPoint(p.clone().sub(half))
        box.expandByPoint(p.clone().add(half))
      }
      if (found === 0 || box.isEmpty()) return
      const center = new THREE.Vector3()
      const boxSize = new THREE.Vector3()
      box.getCenter(center)
      box.getSize(boxSize)

      const radius = Math.max(2.6, boxSize.length() * 0.44)
      const dist = opts?.zoomClose
        ? Math.max(7.0, Math.min(17.5, radius * 1.48))
        : Math.max(8.8, Math.min(21, radius * 1.65))
      // Crisp front-3/4 elevated angle showing front matrix faces, top faces, and Z-stacked heads
      const offset = new THREE.Vector3(dist * 0.42, dist * 0.36, dist * 0.92)
      // Pan camera look-at slightly left and down in view space so hero cluster sits
      // clear of both the top-left walkthrough guide card and bottom-left role legend pill.
      const viewForward = offset.clone().negate().normalize()
      const viewRight = new THREE.Vector3().crossVectors(viewForward, new THREE.Vector3(0, 1, 0)).normalize()
      const viewUp = new THREE.Vector3().crossVectors(viewRight, viewForward).normalize()
      const hudClearShift = viewRight
        .multiplyScalar(-dist * 0.16)
        .add(viewUp.multiplyScalar(-dist * 0.04))
      const lookCenter = center.clone().add(hudClearShift)
      const goalPos = lookCenter.clone().add(offset)
      if (opts?.immediate) {
        camState.camera.position.copy(goalPos)
        camState.controls.target.copy(lookCenter)
        camState.controls.update()
        camState.lerpTargetPos = null
        camState.lerpTargetLook = null
      } else {
        camState.lerpTargetLook = lookCenter
        camState.lerpTargetPos = goalPos
      }
    },
    [],
  )

  // Trigger camera reset when resetTrigger increments (works even when followCamera is disabled)
  useEffect(() => {
    if (resetTrigger === 0 || resetTrigger === prevResetTriggerRef.current) {
      prevResetTriggerRef.current = resetTrigger
      return
    }
    prevResetTriggerRef.current = resetTrigger
    const camState = cameraRefs.current
    camState.userOverrideUntil = 0
    camState.forceLerp = true
    camState.lerpTargetPos = camState.defaultPos.clone()
    camState.lerpTargetLook = camState.defaultTarget.clone()
  }, [resetTrigger])

  // Follow activeStage reliably during playback & when Play or Follow Camera is enabled
  useEffect(() => {
    const justEnabledFollow = followCamera && !prevFollowCameraRef.current
    const justStartedPlaying = isPlaying && !prevIsPlayingRef.current
    prevFollowCameraRef.current = followCamera
    prevIsPlayingRef.current = isPlaying

    const camState = cameraRefs.current
    if (!followCamera) {
      if (!camState.forceLerp) {
        camState.lerpTargetPos = null
        camState.lerpTargetLook = null
      }
      return
    }
    if (justEnabledFollow || justStartedPlaying) {
      camState.userOverrideUntil = 0
    }
    if (camState.isDragging || performance.now() < camState.userOverrideUntil) {
      return
    }
    if (activeStage?.targetNodeIds?.length) {
      const posMap = nodePositionsRef.current
      const primary = activeStage.targetNodeIds.filter(id => posMap.has(id))
      let targets = primary
      if (primary.length <= 1) {
        const connected = [
          ...(activeStage.edgeFlowFromIds ?? []),
          ...(activeStage.edgeFlowToIds ?? []),
        ].filter(id => posMap.has(id))
        if (connected.length > 0) {
          targets = Array.from(new Set([...primary, ...connected.slice(0, 2)]))
        }
      }
      if (targets.length > 0) {
        focusCameraOnTargetIds(targets, { zoomClose: true })
      }
    }
  }, [followCamera, isPlaying, activeStage, focusCameraOnTargetIds])

  // Explicit walkthrough focus bump (Start / Next / Prev / Chip click): only runs when focusTrigger increments
  useEffect(() => {
    if (focusTrigger === 0 || focusTrigger === prevFocusTriggerRef.current) {
      prevFocusTriggerRef.current = focusTrigger
      return
    }
    prevFocusTriggerRef.current = focusTrigger
    const camState = cameraRefs.current
    camState.userOverrideUntil = 0
    camState.forceLerp = true
    const posMap = nodePositionsRef.current
    const stageIds = (activeStage?.targetNodeIds ?? []).filter(id => posMap.has(id))
    const isMacroSelection = Boolean(
      selectedNodeId &&
        (selectedNodeId.endsWith('_attention') ||
          selectedNodeId.endsWith('_ffn') ||
          selectedNodeId.endsWith('_moe') ||
          selectedNodeId.endsWith('_block') ||
          selectedNodeId === 'vision_projector'),
    )
    let targets: string[] = []
    if (selectedNodeId && posMap.has(selectedNodeId)) {
      targets = isMacroSelection && stageIds.length > 0 ? Array.from(new Set([selectedNodeId, ...stageIds])) : [selectedNodeId]
    } else if (stageIds.length > 0) {
      targets = stageIds
    }
    if (targets.length > 0) {
      focusCameraOnTargetIds(targets, { zoomClose: true })
    }
  }, [focusTrigger, activeStage, selectedNodeId, focusCameraOnTargetIds])

  const defaultAttentionByStream = useMemo(() => {
    const map: Partial<Record<StreamKind, FlowStage['attentionMatrix']>> = {}
    for (const s of flowTimeline) {
      if (!s.attentionMatrix) continue
      const stream = classifyStageStream(s)
      if (!map[stream]) map[stream] = s.attentionMatrix
    }
    return map
  }, [flowTimeline])
  const defaultMoeRouting = useMemo(
    () => flowTimeline.find(s => s.moeRouting)?.moeRouting,
    [flowTimeline],
  )
  const defaultPredictions = useMemo(
    () => flowTimeline.find(s => s.topPredictions?.length)?.topPredictions ?? [],
    [flowTimeline],
  )

  // Update dynamic model data (Softmax terrain per stream, MoE routing, output predictions, embedding rows)
  useEffect(() => {
    const activeStream = activeStage ? classifyStageStream(activeStage) : null
    const routing = activeStage?.moeRouting ?? defaultMoeRouting
    const preds = activeStage?.topPredictions ?? defaultPredictions
    for (const h of handlesRef.current) {
      if (h.updateSoftmax) {
        const hStream: StreamKind = h.stream ?? 'text'
        const matrix =
          activeStage?.attentionMatrix && activeStream === hStream
            ? activeStage.attentionMatrix
            : defaultAttentionByStream[hStream]
        if (matrix) {
          h.updateSoftmax(matrix, -1)
        }
      }
      if (routing && h.updateMoe) {
        h.updateMoe(routing)
      }
      if (preds.length > 0 && h.updatePredictions) {
        h.updatePredictions(preds)
      }
      if (h.updateTokens) {
        h.updateTokens(displayTokens)
      }
      if (h.updateEmbedRows) {
        h.updateEmbedRows(displayTokens)
      }
      if (h.updateVisionGrid) {
        h.updateVisionGrid(displayVisionGrid)
      }
    }
  }, [activeStage, defaultAttentionByStream, defaultMoeRouting, defaultPredictions, displayTokens, displayVisionGrid])

  // Build and manage WebGL2 scene lifecycle
  useEffect(() => {
    const container = containerRef.current
    if (!container) return

    if (!checkWebGLSupport()) {
      setWebglUnavailable(true)
      return
    }
    setWebglUnavailable(false)

    let renderer: THREE.WebGLRenderer
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: false,
        powerPreference: 'high-performance',
      })
    } catch {
      setWebglUnavailable(true)
      return
    }

    const rect = container.getBoundingClientRect()
    const initW = Math.max(320, Math.floor(rect.width))
    const initH = Math.max(260, Math.floor(rect.height))
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    renderer.setSize(initW, initH)
    renderer.setClearColor('#f8fafc', 1)
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    renderer.toneMappingExposure = 1.06
    renderer.domElement.style.display = 'block'
    renderer.domElement.style.width = '100%'
    renderer.domElement.style.height = '100%'
    container.appendChild(renderer.domElement)

    const scene = new THREE.Scene()
    scene.fog = new THREE.FogExp2('#f8fafc', 0.002)

    const camera = new THREE.PerspectiveCamera(42, initW / initH, 0.1, 800)
    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.075
    controls.minDistance = 6
    controls.maxDistance = 180
    controls.maxPolarAngle = Math.PI * 0.92

    // Immediately yield camera auto-follow whenever the user orbits or zooms
    const onControlStart = () => {
      cameraRefs.current.isDragging = true
      cameraRefs.current.forceLerp = false
      cameraRefs.current.userOverrideUntil = performance.now() + 4500
      cameraRefs.current.lerpTargetPos = null
      cameraRefs.current.lerpTargetLook = null
    }
    const onControlEnd = () => {
      cameraRefs.current.isDragging = false
      cameraRefs.current.userOverrideUntil = performance.now() + 4500
    }
    controls.addEventListener('start', onControlStart)
    controls.addEventListener('end', onControlEnd)

    const onContextLost = (e: Event) => {
      e.preventDefault()
      setContextLost(true)
    }
    const onContextRestored = () => {
      setContextLost(false)
    }
    renderer.domElement.addEventListener('webglcontextlost', onContextLost)
    renderer.domElement.addEventListener('webglcontextrestored', onContextRestored)
    setContextLost(false)

    // Bright 3-Point Studio Lighting for Light 3D Scene
    const ambient = new THREE.AmbientLight('#ffffff', 1.15)
    const hemi = new THREE.HemisphereLight('#ffffff', '#cbd5e1', 0.95)
    const keyLight = new THREE.DirectionalLight('#ffffff', 1.25)
    keyLight.position.set(28, 44, 38)
    const fillLight = new THREE.DirectionalLight('#e0f2fe', 0.55)
    fillLight.position.set(-32, -16, 26)
    const rimLight = new THREE.DirectionalLight('#ede9fe', 0.45)
    rimLight.position.set(0, 18, -36)
    scene.add(ambient, hemi, keyLight, fillLight, rimLight)

    const reg = new ResourceRegistry()
    const handles: SceneModelAnimHandle[] = []
    const interactiveMeshes: THREE.Object3D[] = []
    const nodePositions = new Map<string, THREE.Vector3>()
    const nodeDims = new Map<string, { width: number; height: number; depth: number }>()
    const floatingLabels: FloatingLabelEntry[] = []

    // Subtle architectural reference grid beneath the model
    const rawNodes = visibleTensorNodes(layout)
    const activeTargetSet = new Set(activeStage?.targetNodeIds ?? [])
    const visibleNodes = rawNodes.filter(n => {
      if (preset === 1 && SMALL_VECTOR_KINDS.has(n.kind) && n.id !== selectedNodeId && !activeTargetSet.has(n.id)) {
        return false
      }
      return true
    })

    const initTokens = displayTokensRef.current
    const initVisionGrid = displayVisionGridRef.current

    // Pre-compute dimensions & cohesive 3D architectural positions
    const dimsMap = new Map<string, { width: number; height: number; depth: number; zOffset: number }>()
    for (const node of visibleNodes) {
      dimsMap.set(node.id, resolveBlockDimensions(node, spec, preset))
    }
    const layoutPositions = computeArchitectural3DLayout(layout, visibleNodes, dimsMap)

    // Build 3D models per node
    const boxBounds = new THREE.Box3()
    const layerBayBounds = new THREE.Box3()
    const tempBox = new THREE.Box3()
    let nodeIdx = 0
    for (const node of visibleNodes) {
      const dims = dimsMap.get(node.id) ?? resolveBlockDimensions(node, spec, preset)
      const pos = layoutPositions.get(node.id) ?? new THREE.Vector3(0, nodeIdx * 2.5, 0)
      nodePositions.set(node.id, pos)
      nodeDims.set(node.id, dims)

      let handle: SceneModelAnimHandle
      const kind = node.kind
      const isVisionNode = classifyNodeStream(node) === 'vision'
      const nodeHiddenSize = isVisionNode ? (spec.vision?.hidden_size ?? spec.hidden_size) : spec.hidden_size
      const nodeSeqLen = isVisionNode ? initVisionGrid.numPatches : Math.max(1, initTokens.length)
      const curSeed = 100 + nodeIdx * 37
      nodeIdx += 1

      if (kind === 'tokens_io' || kind === 'tokenized_text' || kind === 'sample_input') {
        handle = buildTokenStreamAndTokenizerModel(reg, node.id, node, initTokens, dims.width, dims.height * 1.4, dims.depth)
      } else if (kind === 'embedding') {
        handle = buildEmbeddingLutBedModel(
          reg,
          node.id,
          node,
          initTokens,
          dims.width,
          dims.height,
          dims.depth,
          preset,
          spec.vocab_size,
          nodeHiddenSize,
        )
      } else if (kind === 'image_input' || kind === 'patch_embed') {
        handle = buildVisionImagePatchifyModel(reg, node.id, node, initVisionGrid, dims.width, dims.height, dims.depth, kind === 'patch_embed')
      } else if (kind === 'vision_cls_reg') {
        handle = buildClsRegisterCrystalModel(
          reg,
          node.id,
          node,
          spec.vision?.has_cls_token ?? true,
          spec.vision?.num_register_tokens ?? 0,
          dims.width,
          dims.height,
        )
      } else if (kind === 'rope_op' || kind === 'decoupled_rope') {
        handle = buildRopeHelixModel(reg, node.id, node, 'rope', dims.width, dims.height)
      } else if (kind === 'rope_2d_op') {
        handle = buildRopeHelixModel(reg, node.id, node, 'rope_2d', dims.width, dims.height)
      } else if (kind === 'mrope_op') {
        handle = buildRopeHelixModel(reg, node.id, node, 'mrope', dims.width, dims.height)
      } else if (
        preset >= 2 &&
        (kind === 'q_proj' ||
          kind === 'k_proj' ||
          kind === 'v_proj' ||
          kind === 'qkv_fused' ||
          kind === 'vision_qkv_fused')
      ) {
        const isVision = node.component === 'vision' || node.id.includes('vision_')
        const hq = isVision ? (spec.vision?.attention?.num_heads ?? 12) : (spec.attention?.num_heads ?? 16)
        const hkv = isVision ? (spec.vision?.attention?.num_kv_heads ?? hq) : (spec.attention?.num_kv_heads ?? hq)
        const headDim = resolveAttentionHeadDim(spec, isVision)
        const isKv = kind === 'k_proj' || kind === 'v_proj'
        const isFusedQkv = kind === 'qkv_fused' || kind === 'vision_qkv_fused'
        handle = buildAttentionHeadFanoutModel(
          reg,
          node.id,
          node,
          hq,
          hkv,
          isKv,
          dims.width,
          dims.height,
          dims.depth,
          preset,
          headDim,
          nodeSeqLen,
          isFusedQkv,
        )
      } else if (preset >= 2 && (kind === 'attn_scores' || kind === 'softmax_op' || kind === 'softmax_bidir_op')) {
        const stream = classifyNodeStream(node)
        const mask = resolveMaskMode(spec, node, {
          preset,
          expandedIds: new Set(),
          collapsedIds: new Set(),
          selectedLayer,
          selectedVisionLayer,
          selectedNodeId,
          focusedNodeId: null,
        })
        const initialStreamMatrix =
          activeStage?.attentionMatrix && classifyStageStream(activeStage) === stream
            ? activeStage.attentionMatrix
            : defaultAttentionByStream[stream]
        const headDim = resolveAttentionHeadDim(spec, stream === 'vision')
        const numHeads =
          stream === 'vision'
            ? (spec.vision?.attention?.num_heads ?? 12)
            : (spec.attention?.num_heads ?? 16)
        const defaultStreamLabels =
          stream === 'vision'
            ? Array.from({ length: Math.min(10, initVisionGrid.numPatches) }, (_, idx) => `p${idx}`)
            : initTokens.map(t => t.text)
        handle = buildSoftmaxTerrainModel(
          reg,
          node.id,
          node,
          mask,
          initialStreamMatrix,
          dims.width,
          dims.height,
          dims.depth,
          {
            rowLabels: initialStreamMatrix?.rowLabels ?? defaultStreamLabels,
            colLabels: initialStreamMatrix?.colLabels ?? defaultStreamLabels,
            headDim,
            slidingWindow: spec.attention?.sliding_window ?? null,
            numHeads,
            isRawScores: kind === 'attn_scores',
          },
        )
        handle.stream = stream
      } else if (preset >= 2 && (kind === 'moe' || kind === 'moe_expert_group' || kind === 'moe_router')) {
        handle = buildMoeRouterManifoldModel(
          reg,
          node.id,
          node,
          spec.moe?.num_experts ?? 8,
          spec.moe?.experts_per_tok ?? 2,
          spec.moe?.shared_experts ?? 0,
          activeStage?.moeRouting ?? defaultMoeRouting,
          dims.width,
          dims.height,
          dims.depth,
          preset,
        )
      } else if (
        preset >= 2 &&
        (kind === 'spatial_merge' ||
          kind === 'pixel_unshuffle' ||
          kind === 'avg_pool_2d' ||
          (kind === 'projector' && (spec.projector?.spatial_merge_size ?? 1) > 1))
      ) {
        handle = buildSpatialMergerFunnelModel(
          reg,
          node.id,
          node,
          spec.projector?.spatial_merge_size ?? 2,
          dims.width,
          dims.height * 1.4,
          dims.depth,
          preset,
        )
      } else if (kind.startsWith('residual_add')) {
        handle = buildRingOpModel(reg, node.id, node, 'add', 0.9)
      } else if (kind === 'mm_fusion') {
        handle = buildRingOpModel(reg, node.id, node, 'fusion', 1.25)
      } else if (kind === 'hadamard_op') {
        handle = buildRingOpModel(reg, node.id, node, 'hadamard', 0.85)
      } else if (kind.includes('norm')) {
        handle = buildNormStripModel(reg, node.id, node, dims.width, dims.height, dims.depth, preset, nodeHiddenSize)
      } else {
        const role = classifyExtendedRole(node)
        handle = buildTensorSlabModel(reg, node.id, node, role, dims.width, dims.height, dims.depth, preset, {
          cols: typeof node.in_dim === 'number' ? node.in_dim : nodeHiddenSize,
          rows: typeof node.out_dim === 'number' ? node.out_dim : nodeSeqLen,
          depthCells: nodeSeqLen,
          seed: curSeed,
        })
      }

      const isKeyKind =
        kind === 'tokens_io' ||
        kind === 'embedding' ||
        kind === 'image_input' ||
        kind === 'patch_embed' ||
        kind === 'attention' ||
        kind === 'vision_attention' ||
        kind === 'cross_attention' ||
        kind === 'softmax_op' ||
        kind === 'softmax_bidir_op' ||
        kind === 'ffn' ||
        kind === 'moe' ||
        kind === 'projector' ||
        kind === 'spatial_merge' ||
        kind === 'mm_fusion' ||
        kind === 'lm_head' ||
        kind === 'vision_head'

      if (preset >= 3 || (preset === 2 && (isKeyKind || node.id === selectedNodeId))) {
        const axisLabels = resolveCalliperAxisLabels(node, spec, initTokens, initVisionGrid)
        const accentHex = ROLE_PALETTES[classifyExtendedRole(node)].highlight
        const callipers = buildDimensionCallipersGroup(reg, dims, axisLabels, accentHex)
        handle.group.add(callipers)
        handle.callipersGroup = callipers
      }

      handle.group.position.copy(pos)
      scene.add(handle.group)
      handles.push(handle)
      interactiveMeshes.push(...handle.interactiveMeshes)

      // Perch Output Probability Histogram directly above lm_head / vision_head
      if (kind === 'lm_head' || kind === 'vision_head') {
        const histHandle = buildOutputLogitHistogramModel(
          reg,
          node.id,
          node,
          activeStage?.topPredictions ?? defaultPredictions,
          dims.width * 0.95,
          dims.height * 1.15,
          dims.depth,
        )
        histHandle.group.position.set(pos.x, pos.y + dims.height * 0.72, pos.z)
        scene.add(histHandle.group)
        handles.push(histHandle)
        interactiveMeshes.push(...histHandle.interactiveMeshes)
        nodePositions.set('output_logits', histHandle.group.position.clone())
        tempBox.setFromObject(histHandle.group)
        if (!tempBox.isEmpty()) boxBounds.union(tempBox)
      }

      tempBox.setFromObject(handle.group)
      if (!tempBox.isEmpty()) {
        boxBounds.union(tempBox)
        if (node.id.includes('layer_') && !node.id.includes('embed') && !node.id.includes('lm_head')) {
          layerBayBounds.union(tempBox)
        }
      }

      if (isKeyKind || node.id === selectedNodeId) {
        const rolePalette = ROLE_PALETTES[classifyExtendedRole(node)]
        floatingLabels.push({
          nodeId: node.id,
          worldPos: pos.clone().add(new THREE.Vector3(0, dims.height * 0.5 + 0.62, 0)),
          title: node.label.replace(/\s*\([a-z0-9_]+\)$/i, ''),
          dimBadge: buildFloatingDimBadge(node, spec, preset, selectedLayer, selectedVisionLayer),
          roleColor: rolePalette.base,
          priority: node.id === selectedNodeId ? 10 : isKeyKind ? 3 : 1,
        })
      }
    }

    // Overview Preset 1: Ghost layer stack behind repeated container; Preset 2/3: architectural layer bay frame
    if (preset === 1 && !layerBayBounds.isEmpty() && (layout.repeatedBlockContainer || layout.visionRepeatedBlockContainer)) {
      const rbc = layout.repeatedBlockContainer ?? layout.visionRepeatedBlockContainer!
      const bayCenter = new THREE.Vector3()
      const baySize = new THREE.Vector3()
      layerBayBounds.getCenter(bayCenter)
      layerBayBounds.getSize(baySize)
      const ghostGroup = buildGhostLayerStackModel(
        reg,
        rbc.numLayers,
        Math.min(10, Math.max(5.5, baySize.x * 0.92)),
        Math.min(13, Math.max(6.0, baySize.y * 0.92)),
        2.2,
      )
      ghostGroup.position.set(bayCenter.x, bayCenter.y, bayCenter.z - 2.2)
      scene.add(ghostGroup)
    } else if (preset >= 2 && !layerBayBounds.isEmpty()) {
      const bayLabel =
        spec.modality === 'vision'
          ? `Vision Layer ${selectedVisionLayer ?? 0}`
          : `Layer ${selectedLayer}`
      const bayFrame = buildLayerBayFrame(reg, layerBayBounds, bayLabel, '#94a3b8')
      scene.add(bayFrame)
    }

    // Dataflow Conduits & Residual Bypass Pipes with Orthogonal Bus Routing + Animated Data Packets
    const conduits: AnimatedConduit[] = []
    const incomingAdj = new Map<string, string[]>()
    const registerEdgeAdj = (fromId: string, toId: string) => {
      const list = incomingAdj.get(toId) ?? []
      if (!list.includes(fromId)) list.push(fromId)
      incomingAdj.set(toId, list)
    }
    const packetGeo = reg.trackGeo(new THREE.SphereGeometry(0.2, 10, 10))
    const addOrthoConduit = (
      fromId: string,
      toId: string,
      points: THREE.Vector3[],
      colorHex: string,
      radius: number,
      packetCount = 2,
    ) => {
      registerEdgeAdj(fromId, toId)
      const { mesh, curve, material } = buildOrthogonalConduitTube(reg, points, colorHex, radius, 0.68)
      scene.add(mesh)
      const packets: Array<{ mesh: THREE.Mesh; offset: number }> = []
      for (let i = 0; i < packetCount; i++) {
        const pMat = reg.trackMat(
          new THREE.MeshStandardMaterial({
            color: '#e0f2fe',
            emissive: colorHex,
            emissiveIntensity: 1.4,
            roughness: 0.15,
          }),
        )
        const pMesh = new THREE.Mesh(packetGeo, pMat)
        scene.add(pMesh)
        packets.push({ mesh: pMesh, offset: i / packetCount })
      }
      conduits.push({ curve, material, baseColor: colorHex, fromId, toId, packets })
    }

    for (const edge of layout.spineEdges ?? []) {
      const a = nodePositions.get(edge.fromId)
      const b = nodePositions.get(edge.toId)
      if (!a || !b) continue
      const da = nodeDims.get(edge.fromId) ?? { width: 4, height: 1.5, depth: 2 }
      const db = nodeDims.get(edge.toId) ?? { width: 4, height: 1.5, depth: 2 }
      const p0 = new THREE.Vector3(a.x, a.y + da.height * 0.5, a.z)
      const p1 = new THREE.Vector3(b.x, b.y - db.height * 0.5, b.z)
      if (Math.abs(a.x - b.x) < 0.4) {
        addOrthoConduit(edge.fromId, edge.toId, [p0, p1], '#0284c7', 0.075, 3)
      } else {
        const midY = (p0.y + p1.y) * 0.5
        addOrthoConduit(
          edge.fromId,
          edge.toId,
          [p0, new THREE.Vector3(p0.x, midY, p0.z), new THREE.Vector3(p1.x, midY, p1.z), p1],
          '#0284c7',
          0.072,
          3,
        )
      }
    }
    for (const edge of layout.internalEdges ?? []) {
      const a = nodePositions.get(edge.fromId)
      const b = nodePositions.get(edge.toId)
      if (!a || !b) continue
      const midX = (a.x + b.x) * 0.5
      addOrthoConduit(
        edge.fromId,
        edge.toId,
        [a.clone(), new THREE.Vector3(midX, a.y, a.z), new THREE.Vector3(midX, b.y, b.z), b.clone()],
        '#7c3aed',
        0.052,
        2,
      )
    }
    for (const inset of layout.magnifiedInsets ?? []) {
      const src = nodePositions.get(inset.sourceNodeId)
      if (!src) continue
      const inputs = inset.children.filter(ch => !inset.edges.some(e => e.toId === ch.id))
      for (const ch of inputs) {
        const dst = nodePositions.get(ch.id)
        if (!dst) continue
        const midX = src.x + (dst.x - src.x) * 0.42
        addOrthoConduit(
          inset.sourceNodeId,
          ch.id,
          [src.clone(), new THREE.Vector3(midX, src.y, src.z), new THREE.Vector3(midX, dst.y, dst.z), dst.clone()],
          '#2563eb',
          0.052,
          2,
        )
      }
    }
    // Clean orthogonal residual bypass rails hugging the -X side of each spine
    const residualAdds = visibleNodes.filter(n => n.kind.startsWith('residual_add'))
    for (const addNode of residualAdds) {
      const addPos = nodePositions.get(addNode.id)
      if (!addPos) continue
      const isVis = classifyNodeStream(addNode) === 'vision'
      const normCandidates = visibleNodes.filter(n => {
        const p = nodePositions.get(n.id)
        if (!p || Math.abs(p.x - addPos.x) > 1.5 || p.y >= addPos.y - 0.5) return false
        return classifyNodeStream(n) === (isVis ? 'vision' : 'text') && n.kind.includes('norm')
      })
      normCandidates.sort((a, b) => (nodePositions.get(b.id)?.y ?? 0) - (nodePositions.get(a.id)?.y ?? 0))
      const startNode = normCandidates[0]
      if (!startNode) continue
      const startPos = nodePositions.get(startNode.id)!
      const railX = addPos.x - 5.2
      addOrthoConduit(
        'residual',
        addNode.id,
        [
          new THREE.Vector3(startPos.x, startPos.y - 0.9, startPos.z),
          new THREE.Vector3(railX, startPos.y - 0.9, startPos.z),
          new THREE.Vector3(railX, addPos.y, addPos.z),
          new THREE.Vector3(addPos.x - 0.9, addPos.y, addPos.z),
        ],
        '#059669',
        0.072,
        3,
      )
    }

    // Subtle light studio architectural plinth and baseline guide rails beneath the network
    const center = new THREE.Vector3()
    const size = new THREE.Vector3()
    if (!boxBounds.isEmpty()) {
      boxBounds.getCenter(center)
      boxBounds.getSize(size)
    }
    const plinthY = boxBounds.isEmpty() ? -12 : boxBounds.min.y - 4.2
    const plinthW = Math.max(26, size.x + 12)
    const plinthD = Math.max(16, size.z + 10)
    const plinthGeo = reg.trackGeo(new THREE.BoxGeometry(plinthW, 0.14, plinthD))
    const plinthMat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#eef2f6',
        roughness: 0.92,
        metalness: 0.02,
      }),
    )
    const plinthMesh = new THREE.Mesh(plinthGeo, plinthMat)
    plinthMesh.position.set(center.x, plinthY, center.z)
    scene.add(plinthMesh)

    const plinthEdgesGeo = reg.trackGeo(new THREE.EdgesGeometry(plinthGeo))
    const plinthEdgesMat = reg.trackMat(
      new THREE.LineBasicMaterial({ color: '#cbd5e1', transparent: true, opacity: 0.72 }),
    )
    const plinthEdges = new THREE.LineSegments(plinthEdgesGeo, plinthEdgesMat)
    plinthEdges.position.copy(plinthMesh.position)
    scene.add(plinthEdges)

    const railPoints: THREE.Vector3[] = []
    const railY = plinthY + 0.09
    const halfW = plinthW * 0.48
    const halfD = plinthD * 0.48
    railPoints.push(
      new THREE.Vector3(center.x - halfW, railY, center.z),
      new THREE.Vector3(center.x + halfW, railY, center.z),
      new THREE.Vector3(center.x, railY, center.z - halfD),
      new THREE.Vector3(center.x, railY, center.z + halfD),
    )
    const railGeo = reg.trackGeo(new THREE.BufferGeometry().setFromPoints(railPoints))
    const railMat = reg.trackMat(
      new THREE.LineBasicMaterial({ color: '#cbd5e1', transparent: true, opacity: 0.55 }),
    )
    const railLines = new THREE.LineSegments(railGeo, railMat)
    scene.add(railLines)

    // Exact Geometric Camera Framing (fits 100% of bounding box inside viewport, clear of HUD)
    const fovRad = THREE.MathUtils.degToRad(camera.fov)
    const aspect = Math.max(0.5, initW / initH)
    const tanHalfV = Math.tan(fovRad * 0.5)
    const tanHalfH = tanHalfV * aspect
    const fitV = (size.y * 0.54) / Math.max(0.15, tanHalfV)
    const fitH = (size.x * 0.56) / Math.max(0.15, tanHalfH)
    const fitDist = Math.max(23, Math.max(fitV, fitH) * 1.16 + size.z * 0.52)
    const camDir = new THREE.Vector3(0.34, 0.30, 0.89).normalize()
    const viewForward = camDir.clone().negate()
    const viewRight = new THREE.Vector3().crossVectors(viewForward, new THREE.Vector3(0, 1, 0)).normalize()
    const defaultTarget = center.clone().add(viewRight.multiplyScalar(-fitDist * 0.06))
    const defaultPos = defaultTarget.clone().add(camDir.multiplyScalar(fitDist))
    camera.position.copy(defaultPos)
    controls.target.copy(defaultTarget)
    controls.update()

    cameraRefs.current.camera = camera
    cameraRefs.current.controls = controls
    cameraRefs.current.defaultPos = defaultPos
    cameraRefs.current.defaultTarget = defaultTarget
    nodePositionsRef.current = nodePositions
    nodeDimsRef.current = nodeDims
    handlesRef.current = handles

    // Raycaster & Pointer Interaction
    const raycaster = new THREE.Raycaster()
    const pointerNdc = new THREE.Vector2()
    const localHitPt = new THREE.Vector3()
    let downX = 0
    let downY = 0

    interface HitResult {
      node: LayoutedNode
      uv?: THREE.Vector2
      softmaxCell?: { meta: SoftmaxTerrainMetadata; row: number; col: number }
    }

    const hitTest = (clientX: number, clientY: number): HitResult | null => {
      const bounds = renderer.domElement.getBoundingClientRect()
      if (bounds.width <= 0 || bounds.height <= 0) return null
      pointerNdc.x = ((clientX - bounds.left) / bounds.width) * 2 - 1
      pointerNdc.y = -((clientY - bounds.top) / bounds.height) * 2 + 1
      raycaster.setFromCamera(pointerNdc, camera)
      const hits = raycaster.intersectObjects(interactiveMeshes, false)
      for (const hit of hits) {
        const node = hit.object.userData?.node as LayoutedNode | undefined
        if (!node) continue
        const meta = hit.object.userData?.softmaxTerrain as SoftmaxTerrainMetadata | undefined
        const explicitCell = hit.object.userData?.softmaxCell as { r: number; c: number } | undefined
        if (meta) {
          let row = explicitCell?.r ?? -1
          let col = explicitCell?.c ?? -1
          if (row < 0 || col < 0) {
            const terrainHandle = handles.find(h => h.nodeId === meta.nodeId && h.kind === 'softmax_terrain')
            if (terrainHandle) {
              localHitPt.copy(hit.point)
              terrainHandle.group.worldToLocal(localHitPt)
              const u = localHitPt.x / (meta.plateW * 0.88) + 0.5
              const v = localHitPt.z / (meta.plateD * 0.88) + 0.5
              col = Math.max(0, Math.min(meta.gridSize - 1, Math.floor(u * meta.gridSize)))
              row = Math.max(0, Math.min(meta.gridSize - 1, Math.floor(v * meta.gridSize)))
            }
          }
          if (row >= 0 && col >= 0) {
            return { node, uv: hit.uv?.clone(), softmaxCell: { meta, row, col } }
          }
        }
        return { node, uv: hit.uv?.clone() }
      }
      return null
    }

    const clearAllSoftmaxCursors = () => {
      for (const h of handles) {
        h.clearHoverCell?.()
        h.clearTensorHoverUv?.()
        h.clearDependencyBand?.()
      }
    }

    const onPointerDown = (e: PointerEvent) => {
      downX = e.clientX
      downY = e.clientY
    }

    const onPointerMove = (e: PointerEvent) => {
      if (cameraRefs.current.isDragging) {
        clearAllSoftmaxCursors()
        setTooltip(null)
        return
      }
      const bounds = renderer.domElement.getBoundingClientRect()
      const hitResult = hitTest(e.clientX, e.clientY)
      if (!hitResult) {
        clearAllSoftmaxCursors()
        renderer.domElement.style.cursor = 'grab'
        setTooltip(null)
        return
      }
      const hitNode = hitResult.node
      renderer.domElement.style.cursor = 'pointer'

      let cellProvenance: HoverTooltipData['cellProvenance']
      if (hitResult.softmaxCell) {
        const { meta, row, col } = hitResult.softmaxCell
        for (const h of handles) {
          if (h.nodeId === meta.nodeId && h.setHoverCell) h.setHoverCell(row, col)
          else h.clearHoverCell?.()
        }
        const matRows = meta.rowLabels.length
        const matCols = meta.colLabels.length
        const mr = matRows > 0 ? Math.min(matRows - 1, Math.floor((row / meta.gridSize) * matRows)) : row
        const mc = matCols > 0 ? Math.min(matCols - 1, Math.floor((col / meta.gridSize) * matCols)) : col
        const qLabel = (meta.rowLabels[mr] ?? `t${mr}`).trim() || `t${mr}`
        const kLabel = (meta.colLabels[mc] ?? `t${mc}`).trim() || `t${mc}`
        const weight = meta.cellWeights[row]?.[col] ?? 0
        const isMasked =
          weight <= 0.0001 ||
          (meta.maskMode === 'causal' && mc > mr) ||
          (meta.maskMode === 'sliding_window' && (mc > mr || mr - mc >= (meta.slidingWindow ?? 3)))
        cellProvenance = {
          pair: `Query: "${qLabel}" -> Key: "${kLabel}"`,
          status: isMasked
            ? 'Masked (-\u221e -> 0.000)'
            : `p = ${weight.toFixed(3)} · dot(Q_${mr}, K_${mc}) / √${meta.headDim}`,
          isMasked,
        }
      } else {
        clearAllSoftmaxCursors()
        if (hitResult.uv) {
          const upstreamIds = new Set(incomingAdj.get(hitNode.id) ?? [])
          for (const h of handles) {
            if (h.nodeId === hitNode.id) {
              h.setTensorHoverUv?.(hitResult.uv.x, hitResult.uv.y)
            } else if (upstreamIds.has(h.nodeId)) {
              h.setDependencyBand?.(0, 1.0 - hitResult.uv.y, 0.85)
            }
          }
        }
      }

      const { activeStage: curStage } = animStateRef.current
      const stageMatch = curStage && curStage.targetNodeIds.includes(hitNode.id)
      const role = classifyExtendedRole(hitNode)
      const tooltipW = 284
      const tooltipH = cellProvenance ? 215 : 170
      const cursorX = e.clientX - bounds.left
      const cursorY = e.clientY - bounds.top
      const rawX = cursorX + 16 + tooltipW > bounds.width - 12 ? cursorX - tooltipW - 14 : cursorX + 16
      const rawY = cursorY + 16 + tooltipH > bounds.height - 12 ? cursorY - tooltipH - 14 : cursorY + 16
      const clampedX = Math.max(12, Math.min(Math.max(12, bounds.width - tooltipW - 12), rawX))
      const clampedY = Math.max(12, Math.min(Math.max(12, bounds.height - tooltipH - 12), rawY))

      setTooltip({
        nodeId: hitNode.id,
        label: hitNode.label,
        role: role.toUpperCase(),
        shape: formatNodeShape(hitNode),
        dataflow: formatNodeDataflow(hitNode),
        params: hitNode.params ? fmtParams(hitNode.params) : null,
        formula: stageMatch ? curStage.formula : (hitNode.description ?? null),
        cellProvenance,
        x: clampedX,
        y: clampedY,
      })
    }

    const onPointerLeave = () => {
      clearAllSoftmaxCursors()
      setTooltip(null)
    }

    const onClick = (e: MouseEvent) => {
      const dist = Math.hypot(e.clientX - downX, e.clientY - downY)
      if (dist > 5) return
      const hitResult = hitTest(e.clientX, e.clientY)
      onSelectNodeRef.current(hitResult ? hitResult.node.id : null)
    }

    renderer.domElement.addEventListener('pointerdown', onPointerDown)
    renderer.domElement.addEventListener('pointermove', onPointerMove)
    renderer.domElement.addEventListener('pointerleave', onPointerLeave)
    renderer.domElement.addEventListener('click', onClick)

    // ResizeObserver
    const resizeObserver = new ResizeObserver(entries => {
      for (const entry of entries) {
        const w = Math.max(1, Math.floor(entry.contentRect.width))
        const h = Math.max(1, Math.floor(entry.contentRect.height))
        camera.aspect = w / h
        camera.updateProjectionMatrix()
        renderer.setSize(w, h)
      }
    })
    resizeObserver.observe(container)

    // Pre-create floating label DOM elements (zero React re-renders during 60fps loop)
    const overlayEl = labelOverlayRef.current
    const labelDomMap = new Map<string, HTMLDivElement>()
    if (overlayEl) {
      overlayEl.innerHTML = ''
      for (const entry of floatingLabels) {
        const chip = document.createElement('div')
        chip.className = 'scene3d-hud-chip'
        const dot = document.createElement('span')
        dot.className = 'scene3d-hud-dot'
        dot.style.background = entry.roleColor
        chip.appendChild(dot)
        const titleSpan = document.createElement('span')
        titleSpan.className = 'scene3d-hud-title'
        titleSpan.textContent = entry.title
        chip.appendChild(titleSpan)
        if (entry.dimBadge) {
          const dimSpan = document.createElement('span')
          dimSpan.className = 'scene3d-hud-dim'
          dimSpan.textContent = entry.dimBadge
          chip.appendChild(dimSpan)
        }
        overlayEl.appendChild(chip)
        labelDomMap.set(entry.nodeId, chip)
      }
    }

    // 60fps Animation Loop
    let rafId = 0
    let lastTime = performance.now()
    let elapsed = 0
    let focusElapsed = 0
    const projVec = new THREE.Vector3()

    const animate = (now: number) => {
      rafId = requestAnimationFrame(animate)
      const dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000))
      lastTime = now

      const {
        activeStage: curStage,
        activeStageIndex: curStageIdx,
        selectedNodeId: curSelected,
        isPlaying: playing,
        followCamera: camFollow,
        playbackSpeed: speed,
      } = animStateRef.current

      elapsed += dt * (playing ? Math.max(0.25, speed) : 0.35)
      focusElapsed += dt * (playing ? Math.max(0.25, speed) : 1.0)
      const stageTargetSet = new Set(curStage?.targetNodeIds ?? [])
      const flowFromSet = new Set(curStage?.edgeFlowFromIds ?? [])
      const flowToSet = new Set(curStage?.edgeFlowToIds ?? [])
      const animKind: FlowAnimationKind | undefined = curStage?.animationKind
      // Full-contrast resting overview on stage 0 when idle; engage spotlight when playing, stepped, or selected
      const hasSpotlight = Boolean(curSelected) || playing || focusTriggerRef.current > 0 || curStageIdx > 0

      // Animate procedural 3D models, toggle single-primary callipers, spotlight active & dim distant blocks
      const primaryCalliperNodeId = curSelected ?? (curStageIdx > 0 ? curStage?.targetNodeIds?.[0] ?? null : null)
      for (const h of handles) {
        const isStageActive = stageTargetSet.has(h.nodeId)
        const isSelected = curSelected === h.nodeId
        const isConnected = flowFromSet.has(h.nodeId) || flowToSet.has(h.nodeId)
        if (h.callipersGroup) {
          h.callipersGroup.visible = h.nodeId === primaryCalliperNodeId
        }
        if (h.update) {
          const isFocused = isStageActive || isSelected
          h.update(isFocused ? focusElapsed : elapsed, isFocused && !playing ? 1.0 : speed, isFocused, animKind)
        }
        const dimFactor = !hasSpotlight || isSelected || isStageActive || isConnected ? 1.0 : 0.72
        const waveRow = playing || isStageActive || isSelected ? (focusElapsed * 0.22) % 1.0 : -1.0
        const studioDimMix = !hasSpotlight || isSelected || isStageActive || isConnected ? 0.0 : 0.30
        if (h.shaderMaterials) {
          const shaderTime = isStageActive || isSelected ? focusElapsed : elapsed
          for (const sm of h.shaderMaterials) {
            if (sm.uniforms.uTime) sm.uniforms.uTime.value = shaderTime
            if (sm.uniforms.uWaveRow) sm.uniforms.uWaveRow.value = waveRow
            if (sm.uniforms.uIsActive) sm.uniforms.uIsActive.value = isStageActive ? 1.0 : 0.0
            if (sm.uniforms.uIsSelected) sm.uniforms.uIsSelected.value = isSelected ? 1.0 : 0.0
            if (sm.uniforms.uDimMix) sm.uniforms.uDimMix.value = studioDimMix
          }
        }
        if (h.dimmableMaterials) {
          for (const entry of h.dimmableMaterials) {
            const mat = entry.mat as THREE.Material & { opacity: number }
            mat.opacity = entry.baseOpacity * dimFactor
          }
        }
        for (const mat of h.highlightMaterials) {
          if (isSelected) {
            mat.emissiveIntensity = 0.42 + 0.22 * Math.sin(focusElapsed * 5)
          } else if (isStageActive) {
            mat.emissiveIntensity = 0.32 + 0.18 * Math.sin(focusElapsed * 4)
          } else {
            mat.emissiveIntensity = 0.08
          }
        }
      }

      // Animate glowing data packets along conduits
      for (const c of conduits) {
        const isHot =
          stageTargetSet.has(c.fromId) ||
          stageTargetSet.has(c.toId) ||
          flowFromSet.has(c.fromId) ||
          flowToSet.has(c.toId) ||
          (animKind === 'residual' && c.fromId === 'residual')
        c.material.emissiveIntensity = isHot ? 0.65 : 0.12
        c.material.opacity = isHot ? 0.95 : 0.38
        const rate = isHot ? 0.72 * Math.max(0.5, playing ? speed : 1.0) : 0.18 * Math.max(0.35, speed)
        const timeBase = isHot ? focusElapsed : elapsed
        for (const p of c.packets) {
          const t = (timeBase * rate + p.offset) % 1
          c.curve.getPointAt(t, p.mesh.position)
          const s = isHot ? 1.3 : 0.68
          p.mesh.scale.setScalar(s)
          p.mesh.visible = isHot || playing
        }
      }

      // Smoothly lerp camera when followCamera is enabled or forceLerp (Reset / Focus) is active
      const camState = cameraRefs.current
      if (
        (camFollow || camState.forceLerp) &&
        !camState.isDragging &&
        (camState.forceLerp || now > camState.userOverrideUntil) &&
        camState.lerpTargetLook &&
        camState.lerpTargetPos
      ) {
        const lookAlpha = camState.forceLerp ? 0.13 : 0.085
        const posAlpha = camState.forceLerp ? 0.11 : 0.07
        controls.target.lerp(camState.lerpTargetLook, lookAlpha)
        camera.position.lerp(camState.lerpTargetPos, posAlpha)
        if (camera.position.distanceTo(camState.lerpTargetPos) < 0.2) {
          camState.lerpTargetPos = null
          camState.lerpTargetLook = null
          camState.forceLerp = false
        }
      }

      controls.update()
      renderer.render(scene, camera)

      // Update crisp HUD floating labels with overlap culling (cap at 7 visible chips)
      if (overlayEl) {
        const w = renderer.domElement.clientWidth
        const h = renderer.domElement.clientHeight
        const placedRects: Array<{ x1: number; y1: number; x2: number; y2: number }> = []
        if (stageHudRef.current) {
          const hudEl = stageHudRef.current
          if (hudEl.offsetWidth > 0 && hudEl.offsetHeight > 0) {
            placedRects.push({
              x1: hudEl.offsetLeft - 8,
              y1: hudEl.offsetTop - 8,
              x2: hudEl.offsetLeft + hudEl.offsetWidth + 8,
              y2: hudEl.offsetTop + hudEl.offsetHeight + 8,
            })
          }
        }
        const prioritized = floatingLabels
          .slice()
          .sort((a, b) => {
            const aActive = stageTargetSet.has(a.nodeId) || a.nodeId === curSelected ? 100 : 0
            const bActive = stageTargetSet.has(b.nodeId) || b.nodeId === curSelected ? 100 : 0
            return bActive + b.priority - (aActive + a.priority)
          })

        let shownCount = 0
        for (const entry of prioritized) {
          const chip = labelDomMap.get(entry.nodeId)
          if (!chip) continue
          const isHot = stageTargetSet.has(entry.nodeId) || entry.nodeId === curSelected
          if (shownCount >= 7 && !isHot) {
            chip.style.display = 'none'
            continue
          }

          projVec.copy(entry.worldPos).project(camera)
          if (projVec.z < -1 || projVec.z > 1) {
            chip.style.display = 'none'
            continue
          }
          const sx = (projVec.x * 0.5 + 0.5) * w
          const sy = (-projVec.y * 0.5 + 0.5) * h
          if (sx < 16 || sx > w - 160 || sy < 16 || sy > h - 42) {
            chip.style.display = 'none'
            continue
          }

          const box = { x1: sx - 82, y1: sy - 28, x2: sx + 82, y2: sy + 4 }
          const overlaps = placedRects.some(
            r => !(box.x2 < r.x1 || box.x1 > r.x2 || box.y2 < r.y1 || box.y1 > r.y2),
          )
          if (overlaps && !isHot) {
            chip.style.display = 'none'
            continue
          }

          placedRects.push(box)
          shownCount += 1
          chip.style.display = 'inline-flex'
          chip.style.transform = `translate3d(${Math.round(sx)}px, ${Math.round(sy)}px, 0) translate(-50%, -100%)`
          chip.classList.toggle('is-active', stageTargetSet.has(entry.nodeId))
          chip.classList.toggle('is-selected', entry.nodeId === curSelected)
        }
      }
    }

    onRegisterCapturePngRef.current?.(() => {
      renderer.render(scene, camera)
      return new Promise<Blob | null>(resolve => {
        renderer.domElement.toBlob(blob => resolve(blob), 'image/png')
      })
    })

    rafId = requestAnimationFrame(animate)

    return () => {
      onRegisterCapturePngRef.current?.(null)
      cancelAnimationFrame(rafId)
      resizeObserver.disconnect()
      controls.removeEventListener('start', onControlStart)
      controls.removeEventListener('end', onControlEnd)
      renderer.domElement.removeEventListener('webglcontextlost', onContextLost)
      renderer.domElement.removeEventListener('webglcontextrestored', onContextRestored)
      renderer.domElement.removeEventListener('pointerdown', onPointerDown)
      renderer.domElement.removeEventListener('pointermove', onPointerMove)
      renderer.domElement.removeEventListener('pointerleave', onPointerLeave)
      renderer.domElement.removeEventListener('click', onClick)
      controls.dispose()
      reg.disposeAll()
      renderer.dispose()
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement)
      }
      cameraRefs.current.camera = null
      cameraRefs.current.controls = null
      handlesRef.current = []
    }
  }, [layout, spec, preset, selectedLayer, selectedVisionLayer])

  if (webglUnavailable) {
    return (
      <div
        className="scene3d-fallback"
        role="status"
        style={{
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'center',
          height: '100%',
          minHeight: 320,
          padding: 32,
          background: '#f8fafc',
          color: '#0f172a',
          borderRadius: 8,
          textAlign: 'center',
        }}
      >
        <h3 style={{ margin: '0 0 8px', fontSize: 16 }}>WebGL2 3D Context Unavailable</h3>
        <p style={{ margin: 0, maxWidth: 460, fontSize: 13, color: '#475569' }}>
          This browser or headless environment does not expose a WebGL/WebGL2 context. Switch to 2D mode or use Export 3D SVG to inspect the architecture.
        </p>
      </div>
    )
  }

  return (
    <div
      className="scene3d-root"
      style={{
        position: 'relative',
        width: '100%',
        height: '100%',
        minHeight: 320,
        overflow: 'hidden',
        background: '#f8fafc',
      }}
    >
      <div ref={containerRef} className="scene3d-webgl-mount" style={{ width: '100%', height: '100%' }} />

      {/* Projected HUD floating chips for key/active blocks */}
      <div
        ref={labelOverlayRef}
        className="scene3d-hud-overlay"
        style={{
          position: 'absolute',
          inset: 0,
          pointerEvents: 'none',
          overflow: 'hidden',
          zIndex: 4,
        }}
      />

      {/* Active Flow Stage 3D Guided Walkthrough Card (Light Frosted Glass) */}
      {activeStage && (() => {
        const guide = describeFlowStageGuide(activeStage)
        const totalStages = Math.max(1, flowTimeline.length)
        const stepPct = Math.round(((activeStageIndex + 1) / totalStages) * 100)
        return (
          <div
            ref={stageHudRef}
            className="scene3d-stage-hud"
            style={{
              position: 'absolute',
              top: 12,
              left: 12,
              maxWidth: 360,
              padding: '11px 14px',
              borderRadius: 10,
              background: 'rgba(255, 255, 255, 0.95)',
              border: '1px solid #cbd5e1',
              boxShadow: '0 8px 22px rgba(15, 23, 42, 0.08)',
              backdropFilter: 'blur(8px)',
              color: '#0f172a',
              pointerEvents: 'none',
              fontSize: 12,
              zIndex: 10,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, marginBottom: 6 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 7, minWidth: 0 }}>
                <span
                  style={{
                    padding: '2px 7px',
                    borderRadius: 4,
                    fontSize: 10,
                    fontWeight: 700,
                    letterSpacing: '0.04em',
                    textTransform: 'uppercase',
                    background: '#e0f2fe',
                    color: '#0369a1',
                    flexShrink: 0,
                  }}
                >
                  {activeStage.role}
                </span>
                <strong style={{ fontSize: 13, color: '#0f172a', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                  {activeStage.title}
                </strong>
              </div>
              <span style={{ fontFamily: 'ui-monospace, monospace', fontSize: 10.5, color: '#64748b', fontWeight: 600, flexShrink: 0 }}>
                {activeStageIndex + 1}/{totalStages}
              </span>
            </div>
            <div style={{ height: 3, borderRadius: 2, background: '#e2e8f0', overflow: 'hidden', marginBottom: 8 }}>
              <div style={{ width: `${stepPct}%`, height: '100%', background: '#0284c7', transition: 'width 0.2s ease' }} />
            </div>
            <div style={{ color: '#334155', lineHeight: 1.42, marginBottom: 7, fontSize: 11.5 }}>
              {guide.summary}
            </div>
            <div style={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 4, marginBottom: 7 }}>
              {guide.flowPills.map((p, idx) => (
                <span key={p.text} style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                  <span
                    style={{
                      padding: '2px 6px',
                      borderRadius: 4,
                      fontSize: 10,
                      fontWeight: 700,
                      background: p.bg,
                      color: p.fg,
                    }}
                  >
                    {p.text}
                  </span>
                  {idx < guide.flowPills.length - 1 && (
                    <span style={{ fontSize: 10, color: '#94a3b8', fontWeight: 700 }}>{'->'}</span>
                  )}
                </span>
              ))}
            </div>
            <div
              style={{
                fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace',
                fontSize: 10.5,
                color: '#047857',
                marginBottom: 2,
              }}
            >
              {activeStage.formula}
            </div>
            <div
              style={{
                fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace',
                fontSize: 10.5,
                color: '#475569',
              }}
            >
              Shape: {activeStage.tensorShape}
            </div>
          </div>
        )
      })()}

      {/* Compact Light Studio Role Legend */}
      <div
        className="scene3d-legend"
        style={{
          position: 'absolute',
          bottom: 12,
          left: 12,
          display: 'flex',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: '6px 12px',
          padding: '6px 12px',
          borderRadius: 8,
          background: 'rgba(255, 255, 255, 0.92)',
          border: '1px solid #cbd5e1',
          boxShadow: '0 4px 12px rgba(15, 23, 42, 0.06)',
          color: '#334155',
          fontSize: 11,
          fontWeight: 600,
          pointerEvents: 'none',
          zIndex: 8,
        }}
      >
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
          <i style={{ width: 9, height: 9, borderRadius: 2, background: '#5b6ee1', display: 'inline-block' }} />
          Weights
        </span>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
          <i style={{ width: 9, height: 9, borderRadius: 2, background: '#2bb68c', display: 'inline-block' }} />
          Activations
        </span>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
          <i style={{ width: 9, height: 9, borderRadius: 2, background: '#e5a44d', display: 'inline-block' }} />
          Norm / Softmax
        </span>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
          <i style={{ width: 9, height: 9, borderRadius: 2, background: '#8b63d9', display: 'inline-block' }} />
          Vision / RoPE
        </span>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
          <i style={{ width: 9, height: 9, borderRadius: 2, background: '#d95692', display: 'inline-block' }} />
          Adapter
        </span>
      </div>

      {/* WebGL Context Loss Recovery Overlay */}
      {contextLost && (
        <div
          className="scene3d-context-lost"
          role="alert"
          style={{
            position: 'absolute',
            inset: 0,
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            padding: 24,
            background: 'rgba(244, 247, 251, 0.94)',
            color: '#0f172a',
            textAlign: 'center',
            zIndex: 40,
          }}
        >
          <strong style={{ fontSize: 15, marginBottom: 6 }}>WebGL Context Interrupted</strong>
          <span style={{ fontSize: 12.5, color: '#475569', maxWidth: 420 }}>
            The GPU context was temporarily lost. Waiting for automatic restoration, or switch to 2D view.
          </span>
        </div>
      )}

      {/* Raycast Hover Tooltip (Solid White High-Contrast Panel) */}
      {tooltip && (
        <div
          className="scene3d-tooltip"
          style={{
            position: 'absolute',
            left: tooltip.x,
            top: tooltip.y,
            width: 284,
            padding: '10px 12px',
            borderRadius: 8,
            background: '#ffffff',
            border: '1px solid #cbd5e1',
            boxShadow: '0 12px 28px rgba(15, 23, 42, 0.16)',
            color: '#0f172a',
            pointerEvents: 'none',
            fontSize: 12,
            zIndex: 30,
          }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6, marginBottom: 4 }}>
            <strong style={{ fontSize: 12.5, color: '#0f172a' }}>{tooltip.label}</strong>
            <span style={{ fontSize: 10, color: '#0369a1', fontWeight: 700 }}>{tooltip.role}</span>
          </div>
          <div style={{ fontFamily: 'ui-monospace, monospace', fontSize: 11, color: '#047857', fontWeight: 600, marginBottom: 3 }}>
            {tooltip.shape}
          </div>
          <div style={{ fontSize: 11, color: '#334155', marginBottom: tooltip.cellProvenance || tooltip.formula ? 4 : 0 }}>
            Flow: {tooltip.dataflow}
            {tooltip.params ? ` | ${tooltip.params} params` : ''}
          </div>
          {tooltip.cellProvenance && (
            <div
              className="scene3d-cell-provenance"
              style={{
                borderTop: '1px solid #e2e8f0',
                paddingTop: 5,
                marginTop: 4,
                marginBottom: tooltip.formula ? 4 : 0,
              }}
            >
              <div style={{ fontFamily: 'ui-monospace, monospace', fontSize: 11, color: '#0f172a', fontWeight: 600 }}>
                {tooltip.cellProvenance.pair}
              </div>
              <div
                style={{
                  fontFamily: 'ui-monospace, monospace',
                  fontSize: 10.5,
                  color: tooltip.cellProvenance.isMasked ? '#b91c1c' : '#047857',
                  fontWeight: 600,
                }}
              >
                {tooltip.cellProvenance.status}
              </div>
            </div>
          )}
          {tooltip.formula && (
            <div style={{ fontFamily: 'ui-monospace, monospace', fontSize: 10.5, color: '#b45309', borderTop: '1px solid #e2e8f0', paddingTop: 4 }}>
              {tooltip.formula}
            </div>
          )}
        </div>
      )}

      {/* Compact inline styles for light-studio HUD chips */}
      <style>{`
        .scene3d-hud-chip {
          position: absolute;
          top: 0;
          left: 0;
          display: inline-flex;
          align-items: center;
          gap: 6px;
          padding: 3px 9px;
          border-radius: 6px;
          background: rgba(255, 255, 255, 0.95);
          border: 1px solid #cbd5e1;
          box-shadow: 0 3px 8px rgba(15, 23, 42, 0.09);
          color: #0f172a;
          font-size: 11px;
          font-weight: 600;
          white-space: nowrap;
          backdrop-filter: blur(4px);
          transition: border-color 0.15s ease, background 0.15s ease;
        }
        .scene3d-hud-dot {
          width: 7px;
          height: 7px;
          border-radius: 2px;
          flex-shrink: 0;
        }
        .scene3d-hud-chip.is-active {
          border-color: #0284c7;
          background: #e0f2fe;
          color: #0c4a6e;
        }
        .scene3d-hud-chip.is-selected {
          border-color: #d97706;
          background: #fef3c7;
          color: #78350f;
        }
        .scene3d-hud-dim {
          font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
          font-size: 10px;
          color: #0369a1;
          font-weight: 600;
        }
        @media (max-width: 600px) {
          .scene3d-legend {
            display: none;
          }
        }
      `}</style>
    </div>
  )
}

export default Scene3DCanvas
