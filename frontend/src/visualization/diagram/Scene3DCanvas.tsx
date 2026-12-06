import { useEffect, useRef, useState, useMemo, useCallback } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import type { ArchSpec } from '../../engine/spec'
import type { DetailPreset, DiagramLayout, LayoutedNode } from '../../engine/semantic/types'
import type { FlowStage, FlowToken, VisionPatchGrid } from '../../engine/semantic/flowSimulation'
import { resolveMaskMode, visibleTensorNodes } from '../../engine/semantic/tensorScene'
import { fmtParams } from '../../shared/model-metadata/types'
import {
  ResourceRegistry,
  buildAttentionHeadFanoutModel,
  buildClsRegisterCrystalModel,
  buildConduitTube,
  buildEmbeddingLutBedModel,
  buildGhostLayerStackModel,
  buildMoeRouterManifoldModel,
  buildNormStripModel,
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
}

interface HoverTooltipData {
  nodeId: string
  label: string
  role: string
  shape: string
  dataflow: string
  params: string | null
  formula: string | null
  x: number
  y: number
}

interface FloatingLabelEntry {
  nodeId: string
  worldPos: THREE.Vector3
  title: string
  dimBadge: string | null
  priority: number
}

interface AnimatedConduit {
  curve: THREE.CatmullRomCurve3
  material: THREE.MeshStandardMaterial
  baseColor: string
  fromId: string
  toId: string
  packets: Array<{ mesh: THREE.Mesh; offset: number }>
}

const WORLD_SCALE = 0.055

const SMALL_VECTOR_KINDS = new Set([
  'residual_add_1',
  'residual_add_2',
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
    const heads = stream === 'vision' ? (spec.vision?.attention.num_heads ?? spec.attention.num_heads) : spec.attention.num_heads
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

function toWorldPos(node: LayoutedNode, layout: DiagramLayout, zOffset: number): THREE.Vector3 {
  const x = (node.cx - layout.width / 2) * WORLD_SCALE
  const y = (layout.height / 2 - (node.y + node.height / 2)) * WORLD_SCALE
  return new THREE.Vector3(x, y, zOffset)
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
}: Scene3DCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const labelOverlayRef = useRef<HTMLDivElement | null>(null)
  const [webglUnavailable, setWebglUnavailable] = useState(false)
  const [tooltip, setTooltip] = useState<HoverTooltipData | null>(null)

  const activeStage = flowTimeline[Math.max(0, Math.min(flowTimeline.length - 1, activeStageIndex))] ?? null

  // Keep latest reactive props in refs for the 60fps animation loop without rebuilding the WebGL scene
  const animStateRef = useRef({
    activeStage,
    selectedNodeId,
    isPlaying,
    followCamera,
    playbackSpeed,
    flowTokens,
  })
  animStateRef.current = {
    activeStage,
    selectedNodeId,
    isPlaying,
    followCamera,
    playbackSpeed,
    flowTokens,
  }

  const onSelectNodeRef = useRef(onSelectNode)
  onSelectNodeRef.current = onSelectNode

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
  }>({
    camera: null,
    controls: null,
    defaultPos: new THREE.Vector3(24, 14, 46),
    defaultTarget: new THREE.Vector3(0, 0, 0),
    lerpTargetPos: null,
    lerpTargetLook: null,
    userOverrideUntil: 0,
    isDragging: false,
  })

  const nodePositionsRef = useRef<Map<string, THREE.Vector3>>(new Map())
  const handlesRef = useRef<SceneModelAnimHandle[]>([])

  // Normalized token display list
  const displayTokens: TokenDisplayItem[] = useMemo(() => {
    if (flowTokens && flowTokens.length > 0) {
      return flowTokens.map(t => ({ index: t.index, text: t.text, tokenId: t.tokenId }))
    }
    return [
      { index: 0, text: 'The', tokenId: 791 },
      { index: 1, text: 'capital', tokenId: 6864 },
      { index: 2, text: 'of', tokenId: 315 },
      { index: 3, text: 'France', tokenId: 9822 },
      { index: 4, text: 'is', tokenId: 374 },
    ]
  }, [flowTokens])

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

  // Compute target camera goal when activeStage changes or followCamera toggles on
  const focusCameraOnTargetIds = useCallback((targetIds: string[], immediate = false) => {
    const camState = cameraRefs.current
    if (!camState.camera || !camState.controls) return
    const pts: THREE.Vector3[] = []
    for (const id of targetIds) {
      const p = nodePositionsRef.current.get(id)
      if (p) pts.push(p)
    }
    if (pts.length === 0) return
    const center = new THREE.Vector3()
    for (const p of pts) center.add(p)
    center.divideScalar(pts.length)

    const offset = new THREE.Vector3(14, 7.5, 24)
    const goalPos = center.clone().add(offset)
    if (immediate) {
      camState.camera.position.copy(goalPos)
      camState.controls.target.copy(center)
      camState.controls.update()
      camState.lerpTargetPos = null
      camState.lerpTargetLook = null
    } else {
      camState.lerpTargetLook = center
      camState.lerpTargetPos = goalPos
    }
  }, [])

  // Trigger camera reset when resetTrigger increments
  useEffect(() => {
    if (resetTrigger === 0) return
    const camState = cameraRefs.current
    camState.userOverrideUntil = 0
    camState.lerpTargetPos = camState.defaultPos.clone()
    camState.lerpTargetLook = camState.defaultTarget.clone()
  }, [resetTrigger])

  // Clear user override when followCamera is re-enabled and focus active stage
  useEffect(() => {
    if (!followCamera) {
      cameraRefs.current.lerpTargetPos = null
      cameraRefs.current.lerpTargetLook = null
      return
    }
    cameraRefs.current.userOverrideUntil = 0
    if (activeStage?.targetNodeIds?.length) {
      focusCameraOnTargetIds(activeStage.targetNodeIds)
    }
  }, [followCamera, activeStage, focusCameraOnTargetIds])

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
      if (h.updateEmbedRows) {
        h.updateEmbedRows(displayTokens)
      }
    }
  }, [activeStage, defaultAttentionByStream, defaultMoeRouting, defaultPredictions, displayTokens])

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
    renderer.setClearColor('#080d18', 1)
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    renderer.toneMappingExposure = 1.15
    renderer.domElement.style.display = 'block'
    renderer.domElement.style.width = '100%'
    renderer.domElement.style.height = '100%'
    container.appendChild(renderer.domElement)

    const scene = new THREE.Scene()
    scene.fog = new THREE.FogExp2('#080d18', 0.0042)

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

    // Studio Lighting
    const ambient = new THREE.AmbientLight('#dbeafe', 0.85)
    const hemi = new THREE.HemisphereLight('#e0f2fe', '#0f172a', 0.75)
    const keyLight = new THREE.DirectionalLight('#ffffff', 1.35)
    keyLight.position.set(28, 44, 38)
    const fillLight = new THREE.DirectionalLight('#93c5fd', 0.55)
    fillLight.position.set(-32, -16, 26)
    const rimLight = new THREE.DirectionalLight('#c084fc', 0.4)
    rimLight.position.set(0, 18, -36)
    scene.add(ambient, hemi, keyLight, fillLight, rimLight)

    const reg = new ResourceRegistry()
    const handles: SceneModelAnimHandle[] = []
    const interactiveMeshes: THREE.Object3D[] = []
    const nodePositions = new Map<string, THREE.Vector3>()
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

    // Build 3D models per node
    const boxBounds = new THREE.Box3()
    for (const node of visibleNodes) {
      const dims = resolveBlockDimensions(node, spec, preset)
      const pos = toWorldPos(node, layout, dims.zOffset)
      nodePositions.set(node.id, pos)

      let handle: SceneModelAnimHandle
      const kind = node.kind

      if (kind === 'tokens_io' || kind === 'tokenized_text' || kind === 'sample_input') {
        handle = buildTokenStreamAndTokenizerModel(reg, node.id, node, displayTokens, dims.width, dims.height * 1.4, dims.depth)
      } else if (kind === 'embedding') {
        handle = buildEmbeddingLutBedModel(reg, node.id, node, displayTokens, dims.width, dims.height, dims.depth, preset)
      } else if (kind === 'image_input' || kind === 'patch_embed') {
        handle = buildVisionImagePatchifyModel(reg, node.id, node, displayVisionGrid, dims.width, dims.height, dims.depth, kind === 'patch_embed')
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
        const hq = isVision ? (spec.vision?.attention.num_heads ?? 12) : spec.attention.num_heads
        const hkv = isVision ? (spec.vision?.attention.num_kv_heads ?? hq) : spec.attention.num_kv_heads
        const isKv = kind === 'k_proj' || kind === 'v_proj'
        handle = buildAttentionHeadFanoutModel(reg, node.id, node, hq, hkv, isKv, dims.width, dims.height, dims.depth, preset)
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
        handle = buildSoftmaxTerrainModel(
          reg,
          node.id,
          node,
          mask,
          initialStreamMatrix,
          dims.width,
          dims.height,
          dims.depth,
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
        handle = buildNormStripModel(reg, node.id, node, dims.width, dims.height, dims.depth, preset)
      } else {
        const role = classifyExtendedRole(node)
        handle = buildTensorSlabModel(reg, node.id, node, role, dims.width, dims.height, dims.depth, preset)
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
      }

      boxBounds.expandByPoint(pos)

      // Register candidate floating label for key blocks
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

      if (isKeyKind || node.id === selectedNodeId) {
        floatingLabels.push({
          nodeId: node.id,
          worldPos: pos.clone().add(new THREE.Vector3(dims.width * 0.52, 0.25, 0)),
          title: node.label.replace(/\s*\([a-z0-9_]+\)$/i, ''),
          dimBadge: buildFloatingDimBadge(node, spec, preset, selectedLayer, selectedVisionLayer),
          priority: node.id === selectedNodeId ? 10 : isKeyKind ? 3 : 1,
        })
      }
    }

    // Overview Preset 1: Ghost layer stack behind repeated container
    if (preset === 1 && (layout.repeatedBlockContainer || layout.visionRepeatedBlockContainer)) {
      const rbc = layout.repeatedBlockContainer ?? layout.visionRepeatedBlockContainer!
      const gx = (rbc.x + rbc.w / 2 - layout.width / 2) * WORLD_SCALE
      const gy = (layout.height / 2 - (rbc.y + rbc.h / 2)) * WORLD_SCALE
      const gw = Math.min(12, rbc.w * WORLD_SCALE * 0.72)
      const gh = Math.min(14, rbc.h * WORLD_SCALE * 0.76)
      const ghostGroup = buildGhostLayerStackModel(reg, rbc.numLayers, gw, gh, 2.8)
      ghostGroup.position.set(gx, gy, -2.5)
      scene.add(ghostGroup)
    }

    // Dataflow Conduits & Residual Bypass Pipes with Animated Data Packets
    const conduits: AnimatedConduit[] = []
    const packetGeo = reg.trackGeo(new THREE.SphereGeometry(0.24, 12, 12))
    const addConduit = (
      fromId: string,
      toId: string,
      fromPos: THREE.Vector3,
      toPos: THREE.Vector3,
      colorHex: string,
      radius: number,
      arcX = 0,
      arcZ = 0,
      packetCount = 1,
    ) => {
      const { mesh, curve, material } = buildConduitTube(reg, fromPos, toPos, colorHex, radius, arcX, arcZ, 0.65)
      scene.add(mesh)
      const packets: Array<{ mesh: THREE.Mesh; offset: number }> = []
      for (let i = 0; i < packetCount; i++) {
        const pMat = reg.trackMat(
          new THREE.MeshStandardMaterial({
            color: '#e0f2fe',
            emissive: colorHex,
            emissiveIntensity: 1.5,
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
      if (a && b) addConduit(edge.fromId, edge.toId, a, b, '#38bdf8', 0.085, 0, 0, 2)
    }
    for (const edge of layout.internalEdges ?? []) {
      const a = nodePositions.get(edge.fromId)
      const b = nodePositions.get(edge.toId)
      if (a && b) addConduit(edge.fromId, edge.toId, a, b, '#a78bfa', 0.06, 0, 0.2, 1)
    }
    for (const inset of layout.magnifiedInsets ?? []) {
      const src = nodePositions.get(inset.sourceNodeId)
      if (!src) continue
      const inputs = inset.children.filter(ch => !inset.edges.some(e => e.toId === ch.id))
      for (const ch of inputs) {
        const dst = nodePositions.get(ch.id)
        if (dst) addConduit(inset.sourceNodeId, ch.id, src, dst, '#60a5fa', 0.055, 0, 0.35, 1)
      }
    }
    for (const rail of layout.residualRails) {
      const start = new THREE.Vector3(
        (rail.startCx - layout.width / 2) * WORLD_SCALE,
        (layout.height / 2 - rail.startY) * WORLD_SCALE,
        -0.8,
      )
      const end = new THREE.Vector3(
        (rail.endCx - layout.width / 2) * WORLD_SCALE,
        (layout.height / 2 - rail.endY) * WORLD_SCALE,
        -0.8,
      )
      const railOffsetX = (rail.railX - rail.startCx) * WORLD_SCALE
      addConduit('residual', 'residual_add', start, end, '#34d399', 0.075, railOffsetX, -0.9, 2)
    }

    // Subtle ground grid beneath the entire network
    const center = new THREE.Vector3()
    const size = new THREE.Vector3()
    if (!boxBounds.isEmpty()) {
      boxBounds.getCenter(center)
      boxBounds.getSize(size)
    }
    const gridSpan = Math.max(48, Math.ceil(Math.max(size.x, size.y) * 1.4))
    const gridHelper = new THREE.GridHelper(gridSpan, 24, '#1e3a5f', '#111c33')
    reg.trackGeo(gridHelper.geometry)
    if (Array.isArray(gridHelper.material)) {
      gridHelper.material.forEach(m => reg.trackMat(m))
    } else {
      reg.trackMat(gridHelper.material)
    }
    gridHelper.position.set(center.x, boxBounds.isEmpty() ? -12 : boxBounds.min.y - 4.5, center.z)
    scene.add(gridHelper)

    // Initial Camera Framing
    const fitDist = Math.max(24, Math.max(size.x, size.y) * 0.92)
    const defaultTarget = center.clone()
    const defaultPos = center.clone().add(new THREE.Vector3(fitDist * 0.56, fitDist * 0.22, fitDist * 0.84))
    camera.position.copy(defaultPos)
    controls.target.copy(defaultTarget)
    controls.update()

    cameraRefs.current.camera = camera
    cameraRefs.current.controls = controls
    cameraRefs.current.defaultPos = defaultPos
    cameraRefs.current.defaultTarget = defaultTarget
    nodePositionsRef.current = nodePositions
    handlesRef.current = handles

    // Raycaster & Pointer Interaction
    const raycaster = new THREE.Raycaster()
    const pointerNdc = new THREE.Vector2()
    let downX = 0
    let downY = 0

    const hitTest = (clientX: number, clientY: number): LayoutedNode | null => {
      const bounds = renderer.domElement.getBoundingClientRect()
      if (bounds.width <= 0 || bounds.height <= 0) return null
      pointerNdc.x = ((clientX - bounds.left) / bounds.width) * 2 - 1
      pointerNdc.y = -((clientY - bounds.top) / bounds.height) * 2 + 1
      raycaster.setFromCamera(pointerNdc, camera)
      const hits = raycaster.intersectObjects(interactiveMeshes, false)
      for (const hit of hits) {
        const node = hit.object.userData?.node as LayoutedNode | undefined
        if (node) return node
      }
      return null
    }

    const onPointerDown = (e: PointerEvent) => {
      downX = e.clientX
      downY = e.clientY
    }

    const onPointerMove = (e: PointerEvent) => {
      if (cameraRefs.current.isDragging) {
        setTooltip(null)
        return
      }
      const bounds = renderer.domElement.getBoundingClientRect()
      const hitNode = hitTest(e.clientX, e.clientY)
      if (!hitNode) {
        renderer.domElement.style.cursor = 'grab'
        setTooltip(null)
        return
      }
      renderer.domElement.style.cursor = 'pointer'
      const { activeStage: curStage } = animStateRef.current
      const stageMatch = curStage && curStage.targetNodeIds.includes(hitNode.id)
      const role = classifyExtendedRole(hitNode)
      setTooltip({
        nodeId: hitNode.id,
        label: hitNode.label,
        role: role.toUpperCase(),
        shape: formatNodeShape(hitNode),
        dataflow: formatNodeDataflow(hitNode),
        params: hitNode.params ? fmtParams(hitNode.params) : null,
        formula: stageMatch ? curStage.formula : (hitNode.description ?? null),
        x: Math.min(bounds.width - 280, Math.max(12, e.clientX - bounds.left + 16)),
        y: Math.min(bounds.height - 150, Math.max(12, e.clientY - bounds.top + 16)),
      })
    }

    const onPointerLeave = () => {
      setTooltip(null)
    }

    const onClick = (e: MouseEvent) => {
      const dist = Math.hypot(e.clientX - downX, e.clientY - downY)
      if (dist > 5) return
      const hitNode = hitTest(e.clientX, e.clientY)
      onSelectNodeRef.current(hitNode ? hitNode.id : null)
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
    const projVec = new THREE.Vector3()

    const animate = (now: number) => {
      rafId = requestAnimationFrame(animate)
      const dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000))
      lastTime = now

      const {
        activeStage: curStage,
        selectedNodeId: curSelected,
        isPlaying: playing,
        followCamera: camFollow,
        playbackSpeed: speed,
      } = animStateRef.current

      elapsed += dt * (playing ? Math.max(0.25, speed) : 0.35)
      const stageTargetSet = new Set(curStage?.targetNodeIds ?? [])
      const flowFromSet = new Set(curStage?.edgeFlowFromIds ?? [])
      const flowToSet = new Set(curStage?.edgeFlowToIds ?? [])

      // Animate procedural 3D models & highlight active/selected nodes
      for (const h of handles) {
        const isStageActive = stageTargetSet.has(h.nodeId)
        const isSelected = curSelected === h.nodeId
        if (h.update) {
          h.update(elapsed, speed, isStageActive || isSelected, (elapsed % 2) / 2)
        }
        for (const mat of h.highlightMaterials) {
          if (isSelected) {
            mat.emissiveIntensity = 0.85 + 0.35 * Math.sin(elapsed * 5)
          } else if (isStageActive) {
            mat.emissiveIntensity = 0.65 + 0.3 * Math.sin(elapsed * 4)
          } else {
            mat.emissiveIntensity = 0.2
          }
        }
      }

      // Animate glowing data packets along conduits
      for (const c of conduits) {
        const isHot =
          stageTargetSet.has(c.fromId) ||
          stageTargetSet.has(c.toId) ||
          flowFromSet.has(c.fromId) ||
          flowToSet.has(c.toId)
        c.material.emissiveIntensity = isHot ? 0.95 : 0.22
        c.material.opacity = isHot ? 0.95 : 0.48
        const rate = isHot ? 0.55 * Math.max(0.5, speed) : 0.16 * Math.max(0.35, speed)
        for (const p of c.packets) {
          const t = (elapsed * rate + p.offset) % 1
          c.curve.getPointAt(t, p.mesh.position)
          const s = isHot ? 1.35 : 0.72
          p.mesh.scale.setScalar(s)
          p.mesh.visible = isHot || playing
        }
      }

      // Smoothly lerp camera when followCamera is enabled and user isn't overriding
      const camState = cameraRefs.current
      if (
        camFollow &&
        !camState.isDragging &&
        now > camState.userOverrideUntil &&
        camState.lerpTargetLook &&
        camState.lerpTargetPos
      ) {
        controls.target.lerp(camState.lerpTargetLook, 0.06)
        camera.position.lerp(camState.lerpTargetPos, 0.045)
        if (camera.position.distanceTo(camState.lerpTargetPos) < 0.25) {
          camState.lerpTargetPos = null
          camState.lerpTargetLook = null
        }
      }

      controls.update()
      renderer.render(scene, camera)

      // Update crisp HUD floating labels with overlap culling (cap at 7 visible chips)
      if (overlayEl) {
        const w = renderer.domElement.clientWidth
        const h = renderer.domElement.clientHeight
        const placedRects: Array<{ x1: number; y1: number; x2: number; y2: number }> = []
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

          const box = { x1: sx - 4, y1: sy - 14, x2: sx + 150, y2: sy + 16 }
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
          chip.style.transform = `translate3d(${Math.round(sx)}px, ${Math.round(sy)}px, 0)`
          chip.classList.toggle('is-active', stageTargetSet.has(entry.nodeId))
          chip.classList.toggle('is-selected', entry.nodeId === curSelected)
        }
      }
    }

    rafId = requestAnimationFrame(animate)

    return () => {
      cancelAnimationFrame(rafId)
      resizeObserver.disconnect()
      controls.removeEventListener('start', onControlStart)
      controls.removeEventListener('end', onControlEnd)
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
  }, [layout, spec, preset, selectedLayer, selectedVisionLayer, displayTokens, displayVisionGrid])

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
          minHeight: 340,
          padding: 32,
          background: '#0b101b',
          color: '#e2e8f0',
          borderRadius: 8,
          textAlign: 'center',
        }}
      >
        <h3 style={{ margin: '0 0 8px', fontSize: 16 }}>WebGL2 3D Context Unavailable</h3>
        <p style={{ margin: 0, maxWidth: 460, fontSize: 13, color: '#94a3b8' }}>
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
        minHeight: 420,
        overflow: 'hidden',
        background: '#080d18',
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
        }}
      />

      {/* Active Flow Stage Telemetry HUD */}
      {activeStage && (
        <div
          className="scene3d-stage-hud"
          style={{
            position: 'absolute',
            top: 12,
            left: 12,
            maxWidth: 410,
            padding: '10px 14px',
            borderRadius: 10,
            background: 'rgba(15, 23, 42, 0.84)',
            border: '1px solid rgba(56, 189, 248, 0.35)',
            backdropFilter: 'blur(8px)',
            color: '#f1f5f9',
            pointerEvents: 'none',
            fontSize: 12,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}>
            <span
              style={{
                padding: '2px 7px',
                borderRadius: 4,
                fontSize: 10,
                fontWeight: 700,
                letterSpacing: '0.04em',
                textTransform: 'uppercase',
                background: 'rgba(56, 189, 248, 0.18)',
                color: '#7dd3fc',
              }}
            >
              {activeStage.role}
            </span>
            <strong style={{ fontSize: 13 }}>{activeStage.title}</strong>
          </div>
          <div style={{ color: '#94a3b8', marginBottom: 4 }}>{activeStage.subtitle}</div>
          <div
            style={{
              fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace',
              fontSize: 11,
              color: '#a7f3d0',
              marginBottom: 2,
            }}
          >
            {activeStage.formula}
          </div>
          <div
            style={{
              fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace',
              fontSize: 11,
              color: '#cbd5e1',
            }}
          >
            Shape: {activeStage.tensorShape}
          </div>
        </div>
      )}

      {/* Raycast Hover Tooltip */}
      {tooltip && (
        <div
          className="scene3d-tooltip"
          style={{
            position: 'absolute',
            left: tooltip.x,
            top: tooltip.y,
            width: 268,
            padding: '10px 12px',
            borderRadius: 8,
            background: 'rgba(9, 14, 26, 0.94)',
            border: '1px solid rgba(148, 163, 184, 0.38)',
            boxShadow: '0 10px 24px rgba(0, 0, 0, 0.5)',
            color: '#f8fafc',
            pointerEvents: 'none',
            fontSize: 12,
            zIndex: 20,
          }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6, marginBottom: 4 }}>
            <strong style={{ fontSize: 12.5 }}>{tooltip.label}</strong>
            <span style={{ fontSize: 10, color: '#7dd3fc', fontWeight: 700 }}>{tooltip.role}</span>
          </div>
          <div style={{ fontFamily: 'ui-monospace, monospace', fontSize: 11, color: '#a7f3d0', marginBottom: 3 }}>
            {tooltip.shape}
          </div>
          <div style={{ fontSize: 11, color: '#cbd5e1', marginBottom: tooltip.formula ? 4 : 0 }}>
            Flow: {tooltip.dataflow}
            {tooltip.params ? ` | ${tooltip.params} params` : ''}
          </div>
          {tooltip.formula && (
            <div style={{ fontFamily: 'ui-monospace, monospace', fontSize: 10.5, color: '#fde68a', borderTop: '1px solid rgba(148,163,184,0.2)', paddingTop: 4 }}>
              {tooltip.formula}
            </div>
          )}
        </div>
      )}

      {/* Compact inline styles for HUD chips */}
      <style>{`
        .scene3d-hud-chip {
          position: absolute;
          top: 0;
          left: 0;
          display: inline-flex;
          align-items: center;
          gap: 6px;
          padding: 3px 8px;
          border-radius: 5px;
          background: rgba(15, 23, 42, 0.78);
          border: 1px solid rgba(148, 163, 184, 0.32);
          color: #e2e8f0;
          font-size: 11px;
          font-weight: 600;
          white-space: nowrap;
          backdrop-filter: blur(4px);
          transition: border-color 0.15s ease, background 0.15s ease;
        }
        .scene3d-hud-chip.is-active {
          border-color: rgba(56, 189, 248, 0.85);
          background: rgba(14, 116, 144, 0.85);
          color: #ffffff;
        }
        .scene3d-hud-chip.is-selected {
          border-color: rgba(251, 191, 36, 0.95);
          background: rgba(120, 53, 15, 0.88);
          color: #fef3c7;
        }
        .scene3d-hud-dim {
          font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
          font-size: 10px;
          color: #93c5fd;
          font-weight: 500;
        }
      `}</style>
    </div>
  )
}

export default Scene3DCanvas
