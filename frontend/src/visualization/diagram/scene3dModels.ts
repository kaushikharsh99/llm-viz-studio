import * as THREE from 'three'
import type { ArchSpec } from '../../engine/spec'
import type { DetailPreset, LayoutedNode } from '../../engine/semantic/types'
import type { MaskMode, TensorRole } from '../../engine/semantic/tensorScene'

export type ExtendedRole = TensorRole | 'input' | 'tokenizer' | 'output'

export interface RolePalette {
  base: string
  highlight: string
  dark: string
  emissive: string
}

export const ROLE_PALETTES: Record<ExtendedRole, RolePalette> = {
  weights: {
    base: '#5b72c8',
    highlight: '#aab7ee',
    dark: '#2e3e7a',
    emissive: '#1e2c5c',
  },
  activation: {
    base: '#38a88b',
    highlight: '#9ce6d3',
    dark: '#195c4a',
    emissive: '#134739',
  },
  aggregate: {
    base: '#d89742',
    highlight: '#fbe0ae',
    dark: '#7c4f18',
    emissive: '#54320c',
  },
  vision: {
    base: '#8b5fc7',
    highlight: '#d9bff8',
    dark: '#4a2c75',
    emissive: '#311a52',
  },
  adapter: {
    base: '#c7548e',
    highlight: '#f7b9d8',
    dark: '#6b2248',
    emissive: '#471530',
  },
  input: {
    base: '#3b82f6',
    highlight: '#93c5fd',
    dark: '#1e3a8a',
    emissive: '#172554',
  },
  tokenizer: {
    base: '#06b6d4',
    highlight: '#67e8f9',
    dark: '#155e75',
    emissive: '#0e4152',
  },
  output: {
    base: '#10b981',
    highlight: '#6ee7b7',
    dark: '#065f46',
    emissive: '#064e3b',
  },
}

/**
 * Tracks all GPU resources allocated for a 3D scene build so unmount or rebuild
 * disposes geometries, materials, and canvas textures cleanly with zero leaks.
 */
export class ResourceRegistry {
  private geometries = new Set<THREE.BufferGeometry>()
  private materials = new Set<THREE.Material>()
  private textures = new Set<THREE.Texture>()

  trackGeo<T extends THREE.BufferGeometry>(geo: T): T {
    this.geometries.add(geo)
    return geo
  }

  trackMat<T extends THREE.Material>(mat: T): T {
    this.materials.add(mat)
    return mat
  }

  trackTex<T extends THREE.Texture>(tex: T): T {
    this.textures.add(tex)
    return tex
  }

  disposeAll(): void {
    for (const g of this.geometries) g.dispose()
    for (const m of this.materials) m.dispose()
    for (const t of this.textures) t.dispose()
    this.geometries.clear()
    this.materials.clear()
    this.textures.clear()
  }
}

export interface TokenDisplayItem {
  index: number
  text: string
  tokenId: number
}

export interface VisionGridDisplay {
  rows: number
  cols: number
  patchSize: number
  numPatches: number
  hasCls: boolean
  numRegisters: number
  spatialMergeSize: number
}

export interface AttentionMatrixDisplay {
  size: number
  mask: 'causal' | 'bidirectional' | 'windowed' | 'sliding_window' | 'prefix_bidirectional' | 'cross_attention'
  weights: number[][]
}

export interface MoeRoutingDisplay {
  numExperts: number
  expertsPerTok: number
  activeExperts: number[]
  gateWeights: number[]
}

export interface PredictionDisplay {
  label: string
  prob: number
}

export interface SceneModelAnimHandle {
  nodeId: string
  kind: string
  stream?: 'vision' | 'cross' | 'text'
  group: THREE.Group
  interactiveMeshes: THREE.Object3D[]
  highlightMaterials: THREE.MeshStandardMaterial[]
  update?: (elapsed: number, speed: number, isActiveStage: boolean, stageProgress: number) => void
  updateSoftmax?: (matrix: AttentionMatrixDisplay | undefined, pulseRow: number) => void
  updateMoe?: (routing: MoeRoutingDisplay | undefined) => void
  updatePredictions?: (preds: PredictionDisplay[] | undefined) => void
  updateEmbedRows?: (tokens: TokenDisplayItem[]) => void
}

function makeCanvas(w: number, h: number): HTMLCanvasElement | null {
  if (typeof document === 'undefined') return null
  const canvas = document.createElement('canvas')
  canvas.width = w
  canvas.height = h
  return canvas
}

/**
 * Generates a bbycroft/llm-viz inspired multi-scale power-of-16 grid texture
 * with 1-unit, 16-unit, and 256-unit structural lines plus crisp border shading.
 */
export function createMultiScaleGridTexture(
  reg: ResourceRegistry,
  palette: RolePalette,
  preset: DetailPreset = 2,
): THREE.Texture | null {
  const size = 512
  const canvas = makeCanvas(size, size)
  if (!canvas) return null
  const ctx = canvas.getContext('2d')
  if (!ctx) return null

  const grad = ctx.createLinearGradient(0, 0, size, size)
  grad.addColorStop(0, palette.base)
  grad.addColorStop(1, palette.dark)
  ctx.fillStyle = grad
  ctx.fillRect(0, 0, size, size)

  // Scale 1: Fine 1-unit grid (32 subdivisions -> 16px each)
  if (preset >= 2) {
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.10)'
    ctx.lineWidth = 1
    const step1 = size / 32
    ctx.beginPath()
    for (let i = 1; i < 32; i++) {
      const p = i * step1
      ctx.moveTo(p, 0)
      ctx.lineTo(p, size)
      ctx.moveTo(0, p)
      ctx.lineTo(size, p)
    }
    ctx.stroke()
  }

  // Scale 16: Medium 16-unit grid (8 subdivisions -> 64px each)
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.28)'
  ctx.lineWidth = 1.5
  const step16 = size / 8
  ctx.beginPath()
  for (let i = 1; i < 8; i++) {
    const p = i * step16
    ctx.moveTo(p, 0)
    ctx.lineTo(p, size)
    ctx.moveTo(0, p)
    ctx.lineTo(size, p)
  }
  ctx.stroke()

  // Scale 256: Major block quadrant dividers & outer frame
  ctx.strokeStyle = palette.highlight
  ctx.globalAlpha = 0.72
  ctx.lineWidth = 3
  ctx.beginPath()
  ctx.moveTo(size / 2, 0)
  ctx.lineTo(size / 2, size)
  ctx.moveTo(0, size / 2)
  ctx.lineTo(size, size / 2)
  ctx.stroke()

  ctx.lineWidth = 5
  ctx.strokeRect(2.5, 2.5, size - 5, size - 5)
  ctx.globalAlpha = 1

  const tex = new THREE.CanvasTexture(canvas)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.wrapS = THREE.RepeatWrapping
  tex.wrapT = THREE.RepeatWrapping
  tex.anisotropy = 4
  return reg.trackTex(tex)
}

function createTextTileTexture(
  reg: ResourceRegistry,
  title: string,
  subtitle: string,
  bgHex: string,
  accentHex: string,
): THREE.Texture | null {
  const canvas = makeCanvas(256, 128)
  if (!canvas) return null
  const ctx = canvas.getContext('2d')
  if (!ctx) return null

  ctx.fillStyle = bgHex
  ctx.fillRect(0, 0, 256, 128)

  ctx.strokeStyle = accentHex
  ctx.lineWidth = 4
  ctx.strokeRect(4, 4, 248, 120)

  ctx.fillStyle = '#f8fafc'
  ctx.font = 'bold 34px ui-monospace, SFMono-Regular, Menlo, monospace'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  const cleanTitle = title.length > 10 ? `${title.slice(0, 9)}..` : title
  ctx.fillText(cleanTitle, 128, 50)

  if (subtitle) {
    ctx.fillStyle = accentHex
    ctx.font = '600 20px ui-monospace, SFMono-Regular, Menlo, monospace'
    ctx.fillText(subtitle, 128, 96)
  }

  const tex = new THREE.CanvasTexture(canvas)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.anisotropy = 4
  return reg.trackTex(tex)
}

function createSyntheticRgbPlaneTexture(
  reg: ResourceRegistry,
  channel: 'r' | 'g' | 'b',
  rows: number,
  cols: number,
): THREE.Texture | null {
  const size = 256
  const canvas = makeCanvas(size, size)
  if (!canvas) return null
  const ctx = canvas.getContext('2d')
  if (!ctx) return null

  const grad = ctx.createRadialGradient(108, 96, 16, 128, 128, 160)
  if (channel === 'r') {
    grad.addColorStop(0, '#ff7b7b')
    grad.addColorStop(0.55, '#b91c1c')
    grad.addColorStop(1, '#450a0a')
  } else if (channel === 'g') {
    grad.addColorStop(0, '#86efac')
    grad.addColorStop(0.55, '#15803d')
    grad.addColorStop(1, '#052e16')
  } else {
    grad.addColorStop(0, '#93c5fd')
    grad.addColorStop(0.55, '#1d4ed8')
    grad.addColorStop(1, '#172554')
  }
  ctx.fillStyle = grad
  ctx.fillRect(0, 0, size, size)

  // Draw geometric silhouette (sun + mountain/horizon pattern) so spatial patch grid is legible
  ctx.fillStyle = 'rgba(255,255,255,0.22)'
  ctx.beginPath()
  ctx.arc(178, 72, 26, 0, Math.PI * 2)
  ctx.fill()
  ctx.beginPath()
  ctx.moveTo(0, 210)
  ctx.lineTo(86, 118)
  ctx.lineTo(154, 174)
  ctx.lineTo(208, 134)
  ctx.lineTo(256, 198)
  ctx.lineTo(256, 256)
  ctx.lineTo(0, 256)
  ctx.closePath()
  ctx.fill()

  // Crisp patch grid lines
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.42)'
  ctx.lineWidth = 1.5
  const rCount = Math.max(2, Math.min(16, rows))
  const cCount = Math.max(2, Math.min(16, cols))
  ctx.beginPath()
  for (let r = 1; r < rCount; r++) {
    const y = (r / rCount) * size
    ctx.moveTo(0, y)
    ctx.lineTo(size, y)
  }
  for (let c = 1; c < cCount; c++) {
    const x = (c / cCount) * size
    ctx.moveTo(x, 0)
    ctx.lineTo(x, size)
  }
  ctx.stroke()

  ctx.strokeStyle = 'rgba(255,255,255,0.85)'
  ctx.lineWidth = 3
  ctx.strokeRect(1.5, 1.5, size - 3, size - 3)

  const tex = new THREE.CanvasTexture(canvas)
  tex.colorSpace = THREE.SRGBColorSpace
  return reg.trackTex(tex)
}

function attachInteractive(mesh: THREE.Object3D, nodeId: string, node: LayoutedNode | null): void {
  mesh.userData = { nodeId, node }
}

function addWireframeEdges(
  reg: ResourceRegistry,
  parent: THREE.Object3D,
  geo: THREE.BufferGeometry,
  colorHex: string,
  opacity = 0.5,
): THREE.LineSegments {
  const edges = reg.trackGeo(new THREE.EdgesGeometry(geo))
  const mat = reg.trackMat(
    new THREE.LineBasicMaterial({
      color: colorHex,
      transparent: opacity < 1,
      opacity,
    }),
  )
  const seg = new THREE.LineSegments(edges, mat)
  parent.add(seg)
  return seg
}

function makeStandardMat(
  reg: ResourceRegistry,
  palette: RolePalette,
  tex: THREE.Texture | null,
  opts?: { opacity?: number; roughness?: number; metalness?: number; emissiveIntensity?: number },
): THREE.MeshStandardMaterial {
  const opacity = opts?.opacity ?? 0.96
  return reg.trackMat(
    new THREE.MeshStandardMaterial({
      color: tex ? '#ffffff' : palette.base,
      map: tex ?? null,
      emissive: palette.emissive,
      emissiveIntensity: opts?.emissiveIntensity ?? 0.25,
      roughness: opts?.roughness ?? 0.42,
      metalness: opts?.metalness ?? 0.18,
      transparent: opacity < 1,
      opacity,
    }),
  )
}

/**
 * 1. Input Token Stream + Tokenizer Prism Gate
 */
export function buildTokenStreamAndTokenizerModel(
  reg: ResourceRegistry,
  nodeId: string,
  node: LayoutedNode | null,
  tokens: TokenDisplayItem[],
  width: number,
  height: number,
  depth: number,
): SceneModelAnimHandle {
  const group = new THREE.Group()
  const interactiveMeshes: THREE.Object3D[] = []
  const highlightMaterials: THREE.MeshStandardMaterial[] = []

  const shown = tokens.slice(0, 8)
  const count = Math.max(1, shown.length)
  const tileW = Math.min(width * 0.22, (width * 0.92) / count)
  const tileH = Math.max(0.55, height * 0.42)
  const tileD = Math.max(0.7, depth * 0.36)
  const spacing = tileW * 1.12
  const startX = -((count - 1) * spacing) / 2

  const tileMeshes: THREE.Mesh[] = []
  const tileGeo = reg.trackGeo(new THREE.BoxGeometry(tileW, tileH, tileD))

  for (let i = 0; i < count; i++) {
    const tok = shown[i] ?? { index: i, text: `t${i}`, tokenId: 100 + i * 37 }
    const tex = createTextTileTexture(
      reg,
      tok.text.trim() || `<${tok.index}>`,
      `#${tok.tokenId}`,
      '#0f2942',
      '#38bdf8',
    )
    const mat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#ffffff',
        map: tex,
        emissive: '#0284c7',
        emissiveIntensity: 0.28,
        roughness: 0.35,
        metalness: 0.2,
      }),
    )
    highlightMaterials.push(mat)
    const mesh = new THREE.Mesh(tileGeo, mat)
    mesh.position.set(startX + i * spacing, -height * 0.32, 0)
    attachInteractive(mesh, nodeId, node)
    group.add(mesh)
    interactiveMeshes.push(mesh)
    tileMeshes.push(mesh)
    addWireframeEdges(reg, mesh, tileGeo, '#7dd3fc', 0.6)
  }

  // Tokenizer Prism Gate sitting just above the incoming token tiles
  const gateGeo = reg.trackGeo(new THREE.CylinderGeometry(width * 0.42, width * 0.48, height * 0.28, 6))
  const gatePalette = ROLE_PALETTES.tokenizer
  const gateTex = createMultiScaleGridTexture(reg, gatePalette, 2)
  const gateMat = makeStandardMat(reg, gatePalette, gateTex, { opacity: 0.78, emissiveIntensity: 0.35 })
  highlightMaterials.push(gateMat)
  const gateMesh = new THREE.Mesh(gateGeo, gateMat)
  gateMesh.position.set(0, height * 0.22, 0)
  attachInteractive(gateMesh, nodeId, node)
  group.add(gateMesh)
  interactiveMeshes.push(gateMesh)
  addWireframeEdges(reg, gateMesh, gateGeo, gatePalette.highlight, 0.75)

  // Glowing scan bar sweeping across the Tokenizer Prism Gate
  const scanGeo = reg.trackGeo(new THREE.BoxGeometry(0.18, height * 0.36, tileD * 1.45))
  const scanMat = reg.trackMat(
    new THREE.MeshStandardMaterial({
      color: '#67e8f9',
      emissive: '#22d3ee',
      emissiveIntensity: 1.4,
      transparent: true,
      opacity: 0.85,
    }),
  )
  const scanBar = new THREE.Mesh(scanGeo, scanMat)
  scanBar.position.set(0, height * 0.22, 0)
  group.add(scanBar)

  return {
    nodeId,
    kind: 'tokens_io',
    group,
    interactiveMeshes,
    highlightMaterials,
    update: (elapsed, _speed, isActive) => {
      const span = Math.max(1.5, width * 0.42)
      scanBar.position.x = Math.sin(elapsed * 2.4) * span
      scanMat.emissiveIntensity = isActive ? 1.8 : 0.7
      tileMeshes.forEach((m, idx) => {
        const wave = Math.sin(elapsed * 3.5 - idx * 0.55)
        m.position.y = -height * 0.32 + (isActive ? Math.max(0, wave) * 0.24 : 0)
        const mat = m.material as THREE.MeshStandardMaterial
        mat.emissiveIntensity = isActive ? 0.35 + Math.max(0, wave) * 0.65 : 0.18
      })
    },
  }
}

/**
 * 2. Embedding LUT Matrix Bed with lit active token rows
 */
export function buildEmbeddingLutBedModel(
  reg: ResourceRegistry,
  nodeId: string,
  node: LayoutedNode | null,
  tokens: TokenDisplayItem[],
  width: number,
  height: number,
  depth: number,
  preset: DetailPreset,
): SceneModelAnimHandle {
  const group = new THREE.Group()
  const interactiveMeshes: THREE.Object3D[] = []
  const highlightMaterials: THREE.MeshStandardMaterial[] = []

  const palette = ROLE_PALETTES.weights
  const tex = createMultiScaleGridTexture(reg, palette, preset)
  const bedGeo = reg.trackGeo(new THREE.BoxGeometry(width, height * 0.75, depth))
  const bedMat = makeStandardMat(reg, palette, tex, { opacity: 0.92 })
  highlightMaterials.push(bedMat)
  const bedMesh = new THREE.Mesh(bedGeo, bedMat)
  attachInteractive(bedMesh, nodeId, node)
  group.add(bedMesh)
  interactiveMeshes.push(bedMesh)
  addWireframeEdges(reg, bedMesh, bedGeo, palette.highlight, 0.55)

  // Lit active lookup rows on the front/top face of the LUT slab
  const rowBars: THREE.Mesh[] = []
  const rowCount = 6
  const rowGeo = reg.trackGeo(new THREE.BoxGeometry(width * 0.96, height * 0.11, depth * 1.06))
  for (let i = 0; i < rowCount; i++) {
    const mat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#38bdf8',
        emissive: '#0ea5e9',
        emissiveIntensity: 0.9,
        transparent: true,
        opacity: 0.9,
      }),
    )
    const bar = new THREE.Mesh(rowGeo, mat)
    bar.visible = i < tokens.length
    group.add(bar)
    rowBars.push(bar)
  }

  const placeRows = (toks: TokenDisplayItem[]) => {
    const active = toks.slice(0, rowCount)
    rowBars.forEach((bar, i) => {
      const tok = active[i]
      if (!tok) {
        bar.visible = false
        return
      }
      bar.visible = true
      const slot = ((tok.tokenId % 11) / 10) - 0.5
      bar.position.set(0, slot * height * 0.58, 0)
    })
  }
  placeRows(tokens)

  return {
    nodeId,
    kind: 'embedding',
    group,
    interactiveMeshes,
    highlightMaterials,
    updateEmbedRows: placeRows,
    update: (elapsed, _speed, isActive) => {
      rowBars.forEach((bar, i) => {
        if (!bar.visible) return
        const mat = bar.material as THREE.MeshStandardMaterial
        const pulse = 0.5 + 0.5 * Math.sin(elapsed * 4.2 - i * 0.7)
        mat.emissiveIntensity = isActive ? 0.75 + pulse * 1.35 : 0.3
      })
    },
  }
}

/**
 * 3. Vision RGB Image Planes + Sliding Conv2d/3d Patchify Kernel
 */
export function buildVisionImagePatchifyModel(
  reg: ResourceRegistry,
  nodeId: string,
  node: LayoutedNode | null,
  visionGrid: VisionGridDisplay,
  width: number,
  height: number,
  depth: number,
  isPatchEmbed: boolean,
): SceneModelAnimHandle {
  const group = new THREE.Group()
  const interactiveMeshes: THREE.Object3D[] = []
  const highlightMaterials: THREE.MeshStandardMaterial[] = []

  const planeW = Math.max(width * 0.82, 4.2)
  const planeH = Math.max(height * 1.45, 3.6)
  const channels: Array<'r' | 'g' | 'b'> = ['r', 'g', 'b']
  const planeGeo = reg.trackGeo(new THREE.PlaneGeometry(planeW, planeH))

  channels.forEach((ch, idx) => {
    const tex = createSyntheticRgbPlaneTexture(reg, ch, visionGrid.rows, visionGrid.cols)
    const mat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        map: tex,
        transparent: true,
        opacity: 0.74,
        side: THREE.DoubleSide,
        roughness: 0.4,
        emissive: ch === 'r' ? '#7f1d1d' : ch === 'g' ? '#14532d' : '#1e3a8a',
        emissiveIntensity: 0.22,
      }),
    )
    highlightMaterials.push(mat)
    const plane = new THREE.Mesh(planeGeo, mat)
    plane.position.set(0, 0, (idx - 1) * Math.max(0.32, depth * 0.14))
    attachInteractive(plane, nodeId, node)
    group.add(plane)
    interactiveMeshes.push(plane)
  })

  // Animated glowing 3D Patch Kernel sweeping across spatial grid cells
  const gridCols = Math.max(2, Math.min(12, visionGrid.cols))
  const gridRows = Math.max(2, Math.min(12, visionGrid.rows))
  const cellW = planeW / gridCols
  const cellH = planeH / gridRows
  const kernelDepth = Math.max(1.0, depth * 0.55)
  const kernelGeo = reg.trackGeo(new THREE.BoxGeometry(cellW * 1.06, cellH * 1.06, kernelDepth))
  const kernelMat = reg.trackMat(
    new THREE.MeshStandardMaterial({
      color: '#c084fc',
      emissive: '#a855f7',
      emissiveIntensity: 1.2,
      transparent: true,
      opacity: 0.32,
    }),
  )
  const kernelMesh = new THREE.Mesh(kernelGeo, kernelMat)
  addWireframeEdges(reg, kernelMesh, kernelGeo, '#f5d0fe', 0.95)
  group.add(kernelMesh)

  // Extruded patch output tiles emerging above/in front when patch_embed is rendered
  const extrudedPatches: THREE.Mesh[] = []
  if (isPatchEmbed) {
    const tileGeo = reg.trackGeo(new THREE.BoxGeometry(cellW * 0.76, cellH * 0.76, 0.42))
    for (let i = 0; i < 6; i++) {
      const pMat = reg.trackMat(
        new THREE.MeshStandardMaterial({
          color: '#a855f7',
          emissive: '#7e22ce',
          emissiveIntensity: 0.5,
          roughness: 0.3,
        }),
      )
      const pMesh = new THREE.Mesh(tileGeo, pMat)
      pMesh.position.set(-planeW * 0.38 + i * (planeW * 0.15), planeH * 0.56, 0.55)
      attachInteractive(pMesh, nodeId, node)
      group.add(pMesh)
      interactiveMeshes.push(pMesh)
      extrudedPatches.push(pMesh)
    }
  }

  return {
    nodeId,
    kind: isPatchEmbed ? 'patch_embed' : 'image_input',
    group,
    interactiveMeshes,
    highlightMaterials,
    update: (elapsed, speed, isActive) => {
      const totalCells = gridRows * gridCols
      const cellFloat = (elapsed * 2.2 * Math.max(0.4, speed)) % totalCells
      const idx = Math.floor(cellFloat)
      const r = Math.floor(idx / gridCols)
      const c = idx % gridCols
      const x = -planeW / 2 + (c + 0.5) * cellW
      const y = planeH / 2 - (r + 0.5) * cellH
      kernelMesh.position.set(x, y, 0.15)
      kernelMat.emissiveIntensity = isActive ? 1.55 : 0.65
      extrudedPatches.forEach((p, i) => {
        const pMat = p.material as THREE.MeshStandardMaterial
        const pulse = 0.5 + 0.5 * Math.sin(elapsed * 4 - i * 0.6)
        p.position.z = 0.55 + (isActive ? pulse * 0.35 : 0)
        pMat.emissiveIntensity = isActive ? 0.5 + pulse * 0.9 : 0.25
      })
    },
  }
}

/**
 * 4. [CLS] + Register Crystal Octahedrons
 */
export function buildClsRegisterCrystalModel(
  reg: ResourceRegistry,
  nodeId: string,
  node: LayoutedNode | null,
  hasCls: boolean,
  numRegisters: number,
  width: number,
  height: number,
): SceneModelAnimHandle {
  const group = new THREE.Group()
  const interactiveMeshes: THREE.Object3D[] = []
  const highlightMaterials: THREE.MeshStandardMaterial[] = []
  const crystals: THREE.Mesh[] = []

  const total = (hasCls ? 1 : 0) + Math.min(4, numRegisters)
  const count = Math.max(1, total)
  const radius = Math.max(0.42, Math.min(0.85, height * 0.45))
  const geo = reg.trackGeo(new THREE.OctahedronGeometry(radius, 0))
  const span = Math.min(width * 0.7, count * radius * 2.6)

  for (let i = 0; i < count; i++) {
    const isCls = hasCls && i === 0
    const mat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: isCls ? '#fbbf24' : '#c084fc',
        emissive: isCls ? '#d97706' : '#7e22ce',
        emissiveIntensity: 0.65,
        roughness: 0.18,
        metalness: 0.55,
      }),
    )
    highlightMaterials.push(mat)
    const mesh = new THREE.Mesh(geo, mat)
    const x = count === 1 ? 0 : -span / 2 + (i / (count - 1)) * span
    mesh.position.set(x, 0, 0)
    attachInteractive(mesh, nodeId, node)
    group.add(mesh)
    interactiveMeshes.push(mesh)
    crystals.push(mesh)
    addWireframeEdges(reg, mesh, geo, '#fef3c7', 0.7)
  }

  return {
    nodeId,
    kind: 'vision_cls_reg',
    group,
    interactiveMeshes,
    highlightMaterials,
    update: (elapsed, _speed, isActive) => {
      crystals.forEach((c, idx) => {
        c.rotation.y = elapsed * (isActive ? 1.8 : 0.6) + idx * 0.8
        c.position.y = Math.sin(elapsed * 2.5 + idx) * (isActive ? 0.18 : 0.06)
      })
    },
  }
}

/**
 * 5. RoPE / 2D RoPE / M-RoPE Helical Phase Rings
 */
export function buildRopeHelixModel(
  reg: ResourceRegistry,
  nodeId: string,
  node: LayoutedNode | null,
  variant: 'rope' | 'rope_2d' | 'mrope',
  width: number,
  height: number,
): SceneModelAnimHandle {
  const group = new THREE.Group()
  const interactiveMeshes: THREE.Object3D[] = []
  const highlightMaterials: THREE.MeshStandardMaterial[] = []
  const rings: THREE.Mesh[] = []

  const ringCount = variant === 'mrope' ? 3 : variant === 'rope_2d' ? 2 : 1
  const ringColors = ['#38bdf8', '#f472b6', '#fbbf24']
  const radius = Math.max(0.85, Math.min(1.65, Math.max(height * 0.72, width * 0.16)))
  const torusGeo = reg.trackGeo(new THREE.TorusGeometry(radius, 0.11, 14, 48))

  for (let i = 0; i < ringCount; i++) {
    const mat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: ringColors[i],
        emissive: ringColors[i],
        emissiveIntensity: 0.65,
        roughness: 0.25,
        metalness: 0.45,
      }),
    )
    highlightMaterials.push(mat)
    const ring = new THREE.Mesh(torusGeo, mat)
    if (ringCount === 3) {
      if (i === 0) ring.rotation.set(Math.PI / 2, 0, 0)
      else if (i === 1) ring.rotation.set(0, Math.PI / 4, Math.PI / 2)
      else ring.rotation.set(Math.PI / 4, Math.PI / 3, 0)
    } else if (ringCount === 2) {
      ring.rotation.set(i === 0 ? Math.PI / 2 : 0, i === 1 ? Math.PI / 2 : 0, 0)
    } else {
      ring.rotation.set(Math.PI / 2.4, 0, 0)
    }
    attachInteractive(ring, nodeId, node)
    group.add(ring)
    interactiveMeshes.push(ring)
    rings.push(ring)
  }

  // Helical phase strand winding through the center
  const helixPts: THREE.Vector3[] = []
  const turns = 2.5
  for (let i = 0; i <= 36; i++) {
    const t = i / 36
    const ang = t * Math.PI * 2 * turns
    helixPts.push(new THREE.Vector3(Math.cos(ang) * radius * 0.45, (t - 0.5) * radius * 1.9, Math.sin(ang) * radius * 0.45))
  }
  const helixCurve = new THREE.CatmullRomCurve3(helixPts)
  const helixGeo = reg.trackGeo(new THREE.TubeGeometry(helixCurve, 40, 0.08, 8, false))
  const helixMat = reg.trackMat(
    new THREE.MeshStandardMaterial({
      color: '#e0f2fe',
      emissive: '#7dd3fc',
      emissiveIntensity: 0.8,
    }),
  )
  const helixMesh = new THREE.Mesh(helixGeo, helixMat)
  attachInteractive(helixMesh, nodeId, node)
  group.add(helixMesh)
  interactiveMeshes.push(helixMesh)

  return {
    nodeId,
    kind: variant,
    group,
    interactiveMeshes,
    highlightMaterials,
    update: (elapsed, _speed, isActive) => {
      const rate = isActive ? 1.9 : 0.55
      rings.forEach((r, idx) => {
        r.rotation.z += 0.012 * rate * (idx % 2 === 0 ? 1 : -1)
        const mat = r.material as THREE.MeshStandardMaterial
        mat.emissiveIntensity = isActive ? 1.15 : 0.42
      })
      helixMesh.rotation.y = elapsed * rate
    },
  }
}

/**
 * 6. Multi-Head Attention Z-Fanout Prisms + GQA Grouping Conduits
 */
export function buildAttentionHeadFanoutModel(
  reg: ResourceRegistry,
  nodeId: string,
  node: LayoutedNode | null,
  numHeads: number,
  numKvHeads: number,
  isKvProj: boolean,
  width: number,
  height: number,
  depth: number,
  preset: DetailPreset,
): SceneModelAnimHandle {
  const group = new THREE.Group()
  const interactiveMeshes: THREE.Object3D[] = []
  const highlightMaterials: THREE.MeshStandardMaterial[] = []

  const qSlices = Math.min(8, Math.max(1, numHeads))
  const kvSlices = Math.max(1, Math.round((qSlices * Math.min(numHeads, numKvHeads)) / Math.max(1, numHeads)))
  const slices = isKvProj ? kvSlices : qSlices

  const palette = ROLE_PALETTES.weights
  const tex = createMultiScaleGridTexture(reg, palette, preset)
  const sliceDepth = Math.max(0.28, (depth / slices) * 0.68)
  const sliceGeo = reg.trackGeo(new THREE.BoxGeometry(width, height, sliceDepth))
  const zSpan = Math.max(depth * 0.85, slices * sliceDepth * 1.35)

  const sliceMeshes: THREE.Mesh[] = []
  for (let i = 0; i < slices; i++) {
    const mat = makeStandardMat(reg, palette, tex, { opacity: 0.94 })
    highlightMaterials.push(mat)
    const mesh = new THREE.Mesh(sliceGeo, mat)
    const z = slices === 1 ? 0 : -zSpan / 2 + (i / (slices - 1)) * zSpan
    mesh.position.set(0, 0, z)
    attachInteractive(mesh, nodeId, node)
    group.add(mesh)
    interactiveMeshes.push(mesh)
    sliceMeshes.push(mesh)
    addWireframeEdges(reg, mesh, sliceGeo, palette.highlight, 0.52)
  }

  // GQA Grouping Tubes when H_kv < H_q (showing shared KV groups fanning out to Q heads)
  if (isKvProj && numKvHeads < numHeads && kvSlices < qSlices) {
    const tubeMat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#67e8f9',
        emissive: '#0891b2',
        emissiveIntensity: 0.7,
        transparent: true,
        opacity: 0.78,
      }),
    )
    const groupSize = qSlices / kvSlices
    for (let q = 0; q < qSlices; q++) {
      const kvIdx = Math.min(kvSlices - 1, Math.floor(q / groupSize))
      const zKv = kvSlices === 1 ? 0 : -zSpan / 2 + (kvIdx / (kvSlices - 1)) * zSpan
      const zQ = qSlices === 1 ? 0 : -zSpan / 2 + (q / (qSlices - 1)) * zSpan
      const curve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(0, height * 0.5, zKv),
        new THREE.Vector3(-width * 0.14, height * 1.05, (zKv + zQ) * 0.5),
        new THREE.Vector3(0, height * 1.55, zQ),
      ])
      const tubeGeo = reg.trackGeo(new THREE.TubeGeometry(curve, 14, 0.06, 6, false))
      const tube = new THREE.Mesh(tubeGeo, tubeMat)
      group.add(tube)
    }
  }

  return {
    nodeId,
    kind: 'head_fanout',
    group,
    interactiveMeshes,
    highlightMaterials,
    update: (elapsed, _speed, isActive) => {
      sliceMeshes.forEach((m, idx) => {
        const mat = m.material as THREE.MeshStandardMaterial
        if (isActive) {
          const pulse = 0.5 + 0.5 * Math.sin(elapsed * 4.5 - idx * 0.55)
          mat.emissiveIntensity = 0.35 + pulse * 0.85
        } else {
          mat.emissiveIntensity = 0.22
        }
      })
    },
  }
}

/**
 * 7. Live 3D Q·K^T Softmax Heightfield Grid
 */
export function buildSoftmaxTerrainModel(
  reg: ResourceRegistry,
  nodeId: string,
  node: LayoutedNode | null,
  maskMode: MaskMode,
  initialMatrix: AttentionMatrixDisplay | undefined,
  width: number,
  height: number,
  depth: number,
): SceneModelAnimHandle {
  const group = new THREE.Group()
  const interactiveMeshes: THREE.Object3D[] = []
  const highlightMaterials: THREE.MeshStandardMaterial[] = []

  const gridSize = Math.max(4, Math.min(10, initialMatrix?.size ?? 8))
  const plateW = Math.max(width, 4.6)
  const plateD = Math.max(depth, 4.6)

  // Base plate
  const baseGeo = reg.trackGeo(new THREE.BoxGeometry(plateW, 0.28, plateD))
  const palette = ROLE_PALETTES.aggregate
  const baseTex = createMultiScaleGridTexture(reg, palette, 3)
  const baseMat = makeStandardMat(reg, palette, baseTex, { opacity: 0.92 })
  highlightMaterials.push(baseMat)
  const baseMesh = new THREE.Mesh(baseGeo, baseMat)
  baseMesh.position.set(0, -height * 0.35, 0)
  attachInteractive(baseMesh, nodeId, node)
  group.add(baseMesh)
  interactiveMeshes.push(baseMesh)
  addWireframeEdges(reg, baseMesh, baseGeo, palette.highlight, 0.7)

  const cellW = (plateW * 0.88) / gridSize
  const cellD = (plateD * 0.88) / gridSize
  const unitBarGeo = reg.trackGeo(new THREE.BoxGeometry(cellW * 0.84, 1, cellD * 0.84))
  const maxBarH = Math.max(2.2, height * 0.85)

  const cellMeshes: THREE.Mesh[][] = []
  for (let r = 0; r < gridSize; r++) {
    const row: THREE.Mesh[] = []
    for (let c = 0; c < gridSize; c++) {
      const mat = reg.trackMat(
        new THREE.MeshStandardMaterial({
          color: '#f59e0b',
          emissive: '#b45309',
          emissiveIntensity: 0.35,
          roughness: 0.32,
          metalness: 0.2,
        }),
      )
      const mesh = new THREE.Mesh(unitBarGeo, mat)
      const x = -((gridSize - 1) * cellW) / 2 + c * cellW
      const z = -((gridSize - 1) * cellD) / 2 + r * cellD
      mesh.position.set(x, -height * 0.35 + 0.14, z)
      attachInteractive(mesh, nodeId, node)
      group.add(mesh)
      interactiveMeshes.push(mesh)
      row.push(mesh)
    }
    cellMeshes.push(row)
  }

  let currentMatrix: AttentionMatrixDisplay | undefined = initialMatrix
  const applyMatrix = (matrix: AttentionMatrixDisplay | undefined, activeRow = -1) => {
    currentMatrix = matrix
    const matN = matrix?.weights?.length ?? 0
    for (let r = 0; r < gridSize; r++) {
      for (let c = 0; c < gridSize; c++) {
        const mesh = cellMeshes[r][c]
        const mat = mesh.material as THREE.MeshStandardMaterial
        let w = 0
        if (matN > 0) {
          const mr = Math.min(matN - 1, Math.floor((r / gridSize) * matN))
          const mc = Math.min(matN - 1, Math.floor((c / gridSize) * matN))
          w = matrix!.weights[mr]?.[mc] ?? 0
        } else {
          let allowed = true
          if (maskMode === 'causal') allowed = c <= r
          else if (maskMode === 'sliding_window') allowed = c <= r && r - c <= 2
          else if (maskMode === 'windowed_vision') allowed = Math.floor(r / 3) === Math.floor(c / 3)
          else if (maskMode === 'prefix_bidirectional') allowed = (r < 2 && c < 2) || c <= r
          if (allowed) {
            w = Math.max(0.08, 1 - Math.abs(r - c) * 0.22)
          }
        }

        const clamped = Math.max(0, Math.min(1, w))
        const masked = clamped <= 0.0001
        const barH = masked ? 0.06 : 0.18 + clamped * maxBarH
        mesh.scale.y = barH
        mesh.position.y = -height * 0.35 + 0.14 + barH * 0.5

        if (masked) {
          mat.color.set('#1e293b')
          mat.emissive.set('#0f172a')
          mat.emissiveIntensity = 0.1
        } else {
          const isPulseRow = r === activeRow
          const heat = Math.min(1, clamped * 1.45)
          mat.color.setRGB(0.18 + heat * 0.8, 0.72 + heat * 0.2, 0.45 - heat * 0.25)
          mat.emissive.setRGB(0.1 + heat * 0.65, 0.35 + heat * 0.35, 0.15)
          mat.emissiveIntensity = isPulseRow ? 1.15 : 0.35 + heat * 0.5
        }
      }
    }
  }

  applyMatrix(initialMatrix)

  return {
    nodeId,
    kind: 'softmax_terrain',
    group,
    interactiveMeshes,
    highlightMaterials,
    updateSoftmax: (matrix, pulseRow) => applyMatrix(matrix, pulseRow),
    update: (elapsed, _speed, isActive) => {
      const pulseRow = isActive ? Math.floor((elapsed * 2.2) % gridSize) : -1
      applyMatrix(currentMatrix, pulseRow)
    },
  }
}

/**
 * 8. MoE Router Manifold & Curved Bezier Expert Conduits
 */
export function buildMoeRouterManifoldModel(
  reg: ResourceRegistry,
  nodeId: string,
  node: LayoutedNode | null,
  numExperts: number,
  expertsPerTok: number,
  sharedExperts: number,
  initialRouting: MoeRoutingDisplay | undefined,
  width: number,
  height: number,
  depth: number,
  preset: DetailPreset,
): SceneModelAnimHandle {
  const group = new THREE.Group()
  const interactiveMeshes: THREE.Object3D[] = []
  const highlightMaterials: THREE.MeshStandardMaterial[] = []

  const shownExperts = Math.min(10, Math.max(4, numExperts))
  const routerGeo = reg.trackGeo(new THREE.BoxGeometry(width * 0.86, height * 0.28, depth * 0.42))
  const routerMat = makeStandardMat(reg, ROLE_PALETTES.aggregate, createMultiScaleGridTexture(reg, ROLE_PALETTES.aggregate, preset))
  highlightMaterials.push(routerMat)
  const routerMesh = new THREE.Mesh(routerGeo, routerMat)
  routerMesh.position.set(0, -height * 0.55, 0)
  attachInteractive(routerMesh, nodeId, node)
  group.add(routerMesh)
  interactiveMeshes.push(routerMesh)
  addWireframeEdges(reg, routerMesh, routerGeo, ROLE_PALETTES.aggregate.highlight, 0.65)

  const expW = Math.max(0.55, (width * 0.92) / shownExperts * 0.72)
  const expH = Math.max(1.1, height * 0.62)
  const expD = Math.max(0.8, depth * 0.48)
  const expGeo = reg.trackGeo(new THREE.BoxGeometry(expW, expH, expD))
  const expTex = createMultiScaleGridTexture(reg, ROLE_PALETTES.weights, preset)

  const barGeo = reg.trackGeo(new THREE.BoxGeometry(expW * 0.5, 1, expW * 0.5))
  const expertMeshes: THREE.Mesh[] = []
  const expertWireframes: THREE.LineSegments[] = []
  const gateBars: THREE.Mesh[] = []
  const conduitMeshes: THREE.Mesh[] = []
  const span = Math.max(width * 0.96, shownExperts * expW * 1.38)

  for (let i = 0; i < shownExperts; i++) {
    const x = -span / 2 + (i / (shownExperts - 1)) * span
    const z = ((i % 2) - 0.5) * depth * 0.38

    // Gate score bar on router manifold
    const barMat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#fbbf24',
        emissive: '#d97706',
        emissiveIntensity: 0.4,
      }),
    )
    const bar = new THREE.Mesh(barGeo, barMat)
    bar.position.set(x * 0.72, -height * 0.35, 0)
    group.add(bar)
    gateBars.push(bar)

    // Expert prism
    const eMat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#ffffff',
        map: expTex,
        emissive: '#3b82f6',
        emissiveIntensity: 0.55,
        transparent: true,
        opacity: 0.95,
      }),
    )
    const expMesh = new THREE.Mesh(expGeo, eMat)
    expMesh.position.set(x, height * 0.42, z)
    attachInteractive(expMesh, nodeId, node)
    group.add(expMesh)
    interactiveMeshes.push(expMesh)
    expertMeshes.push(expMesh)
    const wire = addWireframeEdges(reg, expMesh, expGeo, '#93c5fd', 0.7)
    expertWireframes.push(wire)

    // Curved Bezier conduit from Router bar to Expert prism
    const curve = new THREE.CubicBezierCurve3(
      new THREE.Vector3(x * 0.72, -height * 0.35, 0),
      new THREE.Vector3(x * 0.78, 0, z * 0.4),
      new THREE.Vector3(x * 0.96, height * 0.12, z * 0.8),
      new THREE.Vector3(x, height * 0.42 - expH * 0.5, z),
    )
    const tubeGeo = reg.trackGeo(new THREE.TubeGeometry(curve, 16, 0.06, 6, false))
    const tubeMat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#fbbf24',
        emissive: '#f59e0b',
        emissiveIntensity: 0.6,
        transparent: true,
        opacity: 0.85,
      }),
    )
    const tube = new THREE.Mesh(tubeGeo, tubeMat)
    group.add(tube)
    conduitMeshes.push(tube)
  }

  // Optional Shared Expert prism elevated in front
  if (sharedExperts > 0) {
    const sharedGeo = reg.trackGeo(new THREE.BoxGeometry(expW * 1.4, expH * 0.9, expD * 1.1))
    const sharedMat = makeStandardMat(reg, ROLE_PALETTES.activation, createMultiScaleGridTexture(reg, ROLE_PALETTES.activation, preset), {
      emissiveIntensity: 0.55,
    })
    highlightMaterials.push(sharedMat)
    const sharedMesh = new THREE.Mesh(sharedGeo, sharedMat)
    sharedMesh.position.set(0, height * 0.46, depth * 0.65)
    attachInteractive(sharedMesh, nodeId, node)
    group.add(sharedMesh)
    interactiveMeshes.push(sharedMesh)
    addWireframeEdges(reg, sharedMesh, sharedGeo, '#a7f3d0', 0.85)
  }

  const applyRouting = (routing: MoeRoutingDisplay | undefined) => {
    const activeWeightMap = new Map<number, number>()
    if (routing?.activeExperts?.length) {
      routing.activeExperts.forEach((expIdx, k) => {
        const slot = ((expIdx % shownExperts) + shownExperts) % shownExperts
        const w = routing.gateWeights?.[k] ?? 0.65
        activeWeightMap.set(slot, Math.max(activeWeightMap.get(slot) ?? 0, w))
      })
    } else {
      for (let k = 0; k < Math.min(expertsPerTok, shownExperts); k++) {
        activeWeightMap.set((k * 3 + 1) % shownExperts, 0.85)
      }
    }

    for (let i = 0; i < shownExperts; i++) {
      const isExpActive = activeWeightMap.has(i)
      const weight = isExpActive ? (activeWeightMap.get(i) ?? 0.75) : 0.04
      const barH = (isExpActive ? 0.24 : 0.08) + Math.max(0.02, weight) * (height * 0.48)
      gateBars[i].scale.y = barH
      gateBars[i].position.y = -height * 0.4 + barH * 0.5

      const eMat = expertMeshes[i].material as THREE.MeshStandardMaterial
      const cMat = conduitMeshes[i].material as THREE.MeshStandardMaterial
      const wMat = expertWireframes[i].material as THREE.LineBasicMaterial

      if (isExpActive) {
        eMat.opacity = 0.96
        eMat.wireframe = false
        eMat.emissive.set('#2563eb')
        eMat.emissiveIntensity = 0.72
        cMat.opacity = 0.95
        cMat.emissiveIntensity = 1.2
        wMat.opacity = 0.95
      } else {
        eMat.opacity = 0.14
        eMat.wireframe = true
        eMat.emissive.set('#1e293b')
        eMat.emissiveIntensity = 0.08
        cMat.opacity = 0.14
        cMat.emissiveIntensity = 0.08
        wMat.opacity = 0.22
      }
    }
  }
  applyRouting(initialRouting)

  return {
    nodeId,
    kind: 'moe_manifold',
    group,
    interactiveMeshes,
    highlightMaterials,
    updateMoe: applyRouting,
    update: (elapsed, _speed, isActive) => {
      conduitMeshes.forEach((tube, idx) => {
        const mat = tube.material as THREE.MeshStandardMaterial
        if (mat.opacity > 0.5) {
          const pulse = 0.5 + 0.5 * Math.sin(elapsed * 5 - idx)
          mat.emissiveIntensity = isActive ? 0.9 + pulse * 1.1 : 0.55
        }
      })
    },
  }
}

/**
 * 9. VLM 2x2 Spatial Merger Funnel
 */
export function buildSpatialMergerFunnelModel(
  reg: ResourceRegistry,
  nodeId: string,
  node: LayoutedNode | null,
  mergeSize: number,
  width: number,
  height: number,
  depth: number,
  preset: DetailPreset,
): SceneModelAnimHandle {
  const group = new THREE.Group()
  const interactiveMeshes: THREE.Object3D[] = []
  const highlightMaterials: THREE.MeshStandardMaterial[] = []

  const palette = ROLE_PALETTES.adapter
  const tex = createMultiScaleGridTexture(reg, palette, preset)
  const topR = Math.max(1.4, width * 0.42)
  const botR = Math.max(0.65, width * 0.18)
  const funnelGeo = reg.trackGeo(new THREE.CylinderGeometry(botR, topR, height * 0.9, 4))
  const funnelMat = makeStandardMat(reg, palette, tex, { opacity: 0.88, emissiveIntensity: 0.4 })
  highlightMaterials.push(funnelMat)
  const funnelMesh = new THREE.Mesh(funnelGeo, funnelMat)
  funnelMesh.rotation.y = Math.PI / 4
  attachInteractive(funnelMesh, nodeId, node)
  group.add(funnelMesh)
  interactiveMeshes.push(funnelMesh)
  addWireframeEdges(reg, funnelMesh, funnelGeo, palette.highlight, 0.85)

  // 4 converging patch input pipes for 2x2 merge
  const count = Math.min(4, Math.max(2, mergeSize * mergeSize))
  const pipeMat = reg.trackMat(
    new THREE.MeshStandardMaterial({
      color: '#f9a8d4',
      emissive: '#db2777',
      emissiveIntensity: 0.7,
    }),
  )
  const corners = [
    [-topR * 0.72, -topR * 0.45],
    [topR * 0.72, -topR * 0.45],
    [-topR * 0.72, topR * 0.45],
    [topR * 0.72, topR * 0.45],
  ]
  for (let i = 0; i < count; i++) {
    const [cx, cz] = corners[i % 4]
    const curve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(cx, -height * 0.75, cz * (depth > 2 ? 1 : 0.6)),
      new THREE.Vector3(cx * 0.45, -height * 0.15, cz * 0.4),
      new THREE.Vector3(0, height * 0.45, 0),
    ])
    const tubeGeo = reg.trackGeo(new THREE.TubeGeometry(curve, 12, 0.08, 6, false))
    group.add(new THREE.Mesh(tubeGeo, pipeMat))
  }

  return {
    nodeId,
    kind: 'spatial_merge',
    group,
    interactiveMeshes,
    highlightMaterials,
    update: (elapsed, _speed, isActive) => {
      pipeMat.emissiveIntensity = isActive ? 0.9 + 0.6 * Math.sin(elapsed * 4.5) : 0.45
    },
  }
}

/**
 * 10. Precision (+) Add / Fusion / Hadamard Ring
 */
export function buildRingOpModel(
  reg: ResourceRegistry,
  nodeId: string,
  node: LayoutedNode | null,
  mode: 'add' | 'fusion' | 'hadamard',
  radiusScale = 1.0,
): SceneModelAnimHandle {
  const group = new THREE.Group()
  const interactiveMeshes: THREE.Object3D[] = []
  const highlightMaterials: THREE.MeshStandardMaterial[] = []

  const color = mode === 'fusion' ? '#f472b6' : mode === 'hadamard' ? '#fbbf24' : '#34d399'
  const emissive = mode === 'fusion' ? '#be185d' : mode === 'hadamard' ? '#b45309' : '#059669'

  const r = 0.78 * radiusScale
  const ringGeo = reg.trackGeo(new THREE.TorusGeometry(r, 0.14 * radiusScale, 14, 36))
  const mat = reg.trackMat(
    new THREE.MeshStandardMaterial({
      color,
      emissive,
      emissiveIntensity: 0.75,
      roughness: 0.22,
      metalness: 0.45,
    }),
  )
  highlightMaterials.push(mat)
  const ring = new THREE.Mesh(ringGeo, mat)
  attachInteractive(ring, nodeId, node)
  group.add(ring)
  interactiveMeshes.push(ring)

  // Internal + crossbar
  const barGeo = reg.trackGeo(new THREE.BoxGeometry(r * 1.15, 0.14 * radiusScale, 0.14 * radiusScale))
  const bar1 = new THREE.Mesh(barGeo, mat)
  const bar2 = new THREE.Mesh(barGeo, mat)
  bar2.rotation.z = Math.PI / 2
  if (mode === 'hadamard') {
    bar1.rotation.z = Math.PI / 4
    bar2.rotation.z = -Math.PI / 4
  }
  attachInteractive(bar1, nodeId, node)
  attachInteractive(bar2, nodeId, node)
  group.add(bar1, bar2)
  interactiveMeshes.push(bar1, bar2)

  return {
    nodeId,
    kind: mode,
    group,
    interactiveMeshes,
    highlightMaterials,
    update: (elapsed, _speed, isActive) => {
      const pulse = 0.5 + 0.5 * Math.sin(elapsed * 4.0)
      mat.emissiveIntensity = isActive ? 1.0 + pulse * 0.9 : 0.45
      if (mode === 'fusion') {
        group.rotation.y = elapsed * (isActive ? 1.4 : 0.4)
      }
    },
  }
}

/**
 * 11. Norm gamma/beta & mu/sigma Aggregate Strip
 */
export function buildNormStripModel(
  reg: ResourceRegistry,
  nodeId: string,
  node: LayoutedNode | null,
  width: number,
  height: number,
  depth: number,
  preset: DetailPreset,
): SceneModelAnimHandle {
  const group = new THREE.Group()
  const interactiveMeshes: THREE.Object3D[] = []
  const highlightMaterials: THREE.MeshStandardMaterial[] = []

  const palette = ROLE_PALETTES.aggregate
  const tex = createMultiScaleGridTexture(reg, palette, preset)
  const slabGeo = reg.trackGeo(new THREE.BoxGeometry(width, height, depth))
  const mat = makeStandardMat(reg, palette, tex)
  highlightMaterials.push(mat)
  const slab = new THREE.Mesh(slabGeo, mat)
  attachInteractive(slab, nodeId, node)
  group.add(slab)
  interactiveMeshes.push(slab)
  addWireframeEdges(reg, slab, slabGeo, palette.highlight, 0.6)

  // Preset 3: gamma/beta & mu/sigma strip perched atop the norm slab
  if (preset >= 3) {
    const stripGeo = reg.trackGeo(new THREE.BoxGeometry(width * 0.94, height * 0.34, depth * 0.45))
    const stripMat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#fde68a',
        emissive: '#f59e0b',
        emissiveIntensity: 0.75,
      }),
    )
    const strip = new THREE.Mesh(stripGeo, stripMat)
    strip.position.set(0, height * 0.72, depth * 0.2)
    group.add(strip)
  }

  return {
    nodeId,
    kind: 'norm',
    group,
    interactiveMeshes,
    highlightMaterials,
  }
}

/**
 * 12. Output Probability Bar Chart perched above lm_head / vision_head
 */
export function buildOutputLogitHistogramModel(
  reg: ResourceRegistry,
  nodeId: string,
  node: LayoutedNode | null,
  predictions: PredictionDisplay[],
  width: number,
  height: number,
  depth: number,
): SceneModelAnimHandle {
  const group = new THREE.Group()
  const interactiveMeshes: THREE.Object3D[] = []
  const highlightMaterials: THREE.MeshStandardMaterial[] = []

  const maxBars = 6
  const barW = (width * 0.85) / maxBars * 0.68
  const barGeo = reg.trackGeo(new THREE.BoxGeometry(barW, 1, barW))
  const span = width * 0.82
  const maxBarH = Math.max(2.6, height * 1.9)

  const bars: THREE.Mesh[] = []
  const labelSprites: THREE.Sprite[] = []

  for (let i = 0; i < maxBars; i++) {
    const bMat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: i === 0 ? '#34d399' : '#38bdf8',
        emissive: i === 0 ? '#059669' : '#0284c7',
        emissiveIntensity: i === 0 ? 1.0 : 0.45,
        roughness: 0.25,
      }),
    )
    highlightMaterials.push(bMat)
    const bar = new THREE.Mesh(barGeo, bMat)
    const x = -span / 2 + (i / (maxBars - 1)) * span
    bar.position.set(x, 0, depth * 0.1)
    attachInteractive(bar, nodeId, node)
    group.add(bar)
    interactiveMeshes.push(bar)
    bars.push(bar)

    const sMat = reg.trackMat(new THREE.SpriteMaterial({ transparent: true }))
    const sprite = new THREE.Sprite(sMat)
    sprite.scale.set(barW * 2.4, barW * 1.2, 1)
    sprite.position.set(x, 1, depth * 0.1)
    group.add(sprite)
    labelSprites.push(sprite)
  }

  const applyPredictions = (preds: PredictionDisplay[] | undefined) => {
    const list = preds && preds.length > 0
      ? preds.slice(0, maxBars)
      : [
          { label: 'Paris', prob: 0.72 },
          { label: 'Lyon', prob: 0.11 },
          { label: 'France', prob: 0.06 },
          { label: 'the', prob: 0.04 },
          { label: 'a', prob: 0.02 },
        ]
    const topProb = Math.max(0.05, ...list.map(p => p.prob))
    bars.forEach((bar, i) => {
      const item = list[i]
      const sprite = labelSprites[i]
      if (!item) {
        bar.visible = false
        sprite.visible = false
        return
      }
      bar.visible = true
      sprite.visible = true
      const normH = Math.max(0.25, (item.prob / topProb) * maxBarH)
      bar.scale.y = normH
      bar.position.y = normH * 0.5
      sprite.position.y = normH + 0.75

      const oldMap = sprite.material.map
      if (oldMap) oldMap.dispose()
      const tex = createTextTileTexture(
        reg,
        item.label,
        `${(item.prob * 100).toFixed(1)}%`,
        i === 0 ? '#064e3b' : '#0f172a',
        i === 0 ? '#6ee7b7' : '#7dd3fc',
      )
      sprite.material.map = tex
      sprite.material.needsUpdate = true
    })
  }
  applyPredictions(predictions)

  return {
    nodeId,
    kind: 'output_logits',
    group,
    interactiveMeshes,
    highlightMaterials,
    updatePredictions: applyPredictions,
    update: (elapsed, _speed, isActive) => {
      bars.forEach((bar, idx) => {
        if (!bar.visible) return
        const mat = bar.material as THREE.MeshStandardMaterial
        const pulse = 0.5 + 0.5 * Math.sin(elapsed * 4 - idx * 0.5)
        mat.emissiveIntensity = isActive ? (idx === 0 ? 1.3 + pulse * 0.7 : 0.55 + pulse * 0.45) : 0.35
      })
    },
  }
}

/**
 * 13. Standard Multi-Scale Gridded Tensor Volume Slab
 */
export function buildTensorSlabModel(
  reg: ResourceRegistry,
  nodeId: string,
  node: LayoutedNode | null,
  role: ExtendedRole,
  width: number,
  height: number,
  depth: number,
  preset: DetailPreset,
): SceneModelAnimHandle {
  const group = new THREE.Group()
  const interactiveMeshes: THREE.Object3D[] = []
  const highlightMaterials: THREE.MeshStandardMaterial[] = []

  const palette = ROLE_PALETTES[role]
  const tex = createMultiScaleGridTexture(reg, palette, preset)
  const geo = reg.trackGeo(new THREE.BoxGeometry(width, height, depth))
  const mat = makeStandardMat(reg, palette, tex)
  highlightMaterials.push(mat)
  const mesh = new THREE.Mesh(geo, mat)
  attachInteractive(mesh, nodeId, node)
  group.add(mesh)
  interactiveMeshes.push(mesh)
  addWireframeEdges(reg, mesh, geo, palette.highlight, 0.58)

  return {
    nodeId,
    kind: node?.kind ?? 'tensor_slab',
    group,
    interactiveMeshes,
    highlightMaterials,
  }
}

/**
 * 14. Overview Ghost Layer Stack behind repeated transformer/vision block
 */
export function buildGhostLayerStackModel(
  reg: ResourceRegistry,
  numLayers: number,
  width: number,
  height: number,
  depth: number,
): THREE.Group {
  const group = new THREE.Group()
  const count = Math.min(4, Math.max(1, numLayers - 1))
  const geo = reg.trackGeo(new THREE.BoxGeometry(width, height, depth * 0.45))

  for (let i = 1; i <= count; i++) {
    const mat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#475569',
        emissive: '#1e293b',
        emissiveIntensity: 0.2,
        transparent: true,
        opacity: Math.max(0.08, 0.28 - i * 0.05),
        roughness: 0.7,
      }),
    )
    const mesh = new THREE.Mesh(geo, mat)
    mesh.position.set(0, 0, -i * (depth * 0.9 + 1.6))
    group.add(mesh)
    addWireframeEdges(reg, mesh, geo, '#94a3b8', 0.25)
  }
  return group
}

/**
 * Builds a smooth 3D TubeGeometry dataflow conduit between two 3D points.
 */
export function buildConduitTube(
  reg: ResourceRegistry,
  from: THREE.Vector3,
  to: THREE.Vector3,
  colorHex: string,
  radius = 0.085,
  arcOffsetX = 0,
  arcOffsetZ = 0,
  opacity = 0.72,
): { mesh: THREE.Mesh; curve: THREE.CatmullRomCurve3; material: THREE.MeshStandardMaterial } {
  const mid1 = new THREE.Vector3(
    from.x + (to.x - from.x) * 0.25 + arcOffsetX,
    from.y + (to.y - from.y) * 0.3,
    from.z + (to.z - from.z) * 0.25 + arcOffsetZ,
  )
  const mid2 = new THREE.Vector3(
    from.x + (to.x - from.x) * 0.75 + arcOffsetX,
    from.y + (to.y - from.y) * 0.7,
    from.z + (to.z - from.z) * 0.75 + arcOffsetZ,
  )
  const curve = new THREE.CatmullRomCurve3([from.clone(), mid1, mid2, to.clone()])
  const geo = reg.trackGeo(new THREE.TubeGeometry(curve, 22, radius, 8, false))
  const material = reg.trackMat(
    new THREE.MeshStandardMaterial({
      color: colorHex,
      emissive: colorHex,
      emissiveIntensity: 0.28,
      transparent: opacity < 1,
      opacity,
      roughness: 0.35,
    }),
  )
  const mesh = new THREE.Mesh(geo, material)
  return { mesh, curve, material }
}

export function classifyExtendedRole(node: LayoutedNode): ExtendedRole {
  const kind = node.kind
  if (kind === 'tokens_io' || kind === 'tokenized_text' || kind === 'sample_input') return 'tokenizer'
  if (kind === 'image_input') return 'input'
  if (kind === 'output_logits' || kind === 'lm_head' || kind === 'vision_head') return 'output'
  if (
    kind === 'projector' ||
    kind === 'spatial_merge' ||
    kind === 'pixel_unshuffle' ||
    kind === 'avg_pool_2d' ||
    kind === 'mm_fusion'
  ) {
    return 'adapter'
  }
  if (
    kind === 'patch_embed' ||
    kind === 'vision_cls_reg' ||
    kind === 'vision_pos_embed' ||
    kind === 'pos_embedding' ||
    kind === 'rope_op' ||
    kind === 'rope_2d_op' ||
    kind === 'mrope_op' ||
    kind === 'decoupled_rope' ||
    kind.startsWith('vision_')
  ) {
    return 'vision'
  }
  if (
    kind.includes('norm') ||
    kind === 'softmax_op' ||
    kind === 'softmax_bidir_op' ||
    kind === 'attn_scores' ||
    kind === 'moe_router' ||
    kind === 'moe_expert_group' ||
    kind === 'vision_layerscale' ||
    kind === 'cross_gate'
  ) {
    return 'aggregate'
  }
  if (
    kind.endsWith('_proj') ||
    kind === 'embedding' ||
    kind === 'qkv_fused' ||
    kind === 'gate_up_fused' ||
    kind === 'fc1' ||
    kind === 'fc2' ||
    kind === 'moe_expert' ||
    kind === 'moe_shared'
  ) {
    return 'weights'
  }
  return 'activation'
}

export function resolveBlockDimensions(
  node: LayoutedNode,
  spec: ArchSpec,
  preset: DetailPreset,
): { width: number; height: number; depth: number; zOffset: number } {
  const kind = node.kind
  const role = classifyExtendedRole(node)
  const isVisionNode =
    node.component === 'vision' ||
    kind.startsWith('vision_') ||
    kind === 'patch_embed' ||
    kind === 'image_input'
  const H = isVisionNode ? (spec.vision?.hidden_size ?? spec.hidden_size) : spec.hidden_size
  const Hq = isVisionNode ? (spec.vision?.attention?.num_heads ?? 16) : spec.attention.num_heads
  const logScale = (val: number, min: number, max: number, lo = 128, hi = 16384) => {
    const a = Math.log2(Math.max(2, lo))
    const b = Math.log2(Math.max(4, hi))
    const t = Math.max(0, Math.min(1, (Math.log2(Math.max(2, val)) - a) / (b - a)))
    return min + t * (max - min)
  }

  let width = logScale(H, 4.4, 8.6)
  let height = 1.65
  let depth = role === 'weights' ? 3.2 : role === 'activation' ? 2.4 : 2.1

  if (kind.startsWith('residual_add') || kind === 'mm_fusion' || kind === 'hadamard_op') {
    width = 1.6
    height = 1.6
    depth = 1.6
  } else if (kind === 'embedding' || kind === 'lm_head') {
    width = logScale(spec.vocab_size ?? 32000, 6.2, 10.6, 1000, 260000)
    height = 2.0
    depth = logScale(H, 2.8, 4.6)
  } else if (kind === 'attn_scores' || kind === 'softmax_op' || kind === 'softmax_bidir_op') {
    width = 4.8
    height = 3.2
    depth = 4.8
  } else if (kind.includes('norm')) {
    width = logScale(H, 4.6, 8.2)
    height = 0.85
    depth = 1.8
  } else if (kind === 'moe' || kind === 'moe_expert_group' || kind === 'moe_router') {
    width = logScale(spec.moe?.moe_intermediate_size ?? spec.intermediate_size, 5.8, 9.8, 256, 32768)
    height = 2.5
    depth = logScale(spec.moe?.num_experts ?? 8, 2.6, 4.8, 2, 256)
  } else if (kind === 'q_proj' || kind === 'k_proj' || kind === 'v_proj' || kind === 'o_proj') {
    width = logScale(H, 4.2, 7.6)
    height = 1.5
    depth = logScale(Hq, 2.4, 4.6, 1, 128)
  } else if (preset === 1 && (kind === 'attention' || kind === 'ffn' || kind === 'vision_attention' || kind === 'vision_ffn')) {
    width = logScale(H, 5.2, 9.0)
    height = 2.1
    depth = 3.2
  }

  let zOffset =
    role === 'weights'
      ? 0.95
      : role === 'activation'
        ? -0.85
        : role === 'vision'
          ? -0.45
          : role === 'adapter'
            ? 0.45
            : 0

  if (kind === 'q_proj' || kind === 'gate_proj') zOffset -= 1.9
  else if (kind === 'v_proj' || kind === 'down_proj') zOffset += 1.9

  return { width, height, depth, zOffset }
}
