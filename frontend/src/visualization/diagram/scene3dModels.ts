import * as THREE from 'three'
import type { ArchSpec } from '../../engine/spec'
import type { DetailPreset, LayoutedNode } from '../../engine/semantic/types'
import type { MaskMode, TensorRole } from '../../engine/semantic/tensorScene'

export type ExtendedRole = TensorRole | 'input' | 'tokenizer' | 'output'

export type FlowAnimationKind =
  | 'tokens'
  | 'embed'
  | 'patchify'
  | 'norm'
  | 'qkv'
  | 'rope'
  | 'softmax'
  | 'swiglu'
  | 'moe'
  | 'merger'
  | 'residual'
  | 'logits'

export interface RolePalette {
  base: string
  highlight: string
  dark: string
  emissive: string
  edge: string
  posScalar: string
  negScalar: string
}

export const ROLE_PALETTES: Record<ExtendedRole, RolePalette> = {
  weights: {
    base: '#5b6ee1',
    highlight: '#4f46e5',
    dark: '#4353c4',
    emissive: '#4338ca',
    edge: '#334155',
    posScalar: '#c7d2fe',
    negScalar: '#1e293b',
  },
  activation: {
    base: '#2bb68c',
    highlight: '#059669',
    dark: '#1f9270',
    emissive: '#047857',
    edge: '#334155',
    posScalar: '#d1fae5',
    negScalar: '#1e293b',
  },
  aggregate: {
    base: '#e5a44d',
    highlight: '#d97706',
    dark: '#c7822a',
    emissive: '#b45309',
    edge: '#334155',
    posScalar: '#fef3c7',
    negScalar: '#7c2d12',
  },
  vision: {
    base: '#8b63d9',
    highlight: '#7c3aed',
    dark: '#6d45bd',
    emissive: '#6d28d9',
    edge: '#334155',
    posScalar: '#ede9fe',
    negScalar: '#3b0764',
  },
  adapter: {
    base: '#d95692',
    highlight: '#be185d',
    dark: '#b83c75',
    emissive: '#9d174d',
    edge: '#334155',
    posScalar: '#fce7f3',
    negScalar: '#500724',
  },
  input: {
    base: '#3b82f6',
    highlight: '#1d4ed8',
    dark: '#2563eb',
    emissive: '#1e40af',
    edge: '#334155',
    posScalar: '#dbeafe',
    negScalar: '#1e3a8a',
  },
  tokenizer: {
    base: '#0891b2',
    highlight: '#0e7490',
    dark: '#0e7490',
    emissive: '#155e75',
    edge: '#334155',
    posScalar: '#cffafe',
    negScalar: '#164e63',
  },
  output: {
    base: '#10b981',
    highlight: '#047857',
    dark: '#059669',
    emissive: '#047857',
    edge: '#334155',
    posScalar: '#d1fae5',
    negScalar: '#064e3b',
  },
}

/**
 * Tracks all GPU resources allocated for a 3D scene build so unmount or rebuild
 * disposes geometries, ShaderMaterials, standard materials, and textures cleanly.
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
  rowLabels?: string[]
  colLabels?: string[]
}

export interface SoftmaxTerrainMetadata {
  nodeId: string
  gridSize: number
  plateW: number
  plateD: number
  cellW: number
  cellD: number
  baseY: number
  maxBarH: number
  maskMode: MaskMode | AttentionMatrixDisplay['mask']
  headDim: number
  slidingWindow: number | null
  matrix: AttentionMatrixDisplay | undefined
  rowLabels: string[]
  colLabels: string[]
  cellWeights: number[][]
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
  shaderMaterials?: THREE.ShaderMaterial[]
  dimmableMaterials?: Array<{ mat: THREE.Material; baseOpacity: number }>
  callipersGroup?: THREE.Group
  update?: (
    elapsed: number,
    speed: number,
    isActiveStage: boolean,
    animationKind?: FlowAnimationKind,
  ) => void
  updateSoftmax?: (matrix: AttentionMatrixDisplay | undefined, pulseRow: number) => void
  updateMoe?: (routing: MoeRoutingDisplay | undefined) => void
  updatePredictions?: (preds: PredictionDisplay[] | undefined) => void
  updateEmbedRows?: (tokens: TokenDisplayItem[]) => void
  updateTokens?: (tokens: TokenDisplayItem[]) => void
  updateVisionGrid?: (grid: VisionGridDisplay) => void
  setHoverCell?: (row: number, col: number) => void
  clearHoverCell?: () => void
  setTensorHoverUv?: (u: number, v: number) => void
  clearTensorHoverUv?: () => void
  setDependencyBand?: (axis: 0 | 1, normPos: number, intensity: number) => void
  clearDependencyBand?: () => void
}

function makeCanvas(w: number, h: number): HTMLCanvasElement | null {
  if (typeof document === 'undefined') return null
  const canvas = document.createElement('canvas')
  canvas.width = w
  canvas.height = h
  return canvas
}

/**
 * Maps a real model dimension (e.g. 64, 1024, 151936) into crisp shader grid cell counts
 * so small dimensions show exact sub-cells while large dims trigger 16- and 256-cell dividers.
 */
export function mapDimToShaderCells(dim: number | null | undefined, minCells = 16, maxCells = 512): number {
  if (typeof dim !== 'number' || !Number.isFinite(dim) || dim <= 0) return 64
  if (dim <= 32) return Math.max(8, Math.round(dim))
  if (dim <= 256) return Math.max(minCells, Math.round(dim))
  const t = Math.min(1, Math.max(0, (Math.log2(dim) - 8) / (18 - 8)))
  return Math.round(256 + t * (maxCells - 256))
}

const TENSOR_VERTEX_SHADER = /* glsl */ `
precision highp float;

out vec2 vUv;
out vec3 vNormal;
out vec3 vWorldPos;

void main() {
  vUv = uv;
  vNormal = normalize(normal);
  vec4 worldPos = modelMatrix * vec4(position, 1.0);
  vWorldPos = worldPos.xyz;
  gl_Position = projectionMatrix * viewMatrix * worldPos;
}
`

const TENSOR_FRAGMENT_SHADER = /* glsl */ `
precision highp float;

in vec2 vUv;
in vec3 vNormal;
in vec3 vWorldPos;

uniform vec3 uBaseColor;
uniform vec3 uDarkColor;
uniform vec3 uPosColor;
uniform vec3 uNegColor;
uniform vec3 uGridDims;
uniform float uSeed;
uniform float uWaveRow;
uniform float uIsActive;
uniform float uIsSelected;
uniform float uDimMix;
uniform float uMaskMode;
uniform float uWindowFrac;
uniform float uPrefixFrac;
uniform float uShowFineGrid;
uniform float uTime;
uniform vec2 uHoverUv;
uniform float uHoverActive;
uniform vec3 uDepBand;

out vec4 fragColor;

float gridLine(vec2 coord, vec2 df, float period, float thickness) {
  vec2 dist = abs(fract(coord / period - 0.5) - 0.5) * period / max(df, vec2(0.0001));
  float d = min(dist.x, dist.y);
  return 1.0 - smoothstep(thickness * 0.5, thickness * 0.5 + 1.0, d);
}

void main() {
  vec3 absN = abs(vNormal);
  vec2 faceCells;
  if (absN.y > 0.5) {
    faceCells = vec2(uGridDims.x, uGridDims.z);
  } else if (absN.x > 0.5) {
    faceCells = vec2(uGridDims.z, uGridDims.y);
  } else {
    faceCells = vec2(uGridDims.x, uGridDims.y);
  }
  faceCells = max(faceCells, vec2(4.0));

  vec2 cellCoord = vUv * faceCells;
  vec2 fw = max(fwidth(cellCoord), vec2(0.0001));
  float maxFw = max(fw.x, fw.y);

  // Camera distance fade matching bbycroft/llm-viz LOD attenuation
  float dist = distance(cameraPosition, vWorldPos);
  float distT = clamp((dist - 18.0) / 82.0, 0.0, 1.0);

  // Clean 3-face architectural shading (top brightest, front crisp, side sculptural)
  float faceShade = absN.y * 1.10 + absN.z * 0.98 + absN.x * 0.85;
  vec3 baseCol = mix(uDarkColor, uBaseColor, clamp(vUv.y * 0.28 + 0.62, 0.0, 1.0)) * faceShade;

  // Per-cell checkerboard parity softened smoothly with camera distance
  ivec2 cellInt = ivec2(floor(cellCoord));
  if (((cellInt.x + cellInt.y) & 1) == 0) {
    baseCol *= mix(0.89, 1.0, distT);
  }

  // Per-cell deterministic signed scalar circular dots (bbycroft blockRender.ts style, r = 0.32)
  vec2 cellIdx = vec2(cellInt);
  vec2 cellUv = fract(cellCoord);
  float h = fract(sin(dot(cellIdx + vec2(uSeed, uSeed * 0.71), vec2(127.1, 311.7))) * 43758.5453);
  float scalarVal = h * 2.0 - 1.0;

  // Smooth activation wave modulation along active token/patch row
  float normRow = 1.0 - vUv.y;
  float waveBand = uWaveRow >= 0.0 ? exp(-pow((normRow - uWaveRow) * 6.0, 2.0)) : 0.0;
  float activeBoost = uIsActive * (0.25 + 0.75 * waveBand);
  float modScalar = clamp(scalarVal + activeBoost * (0.45 * sin(cellIdx.x * 0.55 + uTime * 3.2)), -1.0, 1.0);

  // Screen-space derivative LOD fade for 1-cell grid, subtle cell recess bevel, and circular scalar dots
  float lod1 = uShowFineGrid * (1.0 - smoothstep(0.42, 1.15, maxFw)) * (1.0 - distT * 0.48);
  vec2 dDot = cellUv - 0.5;
  float dotDist = length(dDot);
  float dotAa = max(0.03, maxFw * 0.5);
  float dotMask = 1.0 - smoothstep(0.32 - dotAa, 0.32 + dotAa, dotDist);
  float cellEdgeShade = smoothstep(0.0, 0.14, min(min(cellUv.x, 1.0 - cellUv.x), min(cellUv.y, 1.0 - cellUv.y)));
  vec3 cellBed = mix(baseCol * (0.93 + 0.07 * cellEdgeShade), vec3(0.40, 0.44, 0.50), 0.16 * lod1);
  vec3 zeroCol = mix(baseCol, vec3(0.48, 0.52, 0.58), 0.26);
  float valWeight = clamp(abs(modScalar), 0.0, 1.0);
  vec3 scalarTint = modScalar >= 0.0
    ? mix(zeroCol, uPosColor, valWeight)
    : mix(zeroCol, uNegColor, valWeight);
  vec3 col = mix(cellBed, scalarTint, dotMask * lod1 * 0.92);

  // Active row luminous band across cell strip
  if (uIsActive > 0.5 && uWaveRow >= 0.0) {
    col = mix(col, uPosColor, waveBand * 0.30);
  }

  // Dot-product / cell-dependency band highlight (axis 0 = row, axis 1 = col)
  if (uDepBand.z > 0.01 && uDepBand.y >= 0.0) {
    float bandCoord = uDepBand.x < 0.5 ? normRow : vUv.x;
    float bandDist = abs(bandCoord - uDepBand.y);
    float bandMask = 1.0 - smoothstep(0.025, 0.075, bandDist);
    col = mix(col, vec3(0.98, 0.92, 0.62), bandMask * uDepBand.z * 0.42);
  }

  // Interactive cell-hover crosshair + hovered cell highlight (bbycroft Interaction.ts style)
  if (uHoverActive > 0.5 && uHoverUv.x >= 0.0 && uHoverUv.y >= 0.0) {
    vec2 hoverCell = floor(uHoverUv * faceCells);
    vec2 dCell = abs(cellIdx - hoverCell);
    float inRow = 1.0 - step(0.5, dCell.y);
    float inCol = 1.0 - step(0.5, dCell.x);
    float isHoveredCell = inRow * inCol;
    float isAxis = max(inRow, inCol) * (1.0 - isHoveredCell);
    col = mix(col, vec3(0.95, 0.98, 1.0), isAxis * 0.26);
    col = mix(col, vec3(1.0, 0.86, 0.25), isHoveredCell * 0.68);
  }

  // Accurate all-modality attention masks (0=bidir, 1=causal, 2=sliding, 3=windowed_vision, 4=prefix_bidir, 5=cross)
  if (uMaskMode > 0.5 && (absN.y > 0.5 || absN.z > 0.5)) {
    float cNorm = vUv.x;
    float rNorm = 1.0 - vUv.y;
    bool isMasked = false;
    if (uMaskMode < 1.5) {
      isMasked = cNorm > rNorm + 0.015;
    } else if (uMaskMode < 2.5) {
      isMasked = (cNorm > rNorm + 0.015) || ((rNorm - cNorm) > uWindowFrac);
    } else if (uMaskMode < 3.5) {
      isMasked = floor(rNorm * 3.0) != floor(cNorm * 3.0);
    } else if (uMaskMode < 4.5) {
      bool inPrefix = (rNorm < uPrefixFrac) && (cNorm < uPrefixFrac);
      isMasked = !inPrefix && (cNorm > rNorm + 0.015);
    }
    if (isMasked) {
      float hatch = step(0.58, fract((cellCoord.x + cellCoord.y) * 0.45));
      col = mix(vec3(0.80, 0.84, 0.90), vec3(0.66, 0.72, 0.80), hatch);
    }
  }

  // Zoom-adaptive multi-scale 1 / 16 / 256 / 4096 grid dividers (bbycroft/llm-viz blockRender.ts)
  vec2 block16 = cellCoord / 16.0;
  vec2 pxPer16 = 1.0 / max(fwidth(block16), vec2(0.0001));
  float strength16 = min(pxPer16.x, pxPer16.y);
  vec3 col16 = vec3(0.92, 0.95, 1.0);
  vec3 col256 = vec3(0.94, 0.21, 0.015); // vivid #f97316 orange in linear space
  if (strength16 < 2.0) {
    block16 /= 16.0;
    pxPer16 = 1.0 / max(fwidth(block16), vec2(0.0001));
    strength16 = min(pxPer16.x, pxPer16.y);
    col16 = vec3(0.94, 0.97, 1.0);
    col256 = vec3(0.94, 0.21, 0.015);
  }
  float vis16 = smoothstep(2.0, 10.0, strength16);
  float line1 = gridLine(cellCoord, fw, 1.0, 0.85) * lod1;
  float line16 = gridLine(block16, 1.0 / max(pxPer16, vec2(0.0001)), 1.0, 1.25) * vis16;
  float line256 = gridLine(block16, 1.0 / max(pxPer16, vec2(0.0001)), 16.0, 1.9);

  col = mix(col, vec3(0.94, 0.97, 1.0), line1 * 0.42);
  col = mix(col, col16, line16 * 0.62);
  col = mix(col, col256, line256 * 0.95);

  // Crisp 1px architectural outer border hairline per face
  vec2 borderPx = min(vUv, 1.0 - vUv) * faceCells / fw;
  float rim = 1.0 - smoothstep(0.75, 1.65, min(borderPx.x, borderPx.y));
  vec3 rimColor = uIsSelected > 0.5
    ? vec3(0.84, 0.22, 0.02)
    : (uIsActive > 0.5 ? vec3(0.01, 0.26, 0.62) : vec3(0.05, 0.07, 0.12));
  col = mix(col, rimColor, rim * (uIsSelected > 0.5 || uIsActive > 0.5 ? 0.95 : 0.72));

  // Encode linear RGB -> sRGB for luminous light-studio readability
  col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));

  // Opaque light-studio spotlight dimming toward #f8fafc
  vec3 studioBg = vec3(0.973, 0.980, 0.988);
  col = mix(col, studioBg, clamp(uDimMix, 0.0, 0.72));

  fragColor = vec4(col, 1.0);
}
`

/**
 * Creates a razor-sharp WebGL2 GLSL3 ShaderMaterial using screen-space derivatives (fwidth)
 * for multi-scale 1 / 16 / 256-orange cellular grids and signed scalar values.
 */
export function createTensorShaderMaterial(
  reg: ResourceRegistry,
  palette: RolePalette,
  gridDims: [number, number, number],
  opts?: {
    seed?: number
    preset?: DetailPreset
    maskMode?: number
    windowFraction?: number
    prefixFraction?: number
  },
): THREE.ShaderMaterial {
  const mat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    vertexShader: TENSOR_VERTEX_SHADER,
    fragmentShader: TENSOR_FRAGMENT_SHADER,
    transparent: false,
    depthWrite: true,
    uniforms: {
      uBaseColor: { value: new THREE.Color(palette.base) },
      uDarkColor: { value: new THREE.Color(palette.dark) },
      uPosColor: { value: new THREE.Color(palette.posScalar) },
      uNegColor: { value: new THREE.Color(palette.negScalar) },
      uGridDims: { value: new THREE.Vector3(gridDims[0], gridDims[1], gridDims[2]) },
      uSeed: { value: opts?.seed ?? 1.0 },
      uWaveRow: { value: -1.0 },
      uIsActive: { value: 0.0 },
      uIsSelected: { value: 0.0 },
      uDimMix: { value: 0.0 },
      uMaskMode: { value: opts?.maskMode ?? 0.0 },
      uWindowFrac: { value: opts?.windowFraction ?? 0.38 },
      uPrefixFrac: { value: opts?.prefixFraction ?? 0.35 },
      uShowFineGrid: { value: (opts?.preset ?? 2) >= 2 ? 1.0 : 0.75 },
      uTime: { value: 0.0 },
      uHoverUv: { value: new THREE.Vector2(-1, -1) },
      uHoverActive: { value: 0.0 },
      uDepBand: { value: new THREE.Vector3(0, -1, 0) },
    },
  })
  return reg.trackMat(mat)
}

function attachShaderInteraction(
  shaderMaterials: THREE.ShaderMaterial[],
): Pick<
  SceneModelAnimHandle,
  'setTensorHoverUv' | 'clearTensorHoverUv' | 'setDependencyBand' | 'clearDependencyBand'
> {
  return {
    setTensorHoverUv: (u: number, v: number) => {
      for (const sm of shaderMaterials) {
        if (sm.uniforms.uHoverUv) (sm.uniforms.uHoverUv.value as THREE.Vector2).set(u, v)
        if (sm.uniforms.uHoverActive) sm.uniforms.uHoverActive.value = 1.0
      }
    },
    clearTensorHoverUv: () => {
      for (const sm of shaderMaterials) {
        if (sm.uniforms.uHoverActive) sm.uniforms.uHoverActive.value = 0.0
      }
    },
    setDependencyBand: (axis: 0 | 1, normPos: number, intensity: number) => {
      for (const sm of shaderMaterials) {
        if (sm.uniforms.uDepBand) (sm.uniforms.uDepBand.value as THREE.Vector3).set(axis, normPos, intensity)
      }
    },
    clearDependencyBand: () => {
      for (const sm of shaderMaterials) {
        if (sm.uniforms.uDepBand) (sm.uniforms.uDepBand.value as THREE.Vector3).set(0, -1, 0)
      }
    },
  }
}

function createTextTileTexture(
  reg: ResourceRegistry,
  title: string,
  subtitle: string,
  bgHex: string,
  borderHex: string,
  textHex = '#0f172a',
  subHex = '#0369a1',
): THREE.Texture | null {
  const canvas = makeCanvas(256, 128)
  if (!canvas) return null
  const ctx = canvas.getContext('2d')
  if (!ctx) return null

  ctx.fillStyle = bgHex
  ctx.fillRect(0, 0, 256, 128)

  ctx.strokeStyle = borderHex
  ctx.lineWidth = 5
  ctx.strokeRect(3, 3, 250, 122)

  ctx.fillStyle = textHex
  ctx.font = 'bold 34px ui-monospace, SFMono-Regular, Menlo, monospace'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  const cleanTitle = title.length > 10 ? `${title.slice(0, 9)}..` : title
  ctx.fillText(cleanTitle, 128, 48)

  if (subtitle) {
    ctx.fillStyle = subHex
    ctx.font = 'bold 20px ui-monospace, SFMono-Regular, Menlo, monospace'
    ctx.fillText(subtitle, 128, 94)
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
    grad.addColorStop(0, '#fca5a5')
    grad.addColorStop(0.55, '#ef4444')
    grad.addColorStop(1, '#991b1b')
  } else if (channel === 'g') {
    grad.addColorStop(0, '#bbf7d0')
    grad.addColorStop(0.55, '#22c55e')
    grad.addColorStop(1, '#166534')
  } else {
    grad.addColorStop(0, '#bfdbfe')
    grad.addColorStop(0.55, '#3b82f6')
    grad.addColorStop(1, '#1e40af')
  }
  ctx.fillStyle = grad
  ctx.fillRect(0, 0, size, size)

  ctx.fillStyle = 'rgba(255,255,255,0.34)'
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

  ctx.strokeStyle = 'rgba(15, 23, 42, 0.45)'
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

  ctx.strokeStyle = '#1e293b'
  ctx.lineWidth = 4
  ctx.strokeRect(2, 2, size - 4, size - 4)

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
  colorHex = '#1e293b',
  opacity = 0.72,
  dimmableList?: Array<{ mat: THREE.Material; baseOpacity: number }>,
): THREE.LineSegments {
  const edges = reg.trackGeo(new THREE.EdgesGeometry(geo))
  const mat = reg.trackMat(
    new THREE.LineBasicMaterial({
      color: colorHex,
      transparent: true,
      opacity,
    }),
  )
  dimmableList?.push({ mat, baseOpacity: opacity })
  const seg = new THREE.LineSegments(edges, mat)
  parent.add(seg)
  return seg
}

function makeStandardMat(
  reg: ResourceRegistry,
  palette: RolePalette,
  opts?: {
    opacity?: number
    roughness?: number
    metalness?: number
    emissiveIntensity?: number
    dimmableList?: Array<{ mat: THREE.Material; baseOpacity: number }>
  },
): THREE.MeshStandardMaterial {
  const opacity = opts?.opacity ?? 0.97
  const mat = reg.trackMat(
    new THREE.MeshStandardMaterial({
      color: palette.base,
      emissive: palette.emissive,
      emissiveIntensity: opts?.emissiveIntensity ?? 0.12,
      roughness: opts?.roughness ?? 0.42,
      metalness: opts?.metalness ?? 0.12,
      transparent: opacity < 0.99,
      opacity,
    }),
  )
  opts?.dimmableList?.push({ mat, baseOpacity: opacity })
  return mat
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
  const shaderMaterials: THREE.ShaderMaterial[] = []
  const dimmableMaterials: Array<{ mat: THREE.Material; baseOpacity: number }> = []

  const maxSlots = 8
  const tileD = Math.max(0.7, depth * 0.36)
  const tileH = Math.max(0.58, height * 0.44)
  const baseTileW = Math.min(width * 0.22, (width * 0.92) / 5)

  const tileMeshes: THREE.Mesh[] = []
  const tileGeo = reg.trackGeo(new THREE.BoxGeometry(baseTileW, tileH, tileD))

  for (let i = 0; i < maxSlots; i++) {
    const mat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#ffffff',
        map: null,
        emissive: '#0284c7',
        emissiveIntensity: 0.08,
        roughness: 0.3,
        metalness: 0.12,
      }),
    )
    highlightMaterials.push(mat)
    const mesh = new THREE.Mesh(tileGeo, mat)
    attachInteractive(mesh, nodeId, node)
    group.add(mesh)
    interactiveMeshes.push(mesh)
    tileMeshes.push(mesh)
    addWireframeEdges(reg, mesh, tileGeo, '#1e293b', 0.78, dimmableMaterials)
  }

  const applyTokens = (nextTokens: TokenDisplayItem[]) => {
    const shown = nextTokens.slice(0, maxSlots)
    const count = Math.max(1, shown.length)
    const tileW = Math.min(width * 0.22, (width * 0.92) / count)
    const scaleX = tileW / baseTileW
    const spacing = tileW * 1.12
    const startX = -((count - 1) * spacing) / 2

    tileMeshes.forEach((mesh, i) => {
      const tok = shown[i]
      if (!tok && !(i === 0 && shown.length === 0)) {
        mesh.visible = false
        return
      }
      const resolved = tok ?? { index: 0, text: 't0', tokenId: 100 }
      const tx = startX + i * spacing
      mesh.visible = true
      mesh.scale.set(scaleX, 1, 1)
      mesh.position.set(tx, -height * 0.34, 0)
      const mat = mesh.material as THREE.MeshStandardMaterial
      const oldMap = mat.map
      if (oldMap) oldMap.dispose()
      mat.map = createTextTileTexture(
        reg,
        resolved.text.trim() || `<${resolved.index}>`,
        `#${resolved.tokenId}`,
        '#ffffff',
        '#0284c7',
        '#0f172a',
        '#0369a1',
      )
      mat.needsUpdate = true
    })
  }
  applyTokens(tokens)

  // Token rail track beneath incoming token cards
  const railGeo = reg.trackGeo(new THREE.BoxGeometry(width * 0.96, 0.14, tileD * 1.35))
  const railMat = createTensorShaderMaterial(reg, ROLE_PALETTES.tokenizer, [64, 4, 8], { seed: 2.3, preset: 2 })
  shaderMaterials.push(railMat)
  const railMesh = new THREE.Mesh(railGeo, railMat)
  railMesh.position.set(0, -height * 0.58, 0)
  addWireframeEdges(reg, railMesh, railGeo, '#1e293b', 0.75, dimmableMaterials)
  group.add(railMesh)

  // Tokenizer Prism Gate sitting just above the incoming token tiles
  const gateGeo = reg.trackGeo(new THREE.CylinderGeometry(width * 0.42, width * 0.48, height * 0.28, 6))
  const gateMat = createTensorShaderMaterial(reg, ROLE_PALETTES.tokenizer, [64, 16, 32], { seed: 4.1, preset: 2 })
  shaderMaterials.push(gateMat)
  const gateMesh = new THREE.Mesh(gateGeo, gateMat)
  gateMesh.position.set(0, height * 0.22, 0)
  attachInteractive(gateMesh, nodeId, node)
  group.add(gateMesh)
  interactiveMeshes.push(gateMesh)
  addWireframeEdges(reg, gateMesh, gateGeo, '#1e293b', 0.75, dimmableMaterials)

  // Glowing scan bar sweeping across the Tokenizer Prism Gate
  const scanGeo = reg.trackGeo(new THREE.BoxGeometry(0.18, height * 0.4, tileD * 1.45))
  const scanMat = reg.trackMat(
    new THREE.MeshStandardMaterial({
      color: '#0891b2',
      emissive: '#06b6d4',
      emissiveIntensity: 0.9,
      transparent: true,
      opacity: 0.9,
    }),
  )
  dimmableMaterials.push({ mat: scanMat, baseOpacity: 0.9 })
  const scanBar = new THREE.Mesh(scanGeo, scanMat)
  scanBar.position.set(0, height * 0.22, 0)
  group.add(scanBar)

  return {
    nodeId,
    kind: 'tokens_io',
    group,
    interactiveMeshes,
    highlightMaterials,
    shaderMaterials,
    dimmableMaterials,
    updateTokens: applyTokens,
    update: (elapsed, _speed, isActive, animKind) => {
      const activeMode = isActive || animKind === 'tokens'
      const span = Math.max(1.5, width * 0.42)
      scanBar.position.x = Math.sin(elapsed * 2.4) * span
      scanMat.emissiveIntensity = activeMode ? 1.3 : 0.45
      tileMeshes.forEach((m, idx) => {
        if (!m.visible) return
        const phase = (elapsed * 1.4 - idx * 0.18) % 1
        const slideZ = activeMode ? (1 - Math.abs(phase * 2 - 1)) * 0.55 - 0.2 : 0
        const wave = Math.sin(elapsed * 3.5 - idx * 0.55)
        m.position.y = -height * 0.34 + (activeMode ? Math.max(0, wave) * 0.28 : 0)
        m.position.z = slideZ
        const mat = m.material as THREE.MeshStandardMaterial
        mat.emissiveIntensity = activeMode ? 0.18 + Math.max(0, wave) * 0.35 : 0.06
      })
    },
  }
}

/**
 * 2. Embedding LUT Matrix Bed (GLSL3 1/16/256-orange shader) + Lookup Beams + Extruded Output Triad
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
  vocabSize?: number | null,
  hiddenSize?: number,
): SceneModelAnimHandle {
  const group = new THREE.Group()
  const interactiveMeshes: THREE.Object3D[] = []
  const highlightMaterials: THREE.MeshStandardMaterial[] = []
  const shaderMaterials: THREE.ShaderMaterial[] = []
  const dimmableMaterials: Array<{ mat: THREE.Material; baseOpacity: number }> = []

  const palette = ROLE_PALETTES.weights
  const vCells = mapDimToShaderCells(vocabSize ?? 64000, 256, 512)
  const hCells = mapDimToShaderCells(hiddenSize ?? 1024, 64, 384)
  const bedGeo = reg.trackGeo(new THREE.BoxGeometry(width, height * 0.64, depth))
  const bedMat = createTensorShaderMaterial(reg, palette, [vCells, 64, hCells], {
    seed: 11.7,
    preset,
  })
  shaderMaterials.push(bedMat)
  const bedMesh = new THREE.Mesh(bedGeo, bedMat)
  bedMesh.position.y = -height * 0.12
  attachInteractive(bedMesh, nodeId, node)
  group.add(bedMesh)
  interactiveMeshes.push(bedMesh)
  addWireframeEdges(reg, bedMesh, bedGeo, '#334155', 0.34, dimmableMaterials)

  // Orthogonal [S, H] Embedded Activation Output Slab seated cleanly above the LUT bed
  const outActGeo = reg.trackGeo(new THREE.BoxGeometry(width * 0.56, height * 0.34, depth * 0.66))
  const outActMat = createTensorShaderMaterial(reg, ROLE_PALETTES.activation, [hCells, Math.max(8, tokens.length * 2), 16], {
    seed: 21.4,
    preset,
  })
  shaderMaterials.push(outActMat)
  const outActMesh = new THREE.Mesh(outActGeo, outActMat)
  outActMesh.position.set(0, height * 0.52, depth * 0.12)
  attachInteractive(outActMesh, nodeId, node)
  addWireframeEdges(reg, outActMesh, outActGeo, '#334155', 0.34, dimmableMaterials)
  group.add(outActMesh)
  interactiveMeshes.push(outActMesh)

  const rowBars: THREE.Mesh[] = []
  const extrudedVecs: THREE.Mesh[] = []
  const lookupBeams: THREE.Mesh[] = []
  const rowCount = 6
  const rowGeo = reg.trackGeo(new THREE.BoxGeometry(width * 0.96, height * 0.09, depth * 1.05))
  const vecGeo = reg.trackGeo(new THREE.BoxGeometry(width * 0.11, 1, depth * 0.44))
  const beamGeo = reg.trackGeo(new THREE.CylinderGeometry(0.05, 0.05, height * 0.85, 8))

  for (let i = 0; i < rowCount; i++) {
    const mat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#0284c7',
        emissive: '#0ea5e9',
        emissiveIntensity: 0.55,
        transparent: true,
        opacity: 0.92,
      }),
    )
    dimmableMaterials.push({ mat, baseOpacity: 0.92 })
    const bar = new THREE.Mesh(rowGeo, mat)
    bar.visible = i < tokens.length
    group.add(bar)
    rowBars.push(bar)

    const vMat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#10b981',
        emissive: '#059669',
        emissiveIntensity: 0.45,
        transparent: true,
        opacity: 0.94,
      }),
    )
    dimmableMaterials.push({ mat: vMat, baseOpacity: 0.94 })
    const vecMesh = new THREE.Mesh(vecGeo, vMat)
    vecMesh.visible = i < tokens.length
    addWireframeEdges(reg, vecMesh, vecGeo, '#1e293b', 0.65, dimmableMaterials)
    group.add(vecMesh)
    extrudedVecs.push(vecMesh)

    const bMat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#06b6d4',
        emissive: '#0891b2',
        emissiveIntensity: 0.7,
        transparent: true,
        opacity: 0.68,
      }),
    )
    dimmableMaterials.push({ mat: bMat, baseOpacity: 0.68 })
    const beam = new THREE.Mesh(beamGeo, bMat)
    beam.visible = i < tokens.length
    group.add(beam)
    lookupBeams.push(beam)
  }

  const placeRows = (toks: TokenDisplayItem[]) => {
    const active = toks.slice(0, rowCount)
    const count = Math.max(1, active.length)
    rowBars.forEach((bar, i) => {
      const tok = active[i]
      const vec = extrudedVecs[i]
      const beam = lookupBeams[i]
      if (!tok) {
        bar.visible = false
        vec.visible = false
        beam.visible = false
        return
      }
      bar.visible = true
      vec.visible = true
      beam.visible = true
      const slot = ((tok.tokenId % 11) / 10) - 0.5
      bar.position.set(0, slot * height * 0.52, 0)
      const vx = -width * 0.34 + (i / Math.max(1, count - 1)) * width * 0.68
      vec.position.set(vx, height * 0.36, -depth * 0.25)
      beam.position.set(vx, -height * 0.55, 0)
    })
  }
  placeRows(tokens)

  return {
    nodeId,
    kind: 'embedding',
    group,
    interactiveMeshes,
    highlightMaterials,
    shaderMaterials,
    dimmableMaterials,
    ...attachShaderInteraction(shaderMaterials),
    updateEmbedRows: placeRows,
    update: (elapsed, _speed, isActive, animKind) => {
      const activeMode = isActive || animKind === 'embed'
      rowBars.forEach((bar, i) => {
        if (!bar.visible) return
        const mat = bar.material as THREE.MeshStandardMaterial
        const pulse = 0.5 + 0.5 * Math.sin(elapsed * 4.2 - i * 0.7)
        mat.emissiveIntensity = activeMode ? 0.45 + pulse * 0.75 : 0.16

        const vec = extrudedVecs[i]
        const hScale = activeMode ? 0.36 + pulse * 0.48 : 0.22
        vec.scale.y = hScale
        vec.position.y = height * 0.26 + hScale * 0.5

        const beam = lookupBeams[i]
        const bMat = beam.material as THREE.MeshStandardMaterial
        bMat.opacity = activeMode ? 0.35 + pulse * 0.55 : 0.12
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
  const shaderMaterials: THREE.ShaderMaterial[] = []
  const dimmableMaterials: Array<{ mat: THREE.Material; baseOpacity: number }> = []

  const planeW = Math.max(width * 0.82, 4.2)
  const planeH = Math.max(height * 1.45, 3.6)
  const channels: Array<'r' | 'g' | 'b'> = ['r', 'g', 'b']
  const planeGeo = reg.trackGeo(new THREE.PlaneGeometry(planeW, planeH))
  const planeMaterials: Array<{ ch: 'r' | 'g' | 'b'; mat: THREE.MeshStandardMaterial }> = []

  channels.forEach((ch, idx) => {
    const tex = createSyntheticRgbPlaneTexture(reg, ch, visionGrid.rows, visionGrid.cols)
    const mat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        map: tex,
        transparent: true,
        opacity: 0.82,
        side: THREE.DoubleSide,
        roughness: 0.4,
        emissive: ch === 'r' ? '#b91c1c' : ch === 'g' ? '#15803d' : '#1d4ed8',
        emissiveIntensity: 0.1,
      }),
    )
    highlightMaterials.push(mat)
    dimmableMaterials.push({ mat, baseOpacity: 0.82 })
    planeMaterials.push({ ch, mat })
    const plane = new THREE.Mesh(planeGeo, mat)
    plane.position.set(0, 0, (idx - 1) * Math.max(0.32, depth * 0.14))
    attachInteractive(plane, nodeId, node)
    group.add(plane)
    interactiveMeshes.push(plane)
  })

  let gridCols = Math.max(2, Math.min(12, visionGrid.cols))
  let gridRows = Math.max(2, Math.min(12, visionGrid.rows))
  const baseCellW = planeW / gridCols
  const baseCellH = planeH / gridRows
  let cellW = baseCellW
  let cellH = baseCellH
  const kernelDepth = Math.max(1.0, depth * 0.55)
  const kernelGeo = reg.trackGeo(new THREE.BoxGeometry(baseCellW * 1.06, baseCellH * 1.06, kernelDepth))
  const kernelMat = reg.trackMat(
    new THREE.MeshStandardMaterial({
      color: '#9333ea',
      emissive: '#7e22ce',
      emissiveIntensity: 0.65,
      transparent: true,
      opacity: 0.34,
    }),
  )
  dimmableMaterials.push({ mat: kernelMat, baseOpacity: 0.34 })
  const kernelMesh = new THREE.Mesh(kernelGeo, kernelMat)
  addWireframeEdges(reg, kernelMesh, kernelGeo, '#581c87', 0.95, dimmableMaterials)
  group.add(kernelMesh)

  const extrudedPatches: THREE.Mesh[] = []
  if (isPatchEmbed) {
    const tileGeo = reg.trackGeo(new THREE.BoxGeometry(baseCellW * 0.78, baseCellH * 0.78, 0.45))
    for (let i = 0; i < 6; i++) {
      const pMat = createTensorShaderMaterial(reg, ROLE_PALETTES.vision, [16, 16, 8], {
        seed: 31 + i * 2.5,
        preset: 3,
      })
      shaderMaterials.push(pMat)
      const pMesh = new THREE.Mesh(tileGeo, pMat)
      pMesh.position.set(-planeW * 0.38 + i * (planeW * 0.15), planeH * 0.56, 0.55)
      attachInteractive(pMesh, nodeId, node)
      addWireframeEdges(reg, pMesh, tileGeo, '#1e293b', 0.72, dimmableMaterials)
      group.add(pMesh)
      interactiveMeshes.push(pMesh)
      extrudedPatches.push(pMesh)
    }
  }

  const applyVisionGrid = (nextGrid: VisionGridDisplay) => {
    const nextCols = Math.max(2, Math.min(12, nextGrid.cols))
    const nextRows = Math.max(2, Math.min(12, nextGrid.rows))
    if (nextCols === gridCols && nextRows === gridRows) return
    gridCols = nextCols
    gridRows = nextRows
    cellW = planeW / gridCols
    cellH = planeH / gridRows
    kernelMesh.scale.set(cellW / baseCellW, cellH / baseCellH, 1)
    for (const { ch, mat } of planeMaterials) {
      const oldMap = mat.map
      if (oldMap) oldMap.dispose()
      mat.map = createSyntheticRgbPlaneTexture(reg, ch, nextGrid.rows, nextGrid.cols)
      mat.needsUpdate = true
    }
  }

  return {
    nodeId,
    kind: isPatchEmbed ? 'patch_embed' : 'image_input',
    group,
    interactiveMeshes,
    highlightMaterials,
    shaderMaterials,
    dimmableMaterials,
    updateVisionGrid: applyVisionGrid,
    update: (elapsed, speed, isActive, animKind) => {
      const activeMode = isActive || animKind === 'patchify'
      const totalCells = gridRows * gridCols
      const cellFloat = (elapsed * 2.2 * Math.max(0.4, speed)) % totalCells
      const idx = Math.floor(cellFloat)
      const r = Math.floor(idx / gridCols)
      const c = idx % gridCols
      const x = -planeW / 2 + (c + 0.5) * cellW
      const y = planeH / 2 - (r + 0.5) * cellH
      kernelMesh.position.set(x, y, 0.15)
      kernelMat.emissiveIntensity = activeMode ? 0.95 : 0.35
      extrudedPatches.forEach((p, i) => {
        const pulse = 0.5 + 0.5 * Math.sin(elapsed * 4 - i * 0.6)
        p.position.z = 0.55 + (activeMode ? pulse * 0.48 : 0)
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
  const dimmableMaterials: Array<{ mat: THREE.Material; baseOpacity: number }> = []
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
        color: isCls ? '#f59e0b' : '#8b5cf6',
        emissive: isCls ? '#d97706' : '#6d28d9',
        emissiveIntensity: 0.28,
        roughness: 0.22,
        metalness: 0.38,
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
    addWireframeEdges(reg, mesh, geo, '#1e293b', 0.78, dimmableMaterials)
  }

  return {
    nodeId,
    kind: 'vision_cls_reg',
    group,
    interactiveMeshes,
    highlightMaterials,
    dimmableMaterials,
    update: (elapsed, _speed, isActive, animKind) => {
      const activeMode = isActive || animKind === 'patchify'
      crystals.forEach((c, idx) => {
        c.rotation.y = elapsed * (activeMode ? 2.1 : 0.7) + idx * 0.8
        c.position.y = Math.sin(elapsed * 2.5 + idx) * (activeMode ? 0.22 : 0.06)
      })
    },
  }
}

/**
 * 5. RoPE / 2D RoPE / M-RoPE Helical Phase Rings + Multi-Frequency Rotating Vector Arrows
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
  const dimmableMaterials: Array<{ mat: THREE.Material; baseOpacity: number }> = []
  const rings: THREE.Mesh[] = []
  const vectorPivots: THREE.Group[] = []

  const ringCount = variant === 'mrope' ? 3 : variant === 'rope_2d' ? 2 : 1
  const ringColors = ['#0284c7', '#db2777', '#d97706']
  const radius = Math.max(0.85, Math.min(1.65, Math.max(height * 0.72, width * 0.16)))
  const torusGeo = reg.trackGeo(new THREE.TorusGeometry(radius, 0.11, 14, 48))
  const shaftGeo = reg.trackGeo(new THREE.CylinderGeometry(0.045, 0.045, radius * 0.85, 8))
  const tipGeo = reg.trackGeo(new THREE.ConeGeometry(0.13, 0.28, 10))

  for (let i = 0; i < ringCount; i++) {
    const mat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: ringColors[i],
        emissive: ringColors[i],
        emissiveIntensity: 0.25,
        roughness: 0.25,
        metalness: 0.35,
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

    const pivot = new THREE.Group()
    const arrowMat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: ringColors[i],
        emissive: ringColors[i],
        emissiveIntensity: 0.45,
      }),
    )
    const shaft = new THREE.Mesh(shaftGeo, arrowMat)
    shaft.position.y = radius * 0.42
    const tip = new THREE.Mesh(tipGeo, arrowMat)
    tip.position.y = radius * 0.88
    pivot.add(shaft, tip)
    ring.add(pivot)
    vectorPivots.push(pivot)
  }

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
      color: '#0ea5e9',
      emissive: '#0284c7',
      emissiveIntensity: 0.35,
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
    dimmableMaterials,
    update: (elapsed, _speed, isActive, animKind) => {
      const activeMode = isActive || animKind === 'rope'
      const baseRate = activeMode ? 2.2 : 0.65
      const freqMults = [1.0, 1.85, 2.75]
      rings.forEach((r, idx) => {
        const mat = r.material as THREE.MeshStandardMaterial
        mat.emissiveIntensity = activeMode ? 0.55 : 0.16
        const pivot = vectorPivots[idx]
        if (pivot) {
          pivot.rotation.z = elapsed * baseRate * freqMults[idx % freqMults.length] * (idx % 2 === 0 ? 1 : -1) + idx * 1.1
        }
      })
      helixMesh.rotation.y = elapsed * baseRate * 0.85
    },
  }
}

/**
 * 6. Parallel Per-Head Z-Stacked [S, d_head] Attention Planes + GQA Grouping Conduits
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
  headDim = 64,
  seqLen = 8,
  isFusedQkv = false,
): SceneModelAnimHandle {
  const group = new THREE.Group()
  const interactiveMeshes: THREE.Object3D[] = []
  const highlightMaterials: THREE.MeshStandardMaterial[] = []
  const shaderMaterials: THREE.ShaderMaterial[] = []
  const dimmableMaterials: Array<{ mat: THREE.Material; baseOpacity: number }> = []

  const qSlices = isFusedQkv ? 3 : Math.min(6, Math.max(1, numHeads))
  const kvSlices = Math.max(1, Math.round((qSlices * Math.min(numHeads, numKvHeads)) / Math.max(1, numHeads)))
  const slices = isKvProj && !isFusedQkv ? kvSlices : qSlices

  const palette = ROLE_PALETTES.weights
  const dCells = mapDimToShaderCells(headDim, 32, 128)
  const sCells = Math.max(8, Math.min(64, seqLen * 2))
  const sliceDepth = Math.max(0.24, (depth / slices) * 0.62)
  const sliceGeo = reg.trackGeo(new THREE.BoxGeometry(width, height, sliceDepth))
  const zSpan = Math.max(depth * 0.88, slices * sliceDepth * 1.42)

  for (let i = 0; i < slices; i++) {
    const mat = createTensorShaderMaterial(reg, palette, [dCells, sCells, 8], {
      seed: 41.2 + i * 5.7,
      preset,
    })
    shaderMaterials.push(mat)
    const mesh = new THREE.Mesh(sliceGeo, mat)
    const z = slices === 1 ? 0 : -zSpan / 2 + (i / (slices - 1)) * zSpan
    mesh.position.set(0, 0, z)
    attachInteractive(mesh, nodeId, node)
    group.add(mesh)
    interactiveMeshes.push(mesh)
    addWireframeEdges(reg, mesh, sliceGeo, '#334155', 0.34, dimmableMaterials)
  }

  // Tight Orthogonal [H, S, d_head] Activation Output Plane paired beside projection weight slices
  const actSliceGeo = reg.trackGeo(new THREE.BoxGeometry(width * 0.38, height * 0.86, sliceDepth * 0.82))
  const actPalette = ROLE_PALETTES.activation
  for (let i = 0; i < slices; i++) {
    const aMat = createTensorShaderMaterial(reg, actPalette, [dCells, sCells, 4], {
      seed: 88.1 + i * 3.3,
      preset,
    })
    shaderMaterials.push(aMat)
    const aMesh = new THREE.Mesh(actSliceGeo, aMat)
    const z = slices === 1 ? 0 : -zSpan / 2 + (i / (slices - 1)) * zSpan
    aMesh.position.set(width * 0.72, 0, z)
    attachInteractive(aMesh, nodeId, node)
    addWireframeEdges(reg, aMesh, actSliceGeo, '#334155', 0.32, dimmableMaterials)
    group.add(aMesh)
    interactiveMeshes.push(aMesh)
  }

  // Simultaneous projection fan beams sweeping W_Q/K/V into Z-fanned head slices
  const beamGeo = reg.trackGeo(new THREE.BoxGeometry(0.18, height * 1.18, zSpan + sliceDepth * 1.25))
  const fanBeams: THREE.Mesh[] = []
  const beamColors = ['#0284c7', '#2563eb', '#0891b2']
  for (let b = 0; b < 3; b++) {
    const beamMat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: beamColors[b],
        emissive: beamColors[b],
        emissiveIntensity: 0.75,
        transparent: true,
        opacity: 0.42,
      }),
    )
    dimmableMaterials.push({ mat: beamMat, baseOpacity: 0.42 })
    const bMesh = new THREE.Mesh(beamGeo, beamMat)
    bMesh.visible = false
    group.add(bMesh)
    fanBeams.push(bMesh)
  }

  // GQA Grouping Tubes when H_kv < H_q
  if (isKvProj && numKvHeads < numHeads && kvSlices < qSlices) {
    const tubeMat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#0891b2',
        emissive: '#06b6d4',
        emissiveIntensity: 0.3,
        transparent: true,
        opacity: 0.85,
      }),
    )
    dimmableMaterials.push({ mat: tubeMat, baseOpacity: 0.85 })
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
    shaderMaterials,
    dimmableMaterials,
    ...attachShaderInteraction(shaderMaterials),
    update: (elapsed, _speed, isActive, animKind) => {
      const activeMode = isActive || animKind === 'qkv'
      fanBeams.forEach((bMesh, bIdx) => {
        bMesh.visible = activeMode
        if (activeMode) {
          bMesh.position.x = Math.sin(elapsed * 2.5 - bIdx * 1.1) * (width * 0.44)
        }
      })
    },
  }
}

function maskModeToUniform(mode: MaskMode | AttentionMatrixDisplay['mask']): number {
  if (mode === 'causal') return 1.0
  if (mode === 'sliding_window') return 2.0
  if (mode === 'windowed_vision' || mode === 'windowed') return 3.0
  if (mode === 'prefix_bidirectional') return 4.0
  if (mode === 'cross_attention') return 5.0
  return 0.0
}

/**
 * 7. Live 3D Q·K^T Softmax Heightfield Grid with Multi-Head Z-Stack + Shader Mask Base + Query-Row Sweep + Sub-Cell Provenance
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
  opts?: {
    rowLabels?: string[]
    colLabels?: string[]
    headDim?: number
    slidingWindow?: number | null
    numHeads?: number
    isRawScores?: boolean
  },
): SceneModelAnimHandle {
  const group = new THREE.Group()
  const interactiveMeshes: THREE.Object3D[] = []
  const highlightMaterials: THREE.MeshStandardMaterial[] = []
  const shaderMaterials: THREE.ShaderMaterial[] = []
  const dimmableMaterials: Array<{ mat: THREE.Material; baseOpacity: number }> = []

  const isRawScores = Boolean(opts?.isRawScores)
  const gridSize = Math.max(4, Math.min(10, initialMatrix?.size ?? 8))
  const plateW = Math.max(width, 4.4)
  const plateD = Math.max(depth, 4.4)
  const cellW = (plateW * 0.88) / gridSize
  const cellD = (plateD * 0.88) / gridSize
  const baseY = -height * 0.28
  const maxBarH = isRawScores ? Math.max(0.55, height * 0.24) : Math.max(1.8, height * 0.72)

  const defaultLabels = Array.from({ length: gridSize }, (_, idx) => `t${idx}`)
  const resolvedMask = initialMatrix?.mask ?? maskMode
  const terrainMeta: SoftmaxTerrainMetadata = {
    nodeId,
    gridSize,
    plateW,
    plateD,
    cellW,
    cellD,
    baseY,
    maxBarH,
    maskMode: resolvedMask,
    headDim: opts?.headDim ?? 64,
    slidingWindow: opts?.slidingWindow ?? null,
    matrix: initialMatrix,
    rowLabels: initialMatrix?.rowLabels ?? opts?.rowLabels ?? defaultLabels,
    colLabels: initialMatrix?.colLabels ?? opts?.colLabels ?? defaultLabels,
    cellWeights: Array.from({ length: gridSize }, () => Array(gridSize).fill(0)),
  }
  group.userData.softmaxTerrain = terrainMeta

  const maskNum = maskModeToUniform(resolvedMask)
  const baseGeo = reg.trackGeo(new THREE.BoxGeometry(plateW, 0.28, plateD))
  const baseMat = createTensorShaderMaterial(
    reg,
    isRawScores ? ROLE_PALETTES.activation : ROLE_PALETTES.aggregate,
    [gridSize * 4, 8, gridSize * 4],
    {
      seed: isRawScores ? 51.9 : 55.3,
      preset: 3,
      maskMode: maskNum,
    },
  )
  shaderMaterials.push(baseMat)
  const baseMesh = new THREE.Mesh(baseGeo, baseMat)
  baseMesh.position.set(0, baseY, 0)
  attachInteractive(baseMesh, nodeId, node)
  baseMesh.userData.softmaxTerrain = terrainMeta
  group.add(baseMesh)
  interactiveMeshes.push(baseMesh)
  addWireframeEdges(reg, baseMesh, baseGeo, '#334155', 0.42, dimmableMaterials)

  // Multi-head Z-stacked echo planes behind Head 0 (bbycroft parallel head stack)
  const echoHeads = Math.min(3, Math.max(0, (opts?.numHeads ?? 4) - 1))
  if (echoHeads > 0) {
    const echoGeo = reg.trackGeo(new THREE.BoxGeometry(plateW * 0.94, 0.16, plateD * 0.94))
    for (let h = 1; h <= echoHeads; h++) {
      const eMat = reg.trackMat(
        new THREE.MeshStandardMaterial({
          color: isRawScores ? '#99f6e4' : '#fde68a',
          transparent: true,
          opacity: Math.max(0.22, 0.46 - h * 0.08),
          roughness: 0.55,
        }),
      )
      dimmableMaterials.push({ mat: eMat, baseOpacity: eMat.opacity })
      const eMesh = new THREE.Mesh(echoGeo, eMat)
      eMesh.position.set(0, baseY - h * 0.34, -h * 0.62)
      addWireframeEdges(reg, eMesh, echoGeo, '#64748b', 0.36, dimmableMaterials)
      group.add(eMesh)
    }
  }

  const unitBarGeo = reg.trackGeo(new THREE.BoxGeometry(cellW * 0.84, 1, cellD * 0.84))

  const cellMeshes: THREE.Mesh[][] = []
  for (let r = 0; r < gridSize; r++) {
    const row: THREE.Mesh[] = []
    for (let c = 0; c < gridSize; c++) {
      const mat = reg.trackMat(
        new THREE.MeshStandardMaterial({
          color: '#f59e0b',
          emissive: '#b45309',
          emissiveIntensity: 0.2,
          roughness: 0.32,
          metalness: 0.12,
        }),
      )
      const mesh = new THREE.Mesh(unitBarGeo, mat)
      const x = -((gridSize - 1) * cellW) / 2 + c * cellW
      const z = -((gridSize - 1) * cellD) / 2 + r * cellD
      mesh.position.set(x, baseY + 0.16, z)
      attachInteractive(mesh, nodeId, node)
      mesh.userData.softmaxTerrain = terrainMeta
      mesh.userData.softmaxCell = { r, c }
      group.add(mesh)
      interactiveMeshes.push(mesh)
      row.push(mesh)
    }
    cellMeshes.push(row)
  }

  // Query row-by-row dependency highlight plane + laser sweep
  const sweepGeo = reg.trackGeo(new THREE.BoxGeometry(plateW * 0.91, 0.16, cellD * 0.96))
  const sweepMat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      color: '#0284c7',
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
    }),
  )
  const rowSweepBar = new THREE.Mesh(sweepGeo, sweepMat)
  rowSweepBar.visible = false
  group.add(rowSweepBar)

  const laserGeo = reg.trackGeo(new THREE.BoxGeometry(plateW * 0.92, 0.08, 0.08))
  const laserMat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      color: '#06b6d4',
      transparent: true,
      opacity: 0.85,
    }),
  )
  const queryLaser = new THREE.Mesh(laserGeo, laserMat)
  queryLaser.visible = false
  group.add(queryLaser)

  // Weighted fiber beams streaming upward from active row cells toward Scores * V
  const fiberGeo = reg.trackGeo(new THREE.CylinderGeometry(0.035, 0.035, maxBarH * 0.9, 6))
  const fiberBeams: THREE.Mesh[] = []
  for (let c = 0; c < gridSize; c++) {
    const fMat = reg.trackMat(
      new THREE.MeshBasicMaterial({
        color: '#0ea5e9',
        transparent: true,
        opacity: 0.5,
      }),
    )
    const fMesh = new THREE.Mesh(fiberGeo, fMat)
    fMesh.visible = false
    group.add(fMesh)
    fiberBeams.push(fMesh)
  }

  // Sub-cell hover cursor + orthogonal row/column dependency crosshair
  const cursorGeo = reg.trackGeo(new THREE.BoxGeometry(cellW * 0.98, 1, cellD * 0.98))
  const cursorMat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      color: '#0284c7',
      transparent: true,
      opacity: 0.28,
      depthWrite: false,
    }),
  )
  const hoverCursor = new THREE.Mesh(cursorGeo, cursorMat)
  hoverCursor.visible = false
  addWireframeEdges(reg, hoverCursor, cursorGeo, '#0369a1', 0.95)
  group.add(hoverCursor)

  const colGuideGeo = reg.trackGeo(new THREE.BoxGeometry(cellW * 0.96, 0.12, plateD * 0.9))
  const colGuideMat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      color: '#0ea5e9',
      transparent: true,
      opacity: 0.24,
      depthWrite: false,
    }),
  )
  const hoverColGuide = new THREE.Mesh(colGuideGeo, colGuideMat)
  hoverColGuide.visible = false
  group.add(hoverColGuide)

  let hoveredCell: { r: number; c: number } | null = null

  const positionCursor = (r: number, c: number) => {
    const target = cellMeshes[r]?.[c]
    if (!target) {
      hoverCursor.visible = false
      hoverColGuide.visible = false
      return
    }
    const barH = Math.max(0.22, target.scale.y)
    hoverCursor.visible = true
    hoverCursor.scale.set(1, barH + 0.14, 1)
    hoverCursor.position.set(target.position.x, baseY + 0.16 + (barH + 0.14) * 0.5, target.position.z)

    hoverColGuide.visible = true
    hoverColGuide.position.set(target.position.x, baseY + 0.22, 0)
  }

  let currentMatrix: AttentionMatrixDisplay | undefined = initialMatrix
  const applyMatrix = (matrix: AttentionMatrixDisplay | undefined, activeRow = -1) => {
    currentMatrix = matrix
    terrainMeta.matrix = matrix
    if (matrix?.mask) {
      terrainMeta.maskMode = matrix.mask
      baseMat.uniforms.uMaskMode.value = maskModeToUniform(matrix.mask)
    }
    if (matrix?.rowLabels?.length) terrainMeta.rowLabels = matrix.rowLabels
    if (matrix?.colLabels?.length) terrainMeta.colLabels = matrix.colLabels

    if (activeRow >= 0 && activeRow < gridSize) {
      const rz = -((gridSize - 1) * cellD) / 2 + activeRow * cellD
      rowSweepBar.visible = true
      rowSweepBar.position.set(0, baseY + 0.22, rz)
      queryLaser.visible = true
      queryLaser.position.set(0, baseY + 0.36, rz)
    } else {
      rowSweepBar.visible = false
      queryLaser.visible = false
    }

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
        terrainMeta.cellWeights[r][c] = clamped
        const masked = clamped <= 0.0001
        const isPulseRow = r === activeRow
        const barH = masked ? 0.05 : (0.2 + clamped * maxBarH) * (isPulseRow ? 1.15 : 1.0)
        mesh.scale.y = barH
        mesh.position.y = baseY + 0.16 + barH * 0.5

        if (masked) {
          mat.color.set('#cbd5e1')
          mat.emissive.set('#94a3b8')
          mat.emissiveIntensity = 0.04
        } else {
          const heat = Math.min(1, clamped * 1.45)
          mat.color.setRGB(0.12 + heat * 0.78, 0.72 - heat * 0.14, 0.56 - heat * 0.36)
          mat.emissive.setRGB(0.08 + heat * 0.45, 0.32 + heat * 0.15, 0.18)
          mat.emissiveIntensity = isPulseRow ? 0.85 : 0.18 + heat * 0.25
        }

        if (r === activeRow && fiberBeams[c]) {
          const fBeam = fiberBeams[c]
          if (masked || clamped < 0.04) {
            fBeam.visible = false
          } else {
            fBeam.visible = true
            fBeam.position.set(mesh.position.x, baseY + 0.16 + barH + maxBarH * 0.38, mesh.position.z)
            fBeam.scale.set(0.7 + clamped * 0.9, 0.45 + clamped * 0.75, 0.7 + clamped * 0.9)
            ;(fBeam.material as THREE.MeshBasicMaterial).opacity = 0.22 + clamped * 0.58
          }
        }
      }
    }
    if (activeRow < 0) {
      for (const fBeam of fiberBeams) fBeam.visible = false
    }
    if (hoveredCell) {
      positionCursor(hoveredCell.r, hoveredCell.c)
    }
  }

  applyMatrix(initialMatrix)

  return {
    nodeId,
    kind: 'softmax_terrain',
    group,
    interactiveMeshes,
    highlightMaterials,
    shaderMaterials,
    dimmableMaterials,
    ...attachShaderInteraction(shaderMaterials),
    updateSoftmax: (matrix, pulseRow) => applyMatrix(matrix, pulseRow),
    setHoverCell: (row, col) => {
      hoveredCell = { r: row, c: col }
      positionCursor(row, col)
    },
    clearHoverCell: () => {
      hoveredCell = null
      hoverCursor.visible = false
      hoverColGuide.visible = false
    },
    update: (elapsed, _speed, isActive, animKind) => {
      const activeMode = isActive || animKind === 'softmax'
      const pulseRow = activeMode ? Math.floor((elapsed * 2.2) % gridSize) : -1
      applyMatrix(currentMatrix, pulseRow)
    },
  }
}

/**
 * 8. MoE Router Manifold (GLSL3 Shader) & Multi-Bead Bezier Expert Conduits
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
  const shaderMaterials: THREE.ShaderMaterial[] = []
  const dimmableMaterials: Array<{ mat: THREE.Material; baseOpacity: number }> = []

  const shownExperts = Math.min(10, Math.max(4, numExperts))
  const routerGeo = reg.trackGeo(new THREE.BoxGeometry(width * 0.86, height * 0.28, depth * 0.42))
  const routerMat = createTensorShaderMaterial(reg, ROLE_PALETTES.aggregate, [shownExperts * 4, 16, 16], {
    seed: 61.5,
    preset,
  })
  shaderMaterials.push(routerMat)
  const routerMesh = new THREE.Mesh(routerGeo, routerMat)
  routerMesh.position.set(0, -height * 0.55, 0)
  attachInteractive(routerMesh, nodeId, node)
  group.add(routerMesh)
  interactiveMeshes.push(routerMesh)
  addWireframeEdges(reg, routerMesh, routerGeo, '#1e293b', 0.78, dimmableMaterials)

  const expW = Math.max(0.55, (width * 0.92) / shownExperts * 0.72)
  const expH = Math.max(1.1, height * 0.62)
  const expD = Math.max(0.8, depth * 0.48)
  const expGeo = reg.trackGeo(new THREE.BoxGeometry(expW, expH * 0.44, expD))
  const expShaderMat = createTensorShaderMaterial(reg, ROLE_PALETTES.weights, [256, 64, 64], {
    seed: 73.1,
    preset,
  })
  shaderMaterials.push(expShaderMat)

  const barGeo = reg.trackGeo(new THREE.BoxGeometry(expW * 0.5, 1, expW * 0.5))
  const beadGeo = reg.trackGeo(new THREE.SphereGeometry(0.11, 10, 10))
  const expertMeshes: THREE.Mesh[] = []
  const expertTopMeshes: THREE.Mesh[] = []
  const expertWireframes: THREE.LineSegments[] = []
  const gateBars: THREE.Mesh[] = []
  const conduitMeshes: THREE.Mesh[] = []
  const conduitCurves: THREE.CubicBezierCurve3[] = []
  const conduitBeads: Array<Array<{ mesh: THREE.Mesh; offset: number }>> = []
  const activeFlags: boolean[] = Array(shownExperts).fill(false)
  const span = Math.max(width * 0.96, shownExperts * expW * 1.38)

  for (let i = 0; i < shownExperts; i++) {
    const x = -span / 2 + (i / (shownExperts - 1)) * span
    const z = ((i % 2) - 0.5) * depth * 0.38

    const barMat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#d97706',
        emissive: '#b45309',
        emissiveIntensity: 0.25,
      }),
    )
    const bar = new THREE.Mesh(barGeo, barMat)
    bar.position.set(x * 0.72, -height * 0.35, 0)
    group.add(bar)
    gateBars.push(bar)

    const inactiveMat = reg.trackMat(
      new THREE.MeshBasicMaterial({
        color: '#94a3b8',
        wireframe: true,
        transparent: true,
        opacity: 0.24,
      }),
    )

    const expMesh = new THREE.Mesh(expGeo, expShaderMat)
    expMesh.position.set(x, height * 0.28, z)
    expMesh.userData.activeMat = expShaderMat
    expMesh.userData.inactiveMat = inactiveMat
    attachInteractive(expMesh, nodeId, node)
    group.add(expMesh)
    interactiveMeshes.push(expMesh)
    expertMeshes.push(expMesh)
    const wire = addWireframeEdges(reg, expMesh, expGeo, '#1e293b', 0.78)
    expertWireframes.push(wire)

    const expTopMesh = new THREE.Mesh(expGeo, expShaderMat)
    expTopMesh.position.set(x, height * 0.58, z)
    attachInteractive(expTopMesh, nodeId, node)
    addWireframeEdges(reg, expTopMesh, expGeo, '#1e293b', 0.78)
    group.add(expTopMesh)
    interactiveMeshes.push(expTopMesh)
    expertTopMeshes.push(expTopMesh)

    const curve = new THREE.CubicBezierCurve3(
      new THREE.Vector3(x * 0.72, -height * 0.35, 0),
      new THREE.Vector3(x * 0.78, 0, z * 0.4),
      new THREE.Vector3(x * 0.96, height * 0.1, z * 0.8),
      new THREE.Vector3(x, height * 0.28 - expH * 0.22, z),
    )
    conduitCurves.push(curve)
    const tubeGeo = reg.trackGeo(new THREE.TubeGeometry(curve, 16, 0.06, 6, false))
    const tubeMat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#d97706',
        emissive: '#f59e0b',
        emissiveIntensity: 0.35,
        transparent: true,
        opacity: 0.88,
      }),
    )
    const tube = new THREE.Mesh(tubeGeo, tubeMat)
    group.add(tube)
    conduitMeshes.push(tube)

    const beadsForExp: Array<{ mesh: THREE.Mesh; offset: number }> = []
    for (let b = 0; b < 3; b++) {
      const bMat = reg.trackMat(
        new THREE.MeshStandardMaterial({
          color: '#f59e0b',
          emissive: '#d97706',
          emissiveIntensity: 1.1,
        }),
      )
      const bead = new THREE.Mesh(beadGeo, bMat)
      bead.visible = false
      group.add(bead)
      beadsForExp.push({ mesh: bead, offset: b / 3 })
    }
    conduitBeads.push(beadsForExp)
  }

  if (sharedExperts > 0) {
    const sharedGeo = reg.trackGeo(new THREE.BoxGeometry(expW * 1.4, expH * 0.9, expD * 1.1))
    const sharedMat = createTensorShaderMaterial(reg, ROLE_PALETTES.activation, [256, 64, 64], {
      seed: 91.4,
      preset,
    })
    shaderMaterials.push(sharedMat)
    const sharedMesh = new THREE.Mesh(sharedGeo, sharedMat)
    sharedMesh.position.set(0, height * 0.46, depth * 0.65)
    attachInteractive(sharedMesh, nodeId, node)
    group.add(sharedMesh)
    interactiveMeshes.push(sharedMesh)
    addWireframeEdges(reg, sharedMesh, sharedGeo, '#1e293b', 0.85, dimmableMaterials)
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
      activeFlags[i] = isExpActive
      const weight = isExpActive ? (activeWeightMap.get(i) ?? 0.75) : 0.04
      const barH = (isExpActive ? 0.24 : 0.08) + Math.max(0.02, weight) * (height * 0.48)
      gateBars[i].scale.y = barH
      gateBars[i].position.y = -height * 0.4 + barH * 0.5

      const expMesh = expertMeshes[i]
      const cMat = conduitMeshes[i].material as THREE.MeshStandardMaterial
      const wMat = expertWireframes[i].material as THREE.LineBasicMaterial

      if (isExpActive) {
        expMesh.material = expMesh.userData.activeMat as THREE.Material
        cMat.opacity = 0.95
        cMat.emissiveIntensity = 0.55
        wMat.opacity = 0.88
        expertTopMeshes[i].visible = true
      } else {
        expMesh.material = expMesh.userData.inactiveMat as THREE.Material
        cMat.opacity = 0.16
        cMat.emissiveIntensity = 0.02
        wMat.opacity = 0.28
        expertTopMeshes[i].visible = false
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
    shaderMaterials,
    dimmableMaterials,
    updateMoe: applyRouting,
    update: (elapsed, speed, isActive, animKind) => {
      const activeMode = isActive || animKind === 'moe'
      conduitMeshes.forEach((tube, idx) => {
        const mat = tube.material as THREE.MeshStandardMaterial
        const expActive = activeFlags[idx]
        if (expActive) {
          const pulse = 0.5 + 0.5 * Math.sin(elapsed * 5 - idx)
          mat.emissiveIntensity = activeMode ? 0.45 + pulse * 0.75 : 0.3
        }
        const beads = conduitBeads[idx]
        const curve = conduitCurves[idx]
        for (const b of beads) {
          b.mesh.visible = expActive && activeMode
          if (b.mesh.visible) {
            const t = (elapsed * 0.85 * Math.max(0.5, speed) + b.offset) % 1
            curve.getPointAt(t, b.mesh.position)
          }
        }
      })
    },
  }
}

/**
 * 9. VLM 2x2 Spatial Merger Funnel with 4 Converging Patch Cubes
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
  const shaderMaterials: THREE.ShaderMaterial[] = []
  const dimmableMaterials: Array<{ mat: THREE.Material; baseOpacity: number }> = []

  const topR = Math.max(1.4, width * 0.42)
  const botR = Math.max(0.65, width * 0.18)
  const funnelGeo = reg.trackGeo(new THREE.CylinderGeometry(botR, topR, height * 0.9, 4))
  const funnelMat = createTensorShaderMaterial(reg, ROLE_PALETTES.adapter, [64, 32, 64], {
    seed: 103.5,
    preset,
  })
  shaderMaterials.push(funnelMat)
  const funnelMesh = new THREE.Mesh(funnelGeo, funnelMat)
  funnelMesh.rotation.y = Math.PI / 4
  attachInteractive(funnelMesh, nodeId, node)
  group.add(funnelMesh)
  interactiveMeshes.push(funnelMesh)
  addWireframeEdges(reg, funnelMesh, funnelGeo, '#1e293b', 0.8, dimmableMaterials)

  const count = Math.min(4, Math.max(2, mergeSize * mergeSize))
  const pipeMat = reg.trackMat(
    new THREE.MeshStandardMaterial({
      color: '#db2777',
      emissive: '#be185d',
      emissiveIntensity: 0.35,
      transparent: true,
      opacity: 0.88,
    }),
  )
  dimmableMaterials.push({ mat: pipeMat, baseOpacity: 0.88 })

  const cubeGeo = reg.trackGeo(new THREE.BoxGeometry(0.32, 0.32, 0.32))
  const cubeMat = reg.trackMat(
    new THREE.MeshStandardMaterial({
      color: '#a855f7',
      emissive: '#7e22ce',
      emissiveIntensity: 0.6,
    }),
  )
  const patchCubes: Array<{ mesh: THREE.Mesh; curve: THREE.CatmullRomCurve3 }> = []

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

    const cube = new THREE.Mesh(cubeGeo, cubeMat)
    addWireframeEdges(reg, cube, cubeGeo, '#1e293b', 0.75)
    group.add(cube)
    patchCubes.push({ mesh: cube, curve })
  }

  return {
    nodeId,
    kind: 'spatial_merge',
    group,
    interactiveMeshes,
    highlightMaterials,
    shaderMaterials,
    dimmableMaterials,
    update: (elapsed, speed, isActive, animKind) => {
      const activeMode = isActive || animKind === 'merger'
      pipeMat.emissiveIntensity = activeMode ? 0.55 + 0.4 * Math.sin(elapsed * 4.5) : 0.2
      patchCubes.forEach((pc, idx) => {
        pc.mesh.visible = activeMode
        if (activeMode) {
          const t = (elapsed * 0.75 * Math.max(0.5, speed) + idx * 0.08) % 1
          pc.curve.getPointAt(t, pc.mesh.position)
          pc.mesh.rotation.y = elapsed * 2 + idx
        }
      })
    },
  }
}

/**
 * 10. Precision (+) Add / Fusion / (x) Hadamard Ring Core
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
  const dimmableMaterials: Array<{ mat: THREE.Material; baseOpacity: number }> = []

  const color = mode === 'fusion' ? '#db2777' : mode === 'hadamard' ? '#d97706' : '#059669'
  const emissive = mode === 'fusion' ? '#be185d' : mode === 'hadamard' ? '#b45309' : '#047857'

  const r = 0.78 * radiusScale
  const ringGeo = reg.trackGeo(new THREE.TorusGeometry(r, 0.14 * radiusScale, 14, 36))
  const mat = reg.trackMat(
    new THREE.MeshStandardMaterial({
      color,
      emissive,
      emissiveIntensity: 0.35,
      roughness: 0.25,
      metalness: 0.32,
    }),
  )
  highlightMaterials.push(mat)
  const ring = new THREE.Mesh(ringGeo, mat)
  attachInteractive(ring, nodeId, node)
  group.add(ring)
  interactiveMeshes.push(ring)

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

  const pulseSpheres: THREE.Mesh[] = []
  if (mode === 'hadamard') {
    const toothGeo = reg.trackGeo(new THREE.BoxGeometry(0.18 * radiusScale, 0.26 * radiusScale, 0.22 * radiusScale))
    for (let t = 0; t < 6; t++) {
      const ang = (t / 6) * Math.PI * 2
      const tooth = new THREE.Mesh(toothGeo, mat)
      tooth.position.set(Math.cos(ang) * (r + 0.14 * radiusScale), Math.sin(ang) * (r + 0.14 * radiusScale), 0)
      tooth.rotation.z = ang
      group.add(tooth)
    }
    const sGeo = reg.trackGeo(new THREE.SphereGeometry(0.16 * radiusScale, 12, 12))
    const sMat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#f59e0b',
        emissive: '#d97706',
        emissiveIntensity: 1.0,
      }),
    )
    for (let i = 0; i < 2; i++) {
      const s = new THREE.Mesh(sGeo, sMat)
      s.visible = false
      group.add(s)
      pulseSpheres.push(s)
    }
  }

  return {
    nodeId,
    kind: mode,
    group,
    interactiveMeshes,
    highlightMaterials,
    dimmableMaterials,
    update: (elapsed, _speed, isActive, animKind) => {
      const activeMode =
        isActive ||
        (mode === 'add' && animKind === 'residual') ||
        (mode === 'fusion' && animKind === 'merger') ||
        (mode === 'hadamard' && animKind === 'swiglu')
      const pulse = 0.5 + 0.5 * Math.sin(elapsed * 4.0)
      mat.emissiveIntensity = activeMode ? 0.55 + pulse * 0.6 : 0.18
      if (mode === 'fusion' || mode === 'hadamard') {
        group.rotation.y = elapsed * (activeMode ? 1.8 : 0.4)
      }
      if (mode === 'hadamard' && pulseSpheres.length === 2) {
        const t = (elapsed * 1.4) % 1
        const offset = (1 - t) * (r * 2.4)
        pulseSpheres[0].visible = activeMode
        pulseSpheres[1].visible = activeMode
        pulseSpheres[0].position.set(-offset, 0, 0)
        pulseSpheres[1].position.set(offset, 0, 0)
      }
    },
  }
}

/**
 * 11. Norm gamma/beta & mu/sigma Gold Gauge Bars + Shader Aggregate Strip
 */
export function buildNormStripModel(
  reg: ResourceRegistry,
  nodeId: string,
  node: LayoutedNode | null,
  width: number,
  height: number,
  depth: number,
  preset: DetailPreset,
  hiddenSize = 1024,
): SceneModelAnimHandle {
  const group = new THREE.Group()
  const interactiveMeshes: THREE.Object3D[] = []
  const highlightMaterials: THREE.MeshStandardMaterial[] = []
  const shaderMaterials: THREE.ShaderMaterial[] = []
  const dimmableMaterials: Array<{ mat: THREE.Material; baseOpacity: number }> = []

  const hCells = mapDimToShaderCells(hiddenSize, 64, 384)
  const slabGeo = reg.trackGeo(new THREE.BoxGeometry(width, height, depth))
  const mat = createTensorShaderMaterial(reg, ROLE_PALETTES.aggregate, [hCells, 8, 16], {
    seed: 121.3,
    preset,
  })
  shaderMaterials.push(mat)
  const slab = new THREE.Mesh(slabGeo, mat)
  attachInteractive(slab, nodeId, node)
  group.add(slab)
  interactiveMeshes.push(slab)
  addWireframeEdges(reg, slab, slabGeo, '#1e293b', 0.78, dimmableMaterials)

  const gaugeBars: THREE.Mesh[] = []
  const gaugeCount = 7
  const gGeo = reg.trackGeo(new THREE.BoxGeometry(width * 0.065, 1, depth * 0.42))
  for (let i = 0; i < gaugeCount; i++) {
    const gMat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#f59e0b',
        emissive: '#d97706',
        emissiveIntensity: 0.45,
      }),
    )
    const gMesh = new THREE.Mesh(gGeo, gMat)
    gMesh.position.set(-width * 0.38 + (i / (gaugeCount - 1)) * width * 0.76, height * 0.65, depth * 0.2)
    addWireframeEdges(reg, gMesh, gGeo, '#78350f', 0.65, dimmableMaterials)
    group.add(gMesh)
    gaugeBars.push(gMesh)
  }

  const normScanGeo = reg.trackGeo(new THREE.BoxGeometry(0.2, height * 1.4, depth * 1.15))
  const normScanMat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      color: '#d97706',
      transparent: true,
      opacity: 0.48,
    }),
  )
  const normScanBar = new THREE.Mesh(normScanGeo, normScanMat)
  normScanBar.visible = false
  group.add(normScanBar)

  let stripMesh: THREE.Mesh | null = null
  if (preset >= 3) {
    const stripGeo = reg.trackGeo(new THREE.BoxGeometry(width * 0.94, height * 0.34, depth * 0.45))
    const stripMat = makeStandardMat(reg, ROLE_PALETTES.aggregate, { emissiveIntensity: 0.45 })
    stripMat.color.set('#fbbf24')
    stripMesh = new THREE.Mesh(stripGeo, stripMat)
    stripMesh.position.set(0, height * 0.72, depth * 0.2)
    addWireframeEdges(reg, stripMesh, stripGeo, '#78350f', 0.6, dimmableMaterials)
    group.add(stripMesh)
  }

  return {
    nodeId,
    kind: 'norm',
    group,
    interactiveMeshes,
    highlightMaterials,
    shaderMaterials,
    dimmableMaterials,
    update: (elapsed, _speed, isActive, animKind) => {
      const activeMode = isActive || animKind === 'norm'
      normScanBar.visible = activeMode
      if (activeMode) {
        normScanBar.position.x = Math.sin(elapsed * 2.4) * (width * 0.42)
      }
      gaugeBars.forEach((g, idx) => {
        const wave = 0.5 + 0.5 * Math.sin(elapsed * 4.2 - idx * 0.7)
        const h = activeMode ? 0.3 + wave * 0.72 : 0.22
        g.scale.y = h
        g.position.y = height * 0.5 + h * 0.5
        const gMat = g.material as THREE.MeshStandardMaterial
        gMat.emissiveIntensity = activeMode ? 0.55 + wave * 0.65 : 0.16
      })
      if (stripMesh) {
        const sMat = stripMesh.material as THREE.MeshStandardMaterial
        sMat.emissiveIntensity = activeMode ? 0.75 : 0.22
      }
    },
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
  const dimmableMaterials: Array<{ mat: THREE.Material; baseOpacity: number }> = []

  const maxBars = 6
  const barW = (width * 0.85) / maxBars * 0.68
  const barGeo = reg.trackGeo(new THREE.BoxGeometry(barW, 1, barW))
  const span = width * 0.82
  const maxBarH = Math.max(2.6, height * 1.9)

  const bars: THREE.Mesh[] = []
  const targetHeights: number[] = Array(maxBars).fill(1)
  const labelSprites: THREE.Sprite[] = []

  const crownGeo = reg.trackGeo(new THREE.OctahedronGeometry(barW * 0.42, 0))
  const crownMat = reg.trackMat(
    new THREE.MeshStandardMaterial({
      color: '#10b981',
      emissive: '#059669',
      emissiveIntensity: 0.75,
      roughness: 0.2,
      metalness: 0.45,
    }),
  )
  const topCrown = new THREE.Mesh(crownGeo, crownMat)
  addWireframeEdges(reg, topCrown, crownGeo, '#064e3b', 0.8)
  group.add(topCrown)

  for (let i = 0; i < maxBars; i++) {
    const bMat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: i === 0 ? '#10b981' : '#0ea5e9',
        emissive: i === 0 ? '#059669' : '#0284c7',
        emissiveIntensity: i === 0 ? 0.45 : 0.2,
        roughness: 0.28,
      }),
    )
    highlightMaterials.push(bMat)
    const bar = new THREE.Mesh(barGeo, bMat)
    const x = -span / 2 + (i / (maxBars - 1)) * span
    bar.position.set(x, 0, depth * 0.1)
    attachInteractive(bar, nodeId, node)
    addWireframeEdges(reg, bar, barGeo, '#1e293b', 0.72, dimmableMaterials)
    group.add(bar)
    interactiveMeshes.push(bar)
    bars.push(bar)

    const sMat = reg.trackMat(new THREE.SpriteMaterial({ transparent: true }))
    const sprite = new THREE.Sprite(sMat)
    sprite.scale.set(barW * 2.5, barW * 1.25, 1)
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
        targetHeights[i] = 0
        return
      }
      bar.visible = true
      sprite.visible = true
      const normH = Math.max(0.28, (item.prob / topProb) * maxBarH)
      targetHeights[i] = normH
      bar.scale.y = normH
      bar.position.y = normH * 0.5
      sprite.position.y = normH + 0.75

      const oldMap = sprite.material.map
      if (oldMap) oldMap.dispose()
      const tex = createTextTileTexture(
        reg,
        item.label,
        `${(item.prob * 100).toFixed(1)}%`,
        '#ffffff',
        i === 0 ? '#059669' : '#0284c7',
        '#0f172a',
        i === 0 ? '#047857' : '#0369a1',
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
    dimmableMaterials,
    updatePredictions: applyPredictions,
    update: (elapsed, _speed, isActive, animKind) => {
      const activeMode = isActive || animKind === 'logits'
      bars.forEach((bar, idx) => {
        if (!bar.visible) return
        const mat = bar.material as THREE.MeshStandardMaterial
        const baseH = targetHeights[idx] || 0.5
        const wave = activeMode ? 0.85 + 0.25 * Math.sin(elapsed * 4.0 - idx * 0.5) : 1.0
        const h = baseH * wave
        bar.scale.y = h
        bar.position.y = h * 0.5
        labelSprites[idx].position.y = h + 0.75
        mat.emissiveIntensity = activeMode ? (idx === 0 ? 0.85 : 0.45) : 0.16
        if (idx === 0) {
          topCrown.position.set(bar.position.x, h + 0.25 + (activeMode ? Math.sin(elapsed * 4) * 0.12 : 0), bar.position.z)
          topCrown.rotation.y = elapsed * (activeMode ? 2.2 : 0.6)
        }
      })
    },
  }
}

/**
 * 13. GLSL3 Shader-Rendered Multi-Slice 3D Tensor Block + Orthogonal Matrix-Multiply Output Triad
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
  dimsInfo?: { cols?: number; rows?: number; depthCells?: number; seed?: number },
): SceneModelAnimHandle {
  const group = new THREE.Group()
  const interactiveMeshes: THREE.Object3D[] = []
  const highlightMaterials: THREE.MeshStandardMaterial[] = []
  const shaderMaterials: THREE.ShaderMaterial[] = []
  const dimmableMaterials: Array<{ mat: THREE.Material; baseOpacity: number }> = []

  const kind = node?.kind ?? ''
  const palette = ROLE_PALETTES[role]
  const cols = dimsInfo?.cols ?? mapDimToShaderCells(typeof node?.out_dim === 'number' ? node.out_dim : 1024, 64, 384)
  const rows = dimsInfo?.rows ?? mapDimToShaderCells(typeof node?.in_dim === 'number' ? node.in_dim : 512, 32, 256)
  const dCells = dimsInfo?.depthCells ?? 32

  // Single continuous precision-machined 3D matrix slab (bbycroft.net/llm style)
  const geo = reg.trackGeo(new THREE.BoxGeometry(width, height, depth))
  const mainMat = createTensorShaderMaterial(reg, palette, [cols, Math.max(8, rows), dCells], {
    seed: dimsInfo?.seed ?? 13.7,
    preset,
  })
  shaderMaterials.push(mainMat)
  const mainMesh = new THREE.Mesh(geo, mainMat)
  attachInteractive(mainMesh, nodeId, node)
  group.add(mainMesh)
  interactiveMeshes.push(mainMesh)
  addWireframeEdges(reg, mainMesh, geo, '#334155', 0.34, dimmableMaterials)

  // Tight Orthogonal Matrix-Multiply Activation Triad (X · W -> Y) for Weight Projections in Modules/Deep
  let actMatRef: THREE.ShaderMaterial | null = null
  const isLinearWeight =
    preset >= 2 &&
    (kind.endsWith('_proj') || kind === 'fc1' || kind === 'fc2' || kind === 'gate_up_fused' || kind === 'lm_head')
  if (isLinearWeight) {
    const actW = width * 0.38
    const actGeo = reg.trackGeo(new THREE.BoxGeometry(actW, height * 0.90, depth * 0.62))
    const actMat = createTensorShaderMaterial(reg, ROLE_PALETTES.activation, [cols, 16, 16], {
      seed: (dimsInfo?.seed ?? 13.7) + 47.9,
      preset,
    })
    actMatRef = actMat
    shaderMaterials.push(actMat)
    const actSlab = new THREE.Mesh(actGeo, actMat)
    actSlab.position.set(width * 0.5 + 0.34 + actW * 0.5, 0, -depth * 0.12)
    attachInteractive(actSlab, nodeId, node)
    addWireframeEdges(reg, actSlab, actGeo, '#334155', 0.32, dimmableMaterials)
    group.add(actSlab)
    interactiveMeshes.push(actSlab)

    // Sleek orthogonal dot-product connector hairline joining Weight -> Output Activation slab
    const busGeo = reg.trackGeo(new THREE.BoxGeometry(0.36, 0.08, 0.08))
    const busMat = reg.trackMat(new THREE.MeshBasicMaterial({ color: '#0284c7', transparent: true, opacity: 0.85 }))
    dimmableMaterials.push({ mat: busMat, baseOpacity: 0.85 })
    const bus = new THREE.Mesh(busGeo, busMat)
    bus.position.set(width * 0.5 + 0.17, 0, -depth * 0.06)
    group.add(bus)
  }

  // Illuminated 3D SiLU/GELU activation curve delicately offset in front of gate/act blocks
  let siluMesh: THREE.Mesh | null = null
  if (kind === 'gate_proj' || kind === 'gate_up_fused' || kind === 'act_op' || kind === 'ffn') {
    const siluPts: THREE.Vector3[] = []
    for (let i = 0; i <= 20; i++) {
      const u = (i / 20) * 6 - 3
      const sig = 1 / (1 + Math.exp(-u))
      const yVal = u * sig
      siluPts.push(new THREE.Vector3((u / 3) * width * 0.36, (yVal / 3) * height * 0.42, depth * 0.55))
    }
    const siluCurve = new THREE.CatmullRomCurve3(siluPts)
    const siluGeo = reg.trackGeo(new THREE.TubeGeometry(siluCurve, 24, 0.052, 8, false))
    const siluMat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#f59e0b',
        emissive: '#d97706',
        emissiveIntensity: 0.65,
      }),
    )
    siluMesh = new THREE.Mesh(siluGeo, siluMat)
    group.add(siluMesh)
  }

  const waveGeo = reg.trackGeo(new THREE.BoxGeometry(0.16, height * 1.06, depth * 1.06))
  const waveMat = reg.trackMat(
    new THREE.MeshStandardMaterial({
      color: '#0284c7',
      emissive: '#0ea5e9',
      emissiveIntensity: 0.75,
      transparent: true,
      opacity: 0.36,
    }),
  )
  const waveMesh = new THREE.Mesh(waveGeo, waveMat)
  waveMesh.visible = false
  group.add(waveMesh)

  return {
    nodeId,
    kind: node?.kind ?? 'tensor_slab',
    group,
    interactiveMeshes,
    highlightMaterials,
    shaderMaterials,
    dimmableMaterials,
    ...attachShaderInteraction(shaderMaterials),
    update: (elapsed, _speed, isActive, animKind) => {
      const isSwigluKind =
        animKind === 'swiglu' &&
        (kind.includes('gate') || kind.includes('up') || kind.includes('down') || kind === 'ffn' || kind === 'fc1' || kind === 'fc2')
      const showWave = isActive || isSwigluKind
      waveMesh.visible = showWave
      if (showWave) {
        const sweepT = 0.5 + 0.5 * Math.sin(elapsed * 2.2)
        waveMesh.position.x = (sweepT - 0.5) * (width * 0.88)
        if (actMatRef && mainMat.uniforms.uDepBand && actMatRef.uniforms.uDepBand) {
          ;(mainMat.uniforms.uDepBand.value as THREE.Vector3).set(1, sweepT, 0.85)
          ;(actMatRef.uniforms.uDepBand.value as THREE.Vector3).set(0, sweepT, 0.85)
        }
      }
      if (siluMesh) {
        const sMat = siluMesh.material as THREE.MeshStandardMaterial
        sMat.emissiveIntensity = showWave ? 0.95 + 0.45 * Math.sin(elapsed * 4.5) : 0.25
      }
    },
  }
}

/**
 * 14. Overview Ghost Layer Stack behind repeated transformer/vision block (Light Studio Slate)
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
        color: '#cbd5e1',
        emissive: '#94a3b8',
        emissiveIntensity: 0.04,
        transparent: true,
        opacity: Math.max(0.14, 0.36 - i * 0.06),
        roughness: 0.7,
      }),
    )
    const mesh = new THREE.Mesh(geo, mat)
    mesh.position.set(0, 0, -i * (depth * 0.9 + 1.6))
    group.add(mesh)
    addWireframeEdges(reg, mesh, geo, '#64748b', 0.42)
  }
  return group
}

/**
 * Builds a crisp rounded-elbow orthogonal 3D architectural bus conduit through a polyline of waypoints.
 */
export function buildOrthogonalConduitTube(
  reg: ResourceRegistry,
  points: THREE.Vector3[],
  colorHex: string,
  radius = 0.068,
  opacity = 0.74,
): { mesh: THREE.Mesh; curve: THREE.CurvePath<THREE.Vector3>; material: THREE.MeshStandardMaterial } {
  const path = new THREE.CurvePath<THREE.Vector3>()
  const cleanPts: THREE.Vector3[] = []
  for (const pt of points) {
    if (cleanPts.length === 0 || cleanPts[cleanPts.length - 1].distanceTo(pt) > 0.05) {
      cleanPts.push(pt.clone())
    }
  }
  if (cleanPts.length < 2) {
    const p0 = points[0]?.clone() ?? new THREE.Vector3()
    const p1 = p0.clone().add(new THREE.Vector3(0, 0.2, 0))
    path.add(new THREE.LineCurve3(p0, p1))
  } else if (cleanPts.length === 2) {
    path.add(new THREE.LineCurve3(cleanPts[0], cleanPts[1]))
  } else {
    const cornerRadius = 0.55
    let cursor = cleanPts[0]
    for (let i = 1; i < cleanPts.length - 1; i++) {
      const prev = cleanPts[i - 1]
      const curr = cleanPts[i]
      const next = cleanPts[i + 1]
      const vIn = curr.clone().sub(prev)
      const vOut = next.clone().sub(curr)
      const lenIn = vIn.length()
      const lenOut = vOut.length()
      const r = Math.min(cornerRadius, lenIn * 0.35, lenOut * 0.35)
      const enterPt = curr.clone().sub(vIn.normalize().multiplyScalar(r))
      const exitPt = curr.clone().add(vOut.normalize().multiplyScalar(r))
      if (cursor.distanceTo(enterPt) > 0.02) {
        path.add(new THREE.LineCurve3(cursor, enterPt))
      }
      path.add(new THREE.QuadraticBezierCurve3(enterPt, curr, exitPt))
      cursor = exitPt
    }
    const last = cleanPts[cleanPts.length - 1]
    if (cursor.distanceTo(last) > 0.02) {
      path.add(new THREE.LineCurve3(cursor, last))
    }
  }

  const segCount = Math.max(16, Math.min(48, cleanPts.length * 10))
  const geo = reg.trackGeo(new THREE.TubeGeometry(path, segCount, radius, 8, false))
  const material = reg.trackMat(
    new THREE.MeshStandardMaterial({
      color: colorHex,
      emissive: colorHex,
      emissiveIntensity: 0.14,
      transparent: true,
      opacity,
      roughness: 0.35,
    }),
  )
  const mesh = new THREE.Mesh(geo, material)
  return { mesh, curve: path, material }
}

/**
 * Subtle architectural wire-frame bay outline framing an expanded Transformer / Vision layer.
 */
export function buildLayerBayFrame(
  reg: ResourceRegistry,
  bounds: THREE.Box3,
  label: string,
  accentHex = '#94a3b8',
): THREE.Group {
  const group = new THREE.Group()
  if (bounds.isEmpty()) return group
  const size = new THREE.Vector3()
  const center = new THREE.Vector3()
  bounds.getSize(size)
  bounds.getCenter(center)
  const pad = 1.2
  const boxGeo = reg.trackGeo(new THREE.BoxGeometry(size.x + pad * 2, size.y + pad * 2, size.z + pad * 2))
  const edgesGeo = reg.trackGeo(new THREE.EdgesGeometry(boxGeo))
  const lineMat = reg.trackMat(
    new THREE.LineBasicMaterial({
      color: accentHex,
      transparent: true,
      opacity: 0.32,
    }),
  )
  const frame = new THREE.LineSegments(edgesGeo, lineMat)
  frame.position.copy(center)
  group.add(frame)

  const badge = createCalliperLabelSprite(reg, label, '#64748b')
  if (badge) {
    badge.scale.set(2.8, 0.62, 1)
    badge.position.set(center.x - (size.x + pad * 2) * 0.5 + 1.8, center.y + (size.y + pad * 2) * 0.5 + 0.45, center.z)
    group.add(badge)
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
      emissiveIntensity: 0.16,
      transparent: true,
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
  const Hq = isVisionNode ? (spec.vision?.attention?.num_heads ?? 16) : (spec.attention?.num_heads ?? 16)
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

function createCalliperLabelSprite(
  reg: ResourceRegistry,
  text: string,
  accentHex: string,
): THREE.Sprite | null {
  const canvas = makeCanvas(384, 72)
  if (!canvas) return null
  const ctx = canvas.getContext('2d')
  if (!ctx) return null

  ctx.clearRect(0, 0, 384, 72)
  ctx.fillStyle = 'rgba(255, 255, 255, 0.94)'
  ctx.strokeStyle = accentHex
  ctx.lineWidth = 3
  ctx.beginPath()
  ctx.roundRect(8, 8, 368, 56, 10)
  ctx.fill()
  ctx.stroke()

  ctx.fillStyle = '#0f172a'
  ctx.font = 'bold 26px ui-monospace, SFMono-Regular, Menlo, monospace'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  const clipped = text.length > 22 ? `${text.slice(0, 20)}..` : text
  ctx.fillText(clipped, 192, 37)

  const tex = reg.trackTex(new THREE.CanvasTexture(canvas))
  tex.colorSpace = THREE.SRGBColorSpace
  const mat = reg.trackMat(new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false }))
  const sprite = new THREE.Sprite(mat)
  sprite.scale.set(3.2, 0.62, 1)
  sprite.renderOrder = 10
  return sprite
}

/**
 * 15. 3D World-Space Dimension Calliper Rulers + Tick End-Caps along X, Y, Z
 */
export function buildDimensionCallipersGroup(
  reg: ResourceRegistry,
  dims: { width: number; height: number; depth: number },
  labels: { x?: string; y?: string; z?: string },
  accentHex = '#0284c7',
): THREE.Group {
  const group = new THREE.Group()
  const lineMat = reg.trackMat(
    new THREE.LineBasicMaterial({
      color: accentHex,
      transparent: true,
      opacity: 0.92,
    }),
  )

  const addRuler = (
    a: THREE.Vector3,
    b: THREE.Vector3,
    tickDir: THREE.Vector3,
    label: string | undefined,
    labelOffset: THREE.Vector3,
  ) => {
    const tickHalf = tickDir.clone().multiplyScalar(0.22)
    const pts = [
      a,
      b,
      a.clone().sub(tickHalf),
      a.clone().add(tickHalf),
      b.clone().sub(tickHalf),
      b.clone().add(tickHalf),
    ]
    const geo = reg.trackGeo(new THREE.BufferGeometry().setFromPoints(pts))
    const lines = new THREE.LineSegments(geo, lineMat)
    group.add(lines)

    if (label) {
      const sprite = createCalliperLabelSprite(reg, label, accentHex)
      if (sprite) {
        sprite.position.copy(a).add(b).multiplyScalar(0.5).add(labelOffset)
        group.add(sprite)
      }
    }
  }

  const hw = dims.width * 0.5
  const hh = dims.height * 0.5
  const hd = dims.depth * 0.5
  const pad = 0.52
  let placed = 0

  if (labels.x && placed < 2) {
    addRuler(
      new THREE.Vector3(-hw, -hh - pad, hd + pad * 0.45),
      new THREE.Vector3(hw, -hh - pad, hd + pad * 0.45),
      new THREE.Vector3(0, 1, 0),
      labels.x,
      new THREE.Vector3(0, -0.38, 0.12),
    )
    placed += 1
  }
  if (labels.z && placed < 2) {
    addRuler(
      new THREE.Vector3(hw + pad, -hh - pad * 0.35, -hd),
      new THREE.Vector3(hw + pad, -hh - pad * 0.35, hd),
      new THREE.Vector3(0, 1, 0),
      labels.z,
      new THREE.Vector3(1.55, -0.18, 0),
    )
    placed += 1
  }
  if (labels.y && placed === 0) {
    addRuler(
      new THREE.Vector3(-hw - pad, -hh, hd + pad * 0.45),
      new THREE.Vector3(-hw - pad, hh, hd + pad * 0.45),
      new THREE.Vector3(1, 0, 0),
      labels.y,
      new THREE.Vector3(-1.55, 0, 0.12),
    )
  }

  group.visible = false
  return group
}
