/**
 * Modular Level-1 Domain Family 3D geometry profiles and motif builders for all 18 domain families.
 * Upgrades composable 3D Tensor Atlas blocks from uniform rectangles into domain-authentic 3D motifs
 * (e.g., RVQ depth codebooks, 3D frame cubes, orthogonal triplanes, 2D residue pairformer grids,
 * spectral Fourier slabs, tree split hierarchies, action chunking horizons, and dual-tower bridges).
 */
import type { ArchSpec } from '../../../../engine/spec'
import type { ConcreteTopologyNode, DomainFamilyId } from '../../../../engine/domains/types'
import { AtlasBuilder, type AtlasBlock, type AtlasRole, type FlowPair, seqLen } from '../core'

export interface DomainAtlasGeometry {
  w: number
  h: number
  d: number
  cells: [number, number, number]
  role?: AtlasRole
  dimY?: string
  accentColor: string
}

export interface DomainFamilyMotifResult {
  extraBlockIds: string[]
  extraFocusIds: string[]
  extraPairs: FlowPair[]
}

const DOMAIN_ACCENT: Record<DomainFamilyId, string> = {
  text: '#2563eb',
  vision: '#7c3aed',
  video: '#6337b3',
  audio: '#0f766e',
  multimodal: '#be3b77',
  spatial_3d: '#0284c7',
  time_series: '#0891b2',
  graph: '#059669',
  tabular: '#d97706',
  recommendation: '#db2777',
  science_physics: '#4f46e5',
  bio_omics: '#0d9488',
  robotics_control: '#ea580c',
  world_models: '#7e22ce',
  geospatial: '#15803d',
  medical: '#dc2626',
  biosignal: '#e11d48',
  classical_ml: '#64748b',
}

export function accentColorForDomain(family: DomainFamilyId): string {
  return DOMAIN_ACCENT[family] ?? '#0f766e'
}

export function domainAwareNodeGeometry(
  family: DomainFamilyId,
  node: ConcreteTopologyNode,
  spec: ArchSpec,
  seqCols: number,
  nodeIndex: number,
  totalNodes: number
): DomainAtlasGeometry {
  const hidden = Math.max(64, spec.hidden_size || 512)
  const repeat = Math.max(1, node.repeatCount || 1)
  const accentColor = accentColorForDomain(family)

  switch (family) {
    case 'vision': {
      // Hierarchical spatial pyramid width tapering in early/mid stages, deeper Z channels
      const progress = totalNodes > 1 ? nodeIndex / (totalNodes - 1) : 0.5
      const widthScale = node.opKind === 'conv' ? 1.15 - 0.35 * progress : 1
      return {
        w: Math.max(12, seqLen(seqCols) * widthScale),
        h: node.opKind === 'conv' ? 9.6 : 7.8,
        d: node.opKind === 'conv' || node.opKind === 'renderer' ? 3.8 : 2.5,
        cells: [seqCols, Math.min(256, hidden), node.opKind === 'conv' ? 4 : 1],
        dimY: `${family} · spatial`,
        accentColor,
      }
    }
    case 'video':
    case 'world_models':
      return {
        w: seqLen(seqCols),
        h: repeat > 1 ? 10.2 : 8.2,
        d: 4.4,
        cells: [seqCols, Math.min(256, hidden), 4],
        dimY: `${family} · [T, H, W]`,
        accentColor,
      }
    case 'spatial_3d':
      return {
        w: seqLen(seqCols) * 0.95,
        h: 9.2,
        d: 5.2,
        cells: [seqCols, Math.min(192, hidden), 4],
        dimY: '3D Field / Triplane',
        accentColor,
      }
    case 'audio':
      return {
        w: seqLen(seqCols),
        h: node.opKind === 'renderer' || node.opKind === 'sampler' ? 8.6 : 7.4,
        d: node.opKind === 'sampler' ? 3.6 : 2.6,
        cells: [seqCols, node.opKind === 'conv' ? 80 : Math.min(256, hidden), node.opKind === 'sampler' ? 3 : 1],
        dimY: 'Mel / RVQ Wave',
        accentColor,
      }
    case 'bio_omics':
      return {
        w: seqLen(seqCols),
        h: /pair|triangle|fold|structure/i.test(`${node.label} ${node.badge}`) ? 10.8 : 8.0,
        d: 3.2,
        cells: [seqCols, seqCols, 2],
        dimY: '1D Seq / 2D Pair',
        accentColor,
      }
    case 'science_physics':
    case 'geospatial':
      return {
        w: seqLen(seqCols) * 1.05,
        h: 8.6,
        d: 3.4,
        cells: [seqCols, Math.min(256, hidden), 3],
        dimY: family === 'geospatial' ? 'Multi-Band Earth' : 'Spectral / Mesh PDE',
        accentColor,
      }
    case 'medical':
    case 'biosignal':
      return {
        w: seqLen(seqCols),
        h: 8.4,
        d: family === 'medical' ? 4.2 : 2.8,
        cells: [seqCols, Math.min(256, hidden), family === 'medical' ? 4 : 2],
        dimY: family === 'medical' ? '3D Anisotropic Slice' : 'Multi-Lead Signal',
        accentColor,
      }
    case 'robotics_control':
      return {
        w: seqLen(seqCols) * 1.05,
        h: node.opKind === 'head' || /action|chunk|flow/i.test(node.label) ? 9.0 : 7.6,
        d: 2.8,
        cells: [seqCols, Math.min(256, hidden), 2],
        dimY: 'Obs -> Action Horizon',
        accentColor,
      }
    case 'tabular':
    case 'classical_ml':
      return {
        w: Math.max(15, seqLen(seqCols) * 0.9),
        h: 7.4,
        d: 2.4,
        cells: [Math.max(4, Math.min(24, seqCols + 4)), 64, 1],
        dimY: family === 'classical_ml' ? 'Split / Kernel' : 'Row-Col Features',
        accentColor,
      }
    case 'graph':
      return {
        w: seqLen(seqCols) * 0.92,
        h: 8.2,
        d: 3.0,
        cells: [seqCols, Math.min(192, hidden), 2],
        dimY: 'Node-Edge Message',
        accentColor,
      }
    case 'recommendation':
      return {
        w: seqLen(seqCols) * 0.95,
        h: 7.8,
        d: 2.5,
        cells: [seqCols, Math.min(192, hidden), 1],
        dimY: 'User/Item Tower',
        accentColor,
      }
    case 'time_series':
      return {
        w: seqLen(seqCols) * 1.05,
        h: 7.6,
        d: 2.6,
        cells: [seqCols, Math.min(192, hidden), 2],
        dimY: 'Temporal Patch / Quantile',
        accentColor,
      }
    case 'multimodal':
      return {
        w: seqLen(seqCols),
        h: node.opKind === 'projector' || node.opKind === 'cross_attention' ? 8.8 : 7.8,
        d: node.opKind === 'projector' ? 3.2 : 2.6,
        cells: [seqCols, Math.min(256, hidden), 1],
        dimY: node.opKind === 'projector' ? 'Cross-Modal Bridge' : 'Multimodal Stream',
        accentColor,
      }
    default:
      return {
        w: node.opKind === 'head' ? seqLen(seqCols) : seqLen(seqCols),
        h: node.opKind === 'moe' ? 9.2 : node.opKind === 'attention' ? 8.4 : 7.4,
        d: node.opKind === 'moe' ? 3.2 : 2.4,
        cells: [seqCols, node.opKind === 'head' ? Math.min(512, spec.vocab_size ?? 1000) : Math.min(256, hidden), 1],
        dimY: 'Text / Sequence',
        accentColor,
      }
  }
}

/**
 * Adds specialized secondary 3D tensor blocks per domain family (attached to `stageId` & flows)
 * so every family displays unmistakable architectural geometry instead of identical boxes.
 */
export function appendDomainFamilyMotifs(opts: {
  b: AtlasBuilder
  family: DomainFamilyId
  subfamilyId: string
  node: ConcreteTopologyNode
  mainBlk: AtlasBlock
  opBlk: AtlasBlock
  stageId: string
  xc: number
  y: number
  nodeIndex: number
  totalNodes: number
}): DomainFamilyMotifResult {
  const { b, family, subfamilyId, node, mainBlk, opBlk, stageId, xc, y, nodeIndex, totalNodes } = opts
  const extraBlockIds: string[] = []
  const extraFocusIds: string[] = []
  const extraPairs: FlowPair[] = []
  const accent = accentColorForDomain(family)

  const addSatellite = (suffix: string, label: string, desc: string, role: AtlasRole, dxOff: number, dyOff: number, dzOff: number, w: number, h: number, d: number, cells: [number, number, number]) => {
    const sat = b.mk({
      id: `${node.id}__motif_${suffix}`,
      name: label,
      desc,
      role,
      xc: xc + dxOff,
      top: y + dyOff,
      z: mainBlk.z + dzOff,
      w,
      h,
      d,
      cells,
      shape: node.shapeStr,
      dimX: label,
      dimY: family,
      tokenAxis: 'x',
      stream: family === 'vision' || family === 'video' ? 'vision' : family === 'multimodal' ? 'proj' : 'text',
      label,
      labelSize: 0.64,
    })
    extraBlockIds.push(sat.id)
    extraFocusIds.push(sat.id)
    extraPairs.push({ dst: sat.id, a: mainBlk.id, b: opBlk.id })
    b.arrow(`arr_${sat.id}`, [mainBlk.x, mainBlk.y], [sat.x, sat.y], accent, [stageId], 0.75, mainBlk.z + 0.3)
    return sat
  }

  // Only emit key structural motifs where most meaningful so scenes stay uncluttered and fast
  const isMidStage = nodeIndex === Math.floor(totalNodes / 2)
  const isHeadStage = nodeIndex === totalNodes - 1

  if ((family === 'spatial_3d' && (isMidStage || node.opKind === 'renderer')) || subfamilyId.includes('triplane')) {
    // Orthogonal XY / XZ / YZ triplane basis sheets
    addSatellite('tri_xy', 'Triplane XY', 'Spatial X-Y planar feature sheet', 'vision', -mainBlk.dx * 0.72, 1.5, -2.8, 7.5, 5.2, 0.5, [16, 16, 1])
    addSatellite('tri_xz', 'Triplane XZ', 'Orthogonal X-Z depth plane', 'adapter', -mainBlk.dx * 0.72, -4.6, -5.2, 7.5, 2.2, 5.2, [16, 1, 16])
  } else if ((family === 'video' || family === 'world_models') && (node.opKind === 'attention' || node.opKind === 'sampler' || isMidStage)) {
    // Temporal frame cube slices & closed-loop action feedback
    addSatellite('frame_t1', 'Frame t+1', 'Next spatiotemporal frame latent slice', 'vision', -mainBlk.dx * 0.75, 0.5, -3.5, 7.2, 5.0, 1.1, [8, 8, 2])
    if (family === 'world_models') {
      addSatellite('action_rollout', 'Action z_{t+1}', 'Closed-loop action-conditioned latent transition', 'adapter', -mainBlk.dx * 0.75, -5.8, -1.5, 8.0, 3.2, 1.4, [4, 16, 1])
    }
  } else if (family === 'audio' && (node.opKind === 'sampler' || node.opKind === 'renderer' || isMidStage)) {
    // Stacked RVQ codebook levels along Z
    addSatellite('rvq_q1', 'RVQ L1..K', 'Multi-codebook residual vector quantizer stack', 'adapter', -mainBlk.dx * 0.74, 0, -2.6, 8.2, 3.8, 2.2, [8, 32, 3])
  } else if (family === 'bio_omics' && (isMidStage || /pair|fold|structure/i.test(`${node.label} ${subfamilyId}`))) {
    // 2D Residue-Pairwise distance/pairformer matrix
    addSatellite('pairformer', '2D Pair Matrix', 'Square [L, L, D_pair] residue-residue triangle update', 'agg', -mainBlk.dx * 0.76, 0.5, -1.4, 8.6, 6.8, 1.0, [12, 12, 1])
  } else if (family === 'science_physics' && isMidStage) {
    // Spectral FFT mode slab + inverse FFT bridge
    addSatellite('fft_modes', 'FFT Modes k_x,k_y', 'Truncated low-frequency Fourier spectral convolution', 'agg', -mainBlk.dx * 0.76, 0.5, -1.6, 8.4, 5.6, 1.4, [12, 12, 1])
  } else if (family === 'geospatial' && (nodeIndex === 0 || isMidStage)) {
    // Spectral band planes
    addSatellite('bands', 'Spectral Bands', 'Multispectral optical/SAR wavelength stack', 'vision', -mainBlk.dx * 0.76, 0.2, -2.0, 8.2, 5.2, 2.4, [6, 16, 4])
  } else if (family === 'graph' && isMidStage) {
    // 1-hop & 2-hop neighbor aggregation spokes
    addSatellite('nbr_l', 'Neighbor h_u', '1-hop neighborhood message aggregation', 'act', -mainBlk.dx * 0.78, 1.0, -1.5, 6.8, 3.8, 1.2, [6, 16, 1])
    addSatellite('nbr_r', 'Edge e_{uv}', 'Pairwise edge feature update', 'agg', -mainBlk.dx * 0.78, -4.0, -2.5, 6.8, 3.8, 1.2, [6, 16, 1])
  } else if ((family === 'classical_ml' || family === 'tabular') && isMidStage) {
    // Left / Right tree split branches
    addSatellite('leaf_l', 'Split <= tau', 'Axis-aligned feature threshold left branch', 'act', -mainBlk.dx * 0.78, -0.5, -1.2, 6.6, 3.4, 1.0, [4, 8, 1])
    addSatellite('leaf_r', 'Split > tau', 'Axis-aligned feature threshold right branch', 'agg', -mainBlk.dx * 0.78, -5.0, -1.2, 6.6, 3.4, 1.0, [4, 8, 1])
  } else if (family === 'robotics_control' && isHeadStage) {
    // Action Chunking Horizon (H steps)
    addSatellite('horizon', 'Chunk H=50', 'Continuous multi-step motor trajectory horizon', 'adapter', -mainBlk.dx * 0.76, 0, -1.2, 10.2, 3.8, 1.5, [16, 7, 1])
  } else if (family === 'time_series' && isHeadStage) {
    // Quantile forecast fan
    addSatellite('quantiles', 'q10 / q50 / q90', 'Probabilistic forecast distribution quantiles', 'agg', -mainBlk.dx * 0.76, 0, -1.4, 9.2, 4.4, 1.4, [12, 9, 1])
  } else if (family === 'recommendation' && (isMidStage || isHeadStage)) {
    // Candidate ANN dot-product bridge
    addSatellite('ann_score', 'Dot(u, v)', 'Sublinear top-K MIPS candidate similarity', 'adapter', -mainBlk.dx * 0.76, 0, -1.2, 7.6, 4.2, 1.2, [8, 16, 1])
  } else if (family === 'medical' && nodeIndex === 0) {
    // Anisotropic axial slice stack
    addSatellite('ct_slices', 'Axial Slices D', 'Volumetric CT/MRI slice progression', 'vision', -mainBlk.dx * 0.76, 0, -2.6, 8.0, 5.4, 2.2, [8, 8, 4])
  } else if (family === 'biosignal' && nodeIndex === 0) {
    // Multi-lead EEG/ECG array
    addSatellite('leads', 'Multi-Lead Bank', 'Spatially mapped physiological channels (12-64ch)', 'act', -mainBlk.dx * 0.76, 0, -1.4, 8.6, 4.2, 1.2, [12, 8, 1])
  } else if (family === 'text' && (node.opKind === 'moe' || node.opKind === 'ssm')) {
    // MoE router fan or SSM state recurrent strip
    addSatellite(
      node.opKind === 'moe' ? 'router' : 'ssm_state',
      node.opKind === 'moe' ? 'Top-K Router' : 'State h_t',
      node.opKind === 'moe' ? 'Sparse expert gating distribution' : 'Fixed-size recurrent SSM hidden state',
      node.opKind === 'moe' ? 'adapter' : 'act',
      -mainBlk.dx * 0.74,
      0,
      -1.2,
      7.6,
      4.0,
      1.2,
      [8, 16, 1]
    )
  } else if (family === 'multimodal' && (node.opKind === 'projector' || node.opKind === 'cross_attention')) {
    addSatellite('align', 'Modality Align', 'Shared latent embedding space projection', 'adapter', -mainBlk.dx * 0.74, 0, -1.4, 8.2, 4.0, 1.2, [8, 32, 1])
  }

  return { extraBlockIds, extraFocusIds, extraPairs }
}
