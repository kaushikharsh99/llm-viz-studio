import * as THREE from 'three'
import type { ArchSpec } from '../../../engine/spec'
import type { ConcreteTopologyNode } from '../../../engine/domains/types'
import {
  AtlasBuilder,
  GAP_Y,
  type AtlasBlock,
  type AtlasLayout,
  type AtlasOptions,
  type AtlasRole,
  type AtlasSection,
} from './core'

function roleForNode(opKind: ConcreteTopologyNode['opKind']): AtlasRole {
  switch (opKind) {
    case 'io':
      return 'io'
    case 'embed':
      return 'act'
    case 'conv':
    case 'renderer':
      return 'vision'
    case 'projector':
    case 'moe':
    case 'sampler':
      return 'adapter'
    case 'memory':
    case 'ssm':
    case 'rnn':
      return 'act'
    case 'pool':
    case 'mlp':
      return 'agg'
    default:
      return 'weight'
  }
}

function dimsForNode(node: ConcreteTopologyNode, spec: ArchSpec): { w: number; h: number; d: number; cells: [number, number, number] } {
  const hidden = Math.max(64, spec.hidden_size || 512)
  const repeat = Math.max(1, node.repeatCount || 1)
  if (node.opKind === 'conv' || node.opKind === 'renderer') {
    return { w: 28, h: 10, d: 4.5, cells: [hidden, 64, 3] }
  }
  if (node.opKind === 'attention' || node.opKind === 'cross_attention' || node.opKind === 'graph_mp' || node.opKind === 'spectral') {
    return { w: 32, h: repeat > 1 ? 11 : 8, d: repeat > 1 ? 3.8 : 2.6, cells: [hidden, hidden, Math.min(32, repeat)] }
  }
  if (node.opKind === 'head') {
    return { w: 26, h: 7.5, d: 2.2, cells: [hidden, Math.min(2048, spec.vocab_size ?? 1000), 1] }
  }
  return { w: 28, h: 7, d: 2.4, cells: [hidden, 128, 1] }
}

function xForColumn(col: ConcreteTopologyNode['column'], hasBranches: boolean): number {
  if (!hasBranches) return 0
  if (col === 'left') return -24
  if (col === 'right') return 24
  return 0
}

export function buildComposableAtlas(spec: ArchSpec, opts: AtlasOptions): AtlasLayout {
  const ir = spec.subfamilyGraph!
  const b = new AtlasBuilder()
  const detailed = opts.preset >= 2
  const hasBranches = ir.nodes.some(n => n.column === 'left' || n.column === 'right')
  const anchors = new Map<string, AtlasBlock>()
  const heroIds: string[] = []

  // Lay out top-down or bottom-up along vertical spine matching Atlas convention (input top -> output bottom or vice versa)
  let y = 0
  let i = 0
  while (i < ir.nodes.length) {
    const cur = ir.nodes[i]
    const next = ir.nodes[i + 1]
    const pair: ConcreteTopologyNode[] =
      cur.column === 'left' && next && next.column === 'right' ? [cur, next] : [cur]

    let maxRowDrop = 0
    for (const node of pair) {
      const stageId = `flow_${node.id}`
      const dims = dimsForNode(node, spec)
      const xc = xForColumn(node.column, hasBranches)
      const blkIds: string[] = []

      const mainBlk = b.mk({
        id: node.id,
        name: node.label,
        desc: `${node.summary} Formula: ${node.formula}`,
        role: roleForNode(node.opKind),
        xc,
        top: y,
        w: dims.w,
        h: dims.h,
        d: dims.d,
        cells: dims.cells,
        shape: node.shapeStr,
        dimX: node.dimSummary,
        dimY: ir.domainLabel,
        stream: node.opKind === 'conv' ? 'vision' : 'text',
        meta: node.badge,
        label: node.label,
      })
      anchors.set(node.id, mainBlk)
      blkIds.push(mainBlk.id)
      heroIds.push(mainBlk.id)

      const flowKind =
        node.opKind === 'io'
          ? 'lookup'
          : node.opKind === 'attention' || node.opKind === 'cross_attention'
            ? 'attn'
            : node.repeatCount > 1
              ? 'cascade'
              : 'map'

      b.flow(stageId, flowKind, [{ dst: mainBlk.id, a: mainBlk.id }], [mainBlk.id])

      let localDrop = dims.h
      if (detailed && node.subModules.length > 0) {
        const subLimit = opts.preset === 3 ? node.subModules.length : Math.min(3, node.subModules.length)
        let subY = y - dims.h - 2.4
        let prevSub: AtlasBlock = mainBlk
        for (let mIdx = 0; mIdx < subLimit; mIdx++) {
          const modName = node.subModules[mIdx]
          const modId = `${node.id}__mod_${mIdx}`
          const modBlk = b.mk({
            id: modId,
            name: modName,
            desc: `${node.label} · ${modName}`,
            role: mIdx % 2 === 0 ? 'agg' : roleForNode(node.opKind),
            xc: xc + 34,
            top: subY,
            w: 22,
            h: 4.5,
            d: 1.8,
            cells: [dims.cells[0], 64, 1],
            shape: node.shapeStr,
            dimX: modName,
            dimY: node.badge,
            stream: 'text',
            label: modName,
            labelSize: 0.72,
          })
          b.arrow(
            `arr_${modId}`,
            [prevSub.x + prevSub.dx / 2, prevSub.y],
            [modBlk.x - modBlk.dx / 2, modBlk.y],
            '#64748b',
            [stageId, `flow_${node.id}_mod_${mIdx}`],
            0.8
          )
          b.flow(`flow_${node.id}_mod_${mIdx}`, 'matmul', [{ dst: modBlk.id, a: prevSub.id }], [modBlk.id])
          blkIds.push(modBlk.id)
          prevSub = modBlk
          subY -= 6.5
        }
        localDrop = Math.max(localDrop, subLimit * 6.5)
      }

      const secColor = roleForNode(node.opKind) === 'vision' ? '#6337b3' : roleForNode(node.opKind) === 'adapter' ? '#a22e66' : '#0f766e'
      b.section(stageId, node.label, `${node.badge} · ${node.shapeStr}`, blkIds, secColor)
      maxRowDrop = Math.max(maxRowDrop, localDrop)
    }

    y -= maxRowDrop + GAP_Y * 2.1
    i += pair.length
  }

  for (const e of ir.edges) {
    const src = anchors.get(e.from)
    const dst = anchors.get(e.to)
    if (!src || !dst) continue
    b.arrow(
      `edge_${e.from}_${e.to}`,
      [src.x, src.y - src.dy / 2 - 0.3],
      [dst.x, dst.y + dst.dy / 2 + 0.3],
      e.dashed ? '#94a3b8' : '#1e293b',
      [`flow_${e.to}`],
      1.1
    )
  }

  for (const [stage, f] of b.flows) {
    for (const id of f.focus) {
      const blk = b.blockById.get(id)
      if (blk && !blk.stages.includes(stage)) blk.stages.push(stage)
    }
  }

  const bounds = new THREE.Box3()
  for (const blk of b.blocks) {
    bounds.expandByPoint(new THREE.Vector3(blk.x - blk.dx / 2, blk.y - blk.dy / 2, blk.z - blk.dz / 2))
    bounds.expandByPoint(new THREE.Vector3(blk.x + blk.dx / 2, blk.y + blk.dy / 2, blk.z + blk.dz / 2))
  }
  for (const t of b.texts) {
    bounds.expandByPoint(new THREE.Vector3(t.x + t.text.length * t.size * 0.42, t.y, t.z))
  }

  const sections: AtlasSection[] = []
  for (const def of b.sectionDefs) {
    let top = -Infinity
    let bottom = Infinity
    let maxX = -Infinity
    for (const id of def.ids) {
      const blk = b.blockById.get(id)
      if (!blk) continue
      top = Math.max(top, blk.y + blk.dy / 2)
      bottom = Math.min(bottom, blk.y - blk.dy / 2)
      maxX = Math.max(maxX, blk.x + blk.dx / 2)
    }
    if (!Number.isFinite(top) || !Number.isFinite(maxX)) continue
    sections.push({
      blockIds: def.ids,
      id: def.id,
      title: def.title,
      subtitle: def.subtitle,
      x: maxX + 24,
      top,
      bottom,
      z: 0,
      color: def.color,
    })
  }

  return {
    columnLabels: [],
    columnTokenIds: [],
    sections,
    blocks: b.blocks,
    blockById: b.blockById,
    flows: b.flows,
    arrows: b.arrows,
    texts: b.texts,
    streams: b.streams,
    bounds,
    heroIds: heroIds.filter(id => b.blockById.has(id)),
  }
}
