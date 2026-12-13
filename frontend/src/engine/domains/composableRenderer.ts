import type { ArchSpec, ParamSource, StructuralModuleNode } from '../spec'
import type { TensorInfo, TensorRef } from '../../graph/types'
import type {
  DataflowEdge,
  DetailPreset,
  DiagramLayout,
  LayoutedNode,
  MagnifiedInset,
  SemanticNode,
  WorkspaceState,
} from '../semantic/types'
import type { ConcreteTopologyNode, PreviewMatrixKind } from './types'
import type { FlowAttentionMatrix, FlowStage, FlowStageRole } from '../semantic/flowSimulation'
import type { WalkthroughStep } from '../semantic/walkthroughSteps'
import { expandComposableNodeSteps, inferComponentKind } from './componentLibrary'

function toTensorRef(t: TensorInfo): TensorRef {
  return {
    name: t.name,
    shape: t.shape,
    dtype: t.dtype,
    numel: t.numel,
    bytes: t.bytes,
    shard: t.shard,
  }
}

function fmtShortParams(n: number | null): string | null {
  if (!n || n <= 0) return null
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`
  return String(n)
}

function makeLayoutedNode(
  node: SemanticNode,
  cx: number,
  y: number,
  w: number,
  h: number,
  isExpanded = false,
  children?: LayoutedNode[]
): LayoutedNode {
  const { children: _c, ...rest } = node
  return {
    ...rest,
    x: cx - w / 2,
    y,
    width: w,
    height: h,
    isExpanded,
    children,
    cx,
    topY: y,
    bottomY: y + h,
    leftX: cx - w / 2,
    rightX: cx + w / 2,
  }
}

function mapOpKindToSemanticKind(opKind: ConcreteTopologyNode['opKind']): SemanticNode['kind'] {
  switch (opKind) {
    case 'attention':
      return 'attention'
    case 'cross_attention':
      return 'cross_attention'
    case 'moe':
      return 'moe'
    case 'projector':
      return 'projector'
    default:
      return 'structural_component'
  }
}

function buildModuleChildNodes(
  node: ConcreteTopologyNode,
  matchedTensors: TensorInfo[]
): SemanticNode[] {
  const children: SemanticNode[] = node.subModules.map((subName, idx) => {
    const matched = matchedTensors[idx]
    const subId = `${node.id}__mod_${idx}`
    const tRefs = matched ? [toTensorRef(matched)] : undefined
    return {
      id: subId,
      kind: 'structural_module',
      label: subName,
      sublabel: matched?.shape ? `[${matched.shape.join(' x ')}]` : idx === 0 ? node.shapeStr : undefined,
      badge: node.opKind.toUpperCase(),
      shape_str: matched?.shape ? `[${matched.shape.join(' x ')}]` : node.shapeStr,
      dtype: matched?.dtype ?? null,
      params: matched?.numel ?? null,
      verified_params: matched?.numel ?? null,
      param_source: (matched?.numel ? 'safetensors' : 'unknown') as ParamSource,
      tensors: tRefs,
      is_expandable: false,
      default_detail_level: 2,
      description: node.summary,
      details: {
        formula: node.formula,
        opKind: node.opKind,
      },
    }
  })

  if (matchedTensors.length > node.subModules.length) {
    for (const extra of matchedTensors.slice(node.subModules.length, node.subModules.length + 5)) {
      const leaf = extra.name.split('.').pop() || extra.name
      children.push({
        id: `${node.id}__tensor_${leaf.replace(/[^A-Za-z0-9_]/g, '_')}`,
        kind: 'structural_module',
        label: leaf,
        sublabel: extra.dtype ?? undefined,
        shape_str: extra.shape ? `[${extra.shape.join(' x ')}]` : null,
        dtype: extra.dtype,
        params: extra.numel,
        verified_params: extra.numel,
        param_source: extra.numel ? 'safetensors' : 'unknown',
        tensors: [toTensorRef(extra)],
        is_expandable: false,
        default_detail_level: 3,
      })
    }
  }

  return children
}

export function buildComposableSemanticTree(spec: ArchSpec, tensors: TensorInfo[] = []): SemanticNode {
  const ir = spec.subfamilyGraph!
  const children: SemanticNode[] = ir.nodes.map((node, idx) => {
    const matched = node.tensorPatterns.length
      ? tensors.filter(t => node.tensorPatterns.some(pat => new RegExp(pat, 'i').test(t.name)))
      : []

    let verifiedParams: number | null = node.verifiedParams
    if (verifiedParams == null && matched.length > 0) {
      let total = 0
      let ok = false
      for (const t of matched) {
        if (t.category !== 'quant_scale' && t.numel != null && t.is_verified_shape !== false) {
          total += t.numel
          ok = true
        }
      }
      if (ok) verifiedParams = total
    }

    const pText = fmtShortParams(verifiedParams)
    const subParts = [
      node.repeatCount > 1 ? `${node.repeatCount}x blocks` : null,
      node.shapeStr,
      pText ? `${pText} verified` : null,
    ].filter(Boolean)

    const childNodes = buildModuleChildNodes(node, matched)
    const semKind = node.repeatCount > 1 ? 'structural_repeat' : mapOpKindToSemanticKind(node.opKind)

    return {
      id: node.id,
      kind: semKind,
      label: node.label,
      sublabel: subParts.join(' · '),
      badge: node.badge,
      shape_str: node.shapeStr,
      params: verifiedParams ?? node.params,
      verified_params: verifiedParams,
      param_source: verifiedParams != null ? 'safetensors' : node.paramSource,
      tensors: matched.slice(0, 12).map(toTensorRef),
      children: childNodes,
      is_expandable: childNodes.length > 0,
      default_detail_level: idx === 0 || idx === ir.nodes.length - 1 ? 1 : 2,
      description: `${node.summary} Formula: ${node.formula}`,
      evidence: matched.length > 0 ? `${matched.length} verified SafeTensors matched` : 'Derived from family/subfamily config schema',
      details: {
        domainFamily: ir.domainFamily,
        subfamilyId: ir.subfamilyId,
        opKind: node.opKind,
        column: node.column,
        repeatCount: node.repeatCount,
        formula: node.formula,
        previewKind: node.previewKind,
      },
    }
  })

  return {
    id: 'model_root',
    kind: 'model',
    label: spec.name,
    badge: ir.subfamilyTitle,
    is_causal: false,
    is_expandable: true,
    default_detail_level: 1,
    children,
    details: {
      domainFamily: ir.domainFamily,
      domainLabel: ir.domainLabel,
      subfamilyId: ir.subfamilyId,
      subfamilyTitle: ir.subfamilyTitle,
      total_params: spec.total_params,
      verified_params: spec.verified_params,
      composableEdges: ir.edges,
    },
  }
}

function findNodeRecursive(root: SemanticNode, targetId: string): SemanticNode | null {
  if (root.id === targetId) return root
  for (const ch of root.children ?? []) {
    const found = findNodeRecursive(ch, targetId)
    if (found) return found
  }
  return null
}

function computeComposableFocusLayout(
  focusNode: SemanticNode,
  spec: ArchSpec
): DiagramLayout {
  const allNodes = new Map<string, LayoutedNode>()
  const cx = 450
  const children = focusNode.children ?? []
  const layoutedChildren: LayoutedNode[] = []
  let y = 148

  for (const ch of children) {
    const ln = makeLayoutedNode(ch, cx, y, 520, 56, false)
    layoutedChildren.push(ln)
    allNodes.set(ln.id, ln)
    y += 56 + 26
  }

  const rootH = Math.max(120, y - 110)
  const rootL = makeLayoutedNode(focusNode, cx, 110, 620, rootH, true, layoutedChildren)
  allNodes.set(rootL.id, rootL)

  const internalEdges: DataflowEdge[] = []
  for (let i = 1; i < layoutedChildren.length; i++) {
    const prev = layoutedChildren[i - 1]
    const cur = layoutedChildren[i]
    internalEdges.push({
      fromId: prev.id,
      toId: cur.id,
      fromX: prev.cx,
      fromY: prev.bottomY,
      toX: cur.cx,
      toY: cur.topY - 2,
    })
  }

  return {
    width: 920,
    height: Math.max(580, y + 90),
    viewBox: `0 0 920 ${Math.max(580, y + 90)}`,
    modality: spec.modality,
    rootNodes: [rootL],
    allNodes,
    residualRails: [],
    internalEdges,
    callouts: [],
  }
}

export function computeComposableDiagramLayout(
  root: SemanticNode,
  spec: ArchSpec,
  state: WorkspaceState
): DiagramLayout {
  if (state.focusedNodeId) {
    const hit = findNodeRecursive(root, state.focusedNodeId)
    if (hit) return computeComposableFocusLayout(hit, spec)
  }

  const ir = spec.subfamilyGraph!
  const nodes = root.children ?? []
  const allNodes = new Map<string, LayoutedNode>()
  const rootNodes: LayoutedNode[] = []
  const spineEdges: DataflowEdge[] = []
  const magnifiedInsets: MagnifiedInset[] = []
  const callouts: DiagramLayout['callouts'] = []

  const hasBranches = nodes.some(n => n.details?.column === 'left' || n.details?.column === 'right')
  const baseCx = hasBranches ? 480 : 450

  // Group into bottom-to-top rows (left/right side-by-side when both appear sequentially)
  type RowGroup = { items: SemanticNode[]; isDual: boolean }
  const rows: RowGroup[] = []
  let i = 0
  while (i < nodes.length) {
    const cur = nodes[i]
    const next = nodes[i + 1]
    if (
      cur.details?.column === 'left' &&
      next &&
      next.details?.column === 'right'
    ) {
      rows.push({ items: [cur, next], isDual: true })
      i += 2
    } else {
      rows.push({ items: [cur], isDual: false })
      i += 1
    }
  }

  // Render bottom-to-top: top row is final stage (head/output)
  const reversedRows = [...rows].reverse()
  const boxH = 66
  const rowGap = 54
  let y = 175
  const detailed = state.preset >= 2
  const insetW = 490
  const maxContentRight = hasBranches ? baseCx + 360 : baseCx + 260
  const insetX = maxContentRight + 110
  let nextInsetY = 138

  for (const row of reversedRows) {
    if (row.isDual && row.items.length === 2) {
      const [leftN, rightN] = row.items
      const w = 310
      const lx = baseCx - 180
      const rx = baseCx + 180
      const lExpanded =
        !state.collapsedIds.has(leftN.id) &&
        (state.expandedIds.has(leftN.id) || (detailed && (leftN.children?.length ?? 0) > 0))
      const rExpanded =
        !state.collapsedIds.has(rightN.id) &&
        (state.expandedIds.has(rightN.id) || (detailed && (rightN.children?.length ?? 0) > 0))

      const ln = makeLayoutedNode(leftN, lx, y, w, boxH, lExpanded)
      const rn = makeLayoutedNode(rightN, rx, y, w, boxH, rExpanded)
      rootNodes.push(ln, rn)
      allNodes.set(ln.id, ln)
      allNodes.set(rn.id, rn)
    } else {
      const node = row.items[0]
      const col = node.details?.column
      const cx = col === 'left' ? baseCx - 160 : col === 'right' ? baseCx + 160 : baseCx
      const w = node.kind === 'structural_repeat' ? 490 : 430
      const isExpanded =
        !state.collapsedIds.has(node.id) &&
        (state.expandedIds.has(node.id) || (detailed && (node.children?.length ?? 0) > 0))
      const ln = makeLayoutedNode(node, cx, y, w, boxH, isExpanded)
      rootNodes.push(ln)
      allNodes.set(ln.id, ln)

      if (isExpanded && node.children && node.children.length > 0) {
        const subChildren: LayoutedNode[] = []
        const subEdges: DataflowEdge[] = []
        const maxShow = state.preset === 3 ? 10 : 6
        const shown = node.children.slice(0, maxShow)
        let iy = nextInsetY + 46
        for (const ch of shown) {
          const chL = makeLayoutedNode(ch, insetX + insetW / 2, iy, insetW - 44, 46, false)
          subChildren.push(chL)
          allNodes.set(chL.id, chL)
          if (subChildren.length > 1) {
            const prev = subChildren[subChildren.length - 2]
            subEdges.push({
              fromId: prev.id,
              toId: chL.id,
              fromX: prev.cx,
              fromY: prev.bottomY,
              toX: chL.cx,
              toY: chL.topY - 2,
            })
          }
          iy += 58
        }
        const insetH = Math.max(110, iy - nextInsetY + 12)
        const insetKind: MagnifiedInset['kind'] =
          node.kind === 'cross_attention'
            ? 'cross_attention'
            : node.kind === 'moe'
              ? 'moe'
              : node.kind === 'projector'
                ? 'projector'
                : node.kind === 'attention'
                  ? 'attention'
                  : 'ffn'
        magnifiedInsets.push({
          id: `inset_${node.id}`,
          kind: insetKind,
          sourceNodeId: node.id,
          title: `${node.label}${typeof node.details?.repeatCount === 'number' && node.details.repeatCount > 1 ? ` (${node.details.repeatCount}x)` : ''}`,
          x: insetX,
          y: nextInsetY,
          width: insetW,
          height: insetH,
          sourceX: ln.rightX,
          sourceTopY: ln.topY,
          sourceBottomY: ln.bottomY,
          children: subChildren,
          edges: subEdges,
        })
        nextInsetY += insetH + 28
      }
    }
    y += boxH + rowGap
  }

  // Connect bottom-to-top DAG edges in forward execution direction; route skip connections via side lane
  const rowIndexById = new Map<string, number>()
  reversedRows.forEach((row, rIdx) => {
    for (const item of row.items) rowIndexById.set(item.id, rIdx)
  })
  let skipGutter = 0
  for (const e of ir.edges) {
    const src = allNodes.get(e.from)
    const dst = allNodes.get(e.to)
    if (!src || !dst) continue
    const srcRow = rowIndexById.get(src.id) ?? 0
    const dstRow = rowIndexById.get(dst.id) ?? 0
    const isSkipJump = Math.abs(srcRow - dstRow) > 1
    if (isSkipJump) {
      skipGutter++
      spineEdges.push({
        fromId: src.id,
        toId: dst.id,
        fromX: src.leftX - 2,
        fromY: src.y + src.height / 2,
        toX: dst.leftX - 3,
        toY: dst.y + dst.height / 2,
        label: e.label ? `skip:${e.label}` : 'skip',
        style: 'dashed',
      })
    } else {
      spineEdges.push({
        fromId: src.id,
        toId: dst.id,
        fromX: src.cx,
        fromY: src.topY,
        toX: dst.cx,
        toY: dst.bottomY + 3,
        label: e.label,
        style: e.dashed ? 'dashed' : 'solid',
      })
    }
  }

  // Helpful margin callouts (Domain Family + I/O summary)
  const topAnchor = rootNodes[0]
  const botAnchor = rootNodes[rootNodes.length - 1]
  if (topAnchor) {
    callouts.push({
      x: 24,
      y: topAnchor.y + 18,
      lines: [
        [['Domain: ', ''], [ir.domainLabel, 'accent']],
        [['Subfamily: ', ''], [ir.subfamilyId, 'accent']],
      ],
      targetX: topAnchor.leftX - 4,
      targetY: topAnchor.y + 32,
    })
  }
  if (botAnchor) {
    callouts.push({
      x: 24,
      y: botAnchor.y + 20,
      lines: [
        [['Input: ', ''], [ir.inputLabel, 'accent']],
        [['Output: ', ''], [ir.outputLabel, 'accent']],
      ],
      targetX: botAnchor.leftX - 4,
      targetY: botAnchor.y + 32,
    })
  }

  const insetRight = magnifiedInsets.length > 0 ? insetX + insetW + 60 : maxContentRight + 160
  const totalWidth = Math.max(940, insetRight)
  const totalHeight = Math.max(640, y + 80, nextInsetY + 60)

  return {
    width: totalWidth,
    height: totalHeight,
    viewBox: `0 0 ${totalWidth} ${totalHeight}`,
    modality: spec.modality,
    rootNodes,
    allNodes,
    residualRails: [],
    spineEdges,
    magnifiedInsets,
    callouts,
  }
}

function buildPreviewMatrixForKind(kind: PreviewMatrixKind): FlowAttentionMatrix {
  const size = 6
  const labels = Array.from({ length: size }, (_, i) => `s${i}`)
  const mask: FlowAttentionMatrix['mask'] =
    kind === 'causal'
      ? 'causal'
      : kind === 'sliding_window'
        ? 'sliding_window'
        : kind === 'windowed_vision'
          ? 'windowed'
          : kind === 'prefix_bidirectional'
            ? 'prefix_bidirectional'
            : kind === 'cross_attention'
              ? 'cross_attention'
              : 'bidirectional'

  const weights = Array.from({ length: size }, (_, r) =>
    Array.from({ length: size }, (_, c) => {
      if (mask === 'causal' && c > r) return 0
      if (mask === 'sliding_window' && (c > r || r - c > 2)) return 0
      if (mask === 'windowed' && Math.floor(r / 3) !== Math.floor(c / 3)) return 0
      const dist = Math.abs(r - c)
      return Number(Math.max(0.05, 0.9 - dist * 0.16).toFixed(3))
    })
  )

  return {
    size,
    mask,
    weights,
    rowLabels: labels,
    colLabels: labels.map((_, i) => (kind === 'cross_attention' ? `e${i}` : `s${i}`)),
  }
}

function roleForOp(opKind: ConcreteTopologyNode['opKind']): FlowStageRole {
  switch (opKind) {
    case 'io':
      return 'input'
    case 'embed':
      return 'tokenizer'
    case 'conv':
    case 'renderer':
      return 'vision'
    case 'projector':
    case 'moe':
    case 'sampler':
      return 'adapter'
    case 'head':
      return 'output'
    case 'pool':
    case 'memory':
      return 'aggregate'
    default:
      return 'activation'
  }
}

export function collectStructuralTensors(spec: ArchSpec, explicitTensors: TensorInfo[] = []): TensorRef[] {
  if (explicitTensors.length > 0) return explicitTensors.map(toTensorRef)
  if (!spec.structural?.root) return []
  const out: TensorRef[] = []
  const seen = new Set<string>()
  const walk = (n: StructuralModuleNode) => {
    for (const t of n.tensors ?? []) {
      if (!seen.has(t.name)) {
        seen.add(t.name)
        out.push(t)
      }
    }
    for (const c of n.children ?? []) walk(c)
  }
  walk(spec.structural.root)
  return out
}

export function buildComposableFlowTimeline(spec: ArchSpec, preset: DetailPreset = 3): FlowStage[] {
  const ir = spec.subfamilyGraph!
  const stages: FlowStage[] = []

  for (let i = 0; i < ir.nodes.length; i++) {
    const node = ir.nodes[i]
    const prevEdges = ir.edges.filter(e => e.to === node.id).map(e => e.from)
    const nextEdges = ir.edges.filter(e => e.from === node.id).map(e => e.to)
    const fallbackPrev = prevEdges.length ? prevEdges : (i > 0 ? [ir.nodes[i - 1].id] : [])
    const fallbackNext = nextEdges.length ? nextEdges : (i < ir.nodes.length - 1 ? [ir.nodes[i + 1].id] : [])
    const expanded = expandComposableNodeSteps(node, ir, spec, { prevIds: fallbackPrev, nextIds: fallbackNext }, i, ir.nodes.length)

    if (preset === 1) {
      const first = expanded[0]
      const kind = inferComponentKind(node, ir)
      stages.push({
        id: `flow_${node.id}`,
        title: node.label,
        subtitle: `${node.badge} · ${node.summary}`,
        formula: node.formula,
        role: roleForOp(node.opKind),
        animationKind: first?.animationKind ?? 'norm',
        targetNodeIds: [node.id],
        edgeFlowFromIds: fallbackPrev,
        edgeFlowToIds: fallbackNext,
        tensorShape: node.shapeStr,
        attentionMatrix:
          node.opKind === 'attention' || node.opKind === 'cross_attention' || node.opKind === 'graph_mp'
            ? buildPreviewMatrixForKind(node.previewKind)
            : undefined,
        minPreset: 1,
        dwell: node.repeatCount > 1 ? Math.min(4, 1 + node.repeatCount * 0.12) : 1.3,
        layerRange: node.repeatCount > 1 ? [0, node.repeatCount - 1] : undefined,
        richMeta: {
          chapter: `${ir.domainLabel} · Stage ${i + 1}/${ir.nodes.length}`,
          headline: node.label,
          body: [node.summary, first?.richMeta.body[1] ?? `Tensor shape ${node.shapeStr} feeding downstream stages.`],
          legend: first?.richMeta.legend ?? [{ role: 'weight', text: `${node.badge} weights and parameters.` }],
          analogy: first?.richMeta.analogy,
          visualKind: first?.richMeta.visualKind,
          componentKind: kind,
          repeatCount: node.repeatCount,
          tensorPatterns: node.tensorPatterns,
          flopsEstimate: first?.richMeta.flopsEstimate ?? null,
        },
      })
      continue
    }

    expanded.forEach((step, sIdx) => {
      const targetModId = sIdx < node.subModules.length ? `${node.id}__mod_${sIdx}` : null
      const prevStepId = sIdx === 0 ? fallbackPrev : [expanded[sIdx - 1].id]
      const nextStepId = sIdx === expanded.length - 1 ? fallbackNext : [expanded[sIdx + 1].id]
      stages.push({
        id: step.id,
        title: step.title,
        subtitle: step.subtitle,
        formula: step.formula,
        role: step.role,
        animationKind: step.animationKind,
        targetNodeIds: targetModId ? [node.id, targetModId] : [node.id],
        edgeFlowFromIds: prevStepId,
        edgeFlowToIds: nextStepId,
        tensorShape: step.tensorShape,
        attentionMatrix:
          step.animationKind === 'softmax'
            ? buildPreviewMatrixForKind(step.previewKind ?? node.previewKind)
            : undefined,
        minPreset: 2,
        dwell: step.dwell,
        layerRange: step.layerRange,
        richMeta: step.richMeta,
      })
    })
  }

  return stages
}

export function buildComposableWalkthroughSteps(spec: ArchSpec, explicitTensors: TensorInfo[] = []): WalkthroughStep[] {
  const ir = spec.subfamilyGraph!
  const tensors = collectStructuralTensors(spec, explicitTensors)
  const steps: WalkthroughStep[] = []
  let prevShape = ir.inputLabel

  for (let i = 0; i < ir.nodes.length; i++) {
    const node = ir.nodes[i]
    const prevEdges = ir.edges.filter(e => e.to === node.id).map(e => e.from)
    const nextEdges = ir.edges.filter(e => e.from === node.id).map(e => e.to)
    const expanded = expandComposableNodeSteps(node, ir, spec, { prevIds: prevEdges, nextIds: nextEdges }, i, ir.nodes.length)

    for (const step of expanded) {
      const pats = step.richMeta.tensorPatterns ?? node.tensorPatterns
      const matched = pats.length
        ? tensors.filter(t => pats.some(pat => {
            try { return new RegExp(pat, 'i').test(t.name) } catch { return t.name.toLowerCase().includes(pat.toLowerCase()) }
          }))
        : []
      const matrix = buildPreviewMatrixForKind(step.previewKind ?? node.previewKind)
      steps.push({
        id: step.id,
        phase: step.richMeta.chapter,
        title: step.title,
        nodeId: node.id,
        component:
          node.opKind === 'io'
            ? 'io'
            : node.opKind === 'conv' || node.opKind === 'renderer'
              ? 'vision'
              : node.opKind === 'projector'
                ? 'projector'
                : node.opKind === 'head'
                  ? 'head'
                  : 'text',
        summary: step.richMeta.body.join(' '),
        formula: step.formula,
        inputShape: prevShape,
        outputShape: step.tensorShape,
        pills: [
          { label: node.badge, role: 'dim' },
          { label: ir.subfamilyId, role: 'aggregate' },
          ...node.subModules.slice(0, 2).map(m => ({ label: m, role: 'weights' as const })),
        ],
        tensors: matched.slice(0, 8).map(t => ({
          name: t.name,
          shape: t.shape,
          dtype: t.dtype,
          numel: t.numel,
          verified: Boolean(t.shape),
        })),
        flopsPerToken: step.richMeta.flopsEstimate ?? null,
        kvCacheBytesPerToken: null,
        maskMode: node.opKind === 'attention' ? 'bidirectional' : undefined,
        previewMatrix: {
          name: `${step.title} Slice`,
          values: matrix.weights,
          rowLabels: matrix.rowLabels,
          columnLabels: matrix.colLabels,
          formula: step.formula,
        },
      })
      prevShape = step.tensorShape
    }
  }

  return steps
}
