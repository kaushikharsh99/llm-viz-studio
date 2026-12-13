/**
 * Converts a SafeTensors StructuralSpec into a 2D SemanticNode tree and non-overlapping DiagramLayout
 * for Overview (Preset 1), Modules (Preset 2), and Deep (Preset 3).
 */
import type { ArchSpec, StructuralModuleNode } from '../spec'
import type {
  DataflowEdge,
  DiagramLayout,
  LayoutedNode,
  MagnifiedInset,
  SemanticNode,
  WorkspaceState,
} from '../semantic/types'

function fmtP(n: number): string {
  if (!n) return '0'
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`
  return String(n)
}

function opBadge(node: StructuralModuleNode): string | undefined {
  if (node.repeatCount && node.repeatCount > 1) return `${node.repeatCount}x`
  switch (node.opKind) {
    case 'conv3d':
      return 'CONV3D'
    case 'conv2d':
      return 'CONV2D'
    case 'conv1d':
      return 'CONV1D'
    case 'linear':
      return 'LINEAR'
    case 'embedding':
      return 'EMBED'
    case 'norm':
      return 'NORM'
    case 'attention':
      return 'ATTN'
    case 'mlp':
      return 'MLP'
    case 'moe':
      return 'MOE'
    default:
      return undefined
  }
}

function toSemanticNode(m: StructuralModuleNode, depth: number): SemanticNode {
  const kind =
    m.repeatCount && m.repeatCount > 1
      ? 'structural_repeat'
      : depth <= 1
        ? 'structural_component'
        : 'structural_module'

  const subParts = [
    m.repeatCount && m.repeatCount > 1 ? `${m.repeatCount} × identical blocks` : null,
    m.shapeSummary,
    m.dtype,
    m.params > 0 ? `${fmtP(m.params)} params` : null,
    m.children.length > 0 ? `${m.tensorCount} tensor${m.tensorCount === 1 ? '' : 's'}` : null,
  ].filter(Boolean)

  const children: SemanticNode[] = m.children.map(c => toSemanticNode(c, depth + 1))

  // At leaf or mixed container, attach tensor children for Deep inspection & search
  if (children.length === 0 && m.tensors.length > 0) {
    for (const t of m.tensors.slice(0, 8)) {
      const leaf = t.name.split('.').pop() || t.name
      children.push({
        id: `${m.id}_${leaf.replace(/[^A-Za-z0-9_]/g, '_')}`,
        kind: 'structural_module',
        label: leaf,
        shape_str: t.shape ? `[${t.shape.join(', ')}]` : null,
        dtype: t.dtype,
        params: t.numel,
        verified_params: t.numel,
        param_source: 'safetensors',
        tensors: [t],
        is_expandable: false,
        default_detail_level: 3,
      })
    }
  }

  return {
    id: m.id,
    kind,
    label: m.name,
    sublabel: subParts.join(' · '),
    badge: opBadge(m),
    shape_str: m.shapeSummary ?? undefined,
    dtype: m.dtype ?? undefined,
    params: m.params,
    verified_params: m.verifiedParams,
    param_source: m.verifiedParams > 0 ? 'safetensors' : 'partial',
    tensors: m.tensors,
    children: children.length > 0 ? children : undefined,
    is_expandable: children.length > 0,
    default_detail_level: depth <= 1 ? 1 : depth === 2 ? 2 : 3,
    details: {
      opKind: m.opKind,
      path: m.path,
      repeatCount: m.repeatCount,
      repeatIndices: m.repeatIndices,
      tensorCount: m.tensorCount,
      modality: 'structural',
    },
  }
}

export function buildStructuralSemanticTree(spec: ArchSpec): SemanticNode {
  const st = spec.structural!
  const rootChildren = st.root.children.length > 0 ? st.root.children : [st.root]
  const semanticChildren = rootChildren.map(c => toSemanticNode(c, 1))

  return {
    id: 'model_root',
    kind: 'model',
    label: spec.name,
    badge: st.pipelineClass || 'Structural SafeTensors',
    is_causal: false,
    is_expandable: true,
    default_detail_level: 1,
    children: semanticChildren,
    details: {
      modality: 'structural',
      total_params: spec.total_params,
      verified_params: spec.verified_params,
      sourceKind: st.sourceKind,
      componentNames: st.componentNames,
      tensorCount: st.tensorCount,
    },
  }
}

function makeLayoutedStructural(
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

/** Unwrap trivial single-child passthrough wrappers (e.g. text_model -> encoder -> layers -> 12x) and return top items. */
function unwrapPassthrough(node: SemanticNode): SemanticNode {
  let cur = node
  while (
    cur.children &&
    cur.children.length === 1 &&
    (!cur.tensors || cur.tensors.length === 0) &&
    cur.kind !== 'structural_repeat'
  ) {
    cur = cur.children[0]
  }
  return cur
}

function collectDisplayChildren(node: SemanticNode, maxItems = 10): SemanticNode[] {
  const effective = unwrapPassthrough(node)
  const rawList = effective.children ?? []
  if (rawList.length === 0) return []
  const list = rawList.map(unwrapPassthrough)
  // Prefer direct children if few enough; otherwise take highest-parameter modules + repeat groups
  if (list.length <= maxItems) return list
  const important = list.filter(c => c.kind === 'structural_repeat' || (c.params ?? 0) > 0)
  const sorted = [...(important.length > 0 ? important : list)].sort((a, b) => (b.params ?? 0) - (a.params ?? 0))
  const topIds = new Set(sorted.slice(0, maxItems).map(x => x.id))
  return list.filter(c => topIds.has(c.id))
}

export function computeStructuralDiagramLayout(
  root: SemanticNode,
  spec: ArchSpec,
  state: WorkspaceState
): DiagramLayout {
  const allNodes = new Map<string, LayoutedNode>()
  const rootNodes: LayoutedNode[] = []
  const spineEdges: DataflowEdge[] = []
  const internalEdges: DataflowEdge[] = []
  const magnifiedInsets: MagnifiedInset[] = []
  const structuralContainers: NonNullable<DiagramLayout['structuralContainers']> = []

  const cx = 620
  const components = root.children ?? []
  let y = 148
  const maxWidth = 540
  const detailed = state.preset >= 2
  const insetX = cx + maxWidth / 2 + 120
  const insetW = 540
  let prevAnchor: LayoutedNode | null = null
  let nextInsetY = 148

  for (const comp of components) {
    const isExpanded =
      !state.collapsedIds.has(comp.id) &&
      (state.expandedIds.has(comp.id) || detailed) &&
      Boolean(comp.children?.length)

    if (!isExpanded || !comp.children?.length) {
      const h = 58
      const w = 440
      const ln = makeLayoutedStructural(comp, cx, y, w, h, false)
      rootNodes.push(ln)
      allNodes.set(ln.id, ln)
      if (prevAnchor) {
        spineEdges.push({
          fromId: prevAnchor.id,
          toId: ln.id,
          fromX: prevAnchor.cx,
          fromY: prevAnchor.bottomY,
          toX: ln.cx,
          toY: ln.topY - 3,
        })
      }
      prevAnchor = ln
      y += h + 38
      continue
    }

    const boxTop = y
    let innerY = boxTop + 44
    const displayKids = collectDisplayChildren(comp, state.preset === 3 ? 12 : 9)
    const kidLayouted: LayoutedNode[] = []

    for (const kid of displayKids) {
      const kidExpanded =
        !state.collapsedIds.has(kid.id) &&
        (state.expandedIds.has(kid.id) || (state.preset === 3 && (kid.kind === 'structural_repeat' || (kid.children?.length ?? 0) > 1)))
      const kw = 430
      const kh = 52
      const kln = makeLayoutedStructural(kid, cx, innerY, kw, kh, kidExpanded)
      kidLayouted.push(kln)
      rootNodes.push(kln)
      allNodes.set(kln.id, kln)

      if (kidLayouted.length > 1) {
        const prevKid = kidLayouted[kidLayouted.length - 2]
        spineEdges.push({
          fromId: prevKid.id,
          toId: kln.id,
          fromX: cx,
          fromY: prevKid.bottomY,
          toX: cx,
          toY: kln.topY - 3,
        })
      }

      if (kidExpanded && kid.children?.length) {
        const subItems = collectDisplayChildren(kid, 10)
        const insetChildren: LayoutedNode[] = []
        const insetEdges: DataflowEdge[] = []
        let iy = Math.max(nextInsetY, innerY - 12) + 46
        const iStart = iy - 46
        const iCx = insetX + insetW / 2
        for (const sub of subItems) {
          const sln = makeLayoutedStructural(sub, iCx, iy, insetW - 44, 48, false)
          insetChildren.push(sln)
          allNodes.set(sln.id, sln)
          if (insetChildren.length > 1) {
            const pSub = insetChildren[insetChildren.length - 2]
            insetEdges.push({
              fromId: pSub.id,
              toId: sln.id,
              fromX: iCx,
              fromY: pSub.bottomY,
              toX: iCx,
              toY: sln.topY - 3,
            })
          }
          iy += 64
        }
        const insetH = Math.max(110, iy - iStart + 8)
        magnifiedInsets.push({
          id: `${kid.id}_inset`,
          kind: 'ffn',
          title: `${kid.label}`,
          sourceNodeId: kln.id,
          sourceX: kln.rightX,
          sourceTopY: kln.topY + 4,
          sourceBottomY: kln.bottomY - 4,
          x: insetX,
          y: iStart,
          width: insetW,
          height: insetH,
          children: insetChildren,
          edges: insetEdges,
        })
        nextInsetY = iStart + insetH + 34
      }

      innerY += kh + 26
    }

    const hiddenCount = (comp.children?.length ?? 0) - displayKids.length
    const boxBot = innerY + (hiddenCount > 0 ? 18 : 6)
    structuralContainers.push({
      x: cx - maxWidth / 2,
      y: boxTop,
      w: maxWidth,
      h: boxBot - boxTop,
      label: `${comp.label}${comp.params ? ` · ${fmtP(comp.params)}` : ''}${hiddenCount > 0 ? ` (+${hiddenCount} more)` : ''}`,
      repeatCount: comp.details?.repeatCount,
    })

    if (prevAnchor && kidLayouted[0]) {
      spineEdges.push({
        fromId: prevAnchor.id,
        toId: kidLayouted[0].id,
        fromX: prevAnchor.cx,
        fromY: prevAnchor.bottomY,
        toX: cx,
        toY: boxTop - 3,
      })
    }
    prevAnchor = kidLayouted[kidLayouted.length - 1] ?? prevAnchor
    y = boxBot + 38
  }

  const hasInsets = magnifiedInsets.length > 0
  const maxInsetBot = magnifiedInsets.reduce((m, i) => Math.max(m, i.y + i.height), 0)
  const outerW = maxWidth + 80
  const outerX = cx - outerW / 2
  const totalWidth = hasInsets ? insetX + insetW + 60 : Math.max(1140, outerX + outerW + 300)
  const totalHeight = Math.max(680, y + 80, maxInsetBot + 80)

  const st = spec.structural!
  const callouts: DiagramLayout['callouts'] = []
  const calloutLeftX = outerX - 36
  if (rootNodes[0]) {
    callouts.push({
      x: calloutLeftX,
      y: 140,
      align: 'end',
      lines: [
        [[`${st.componentNames.length} `, 'accent'], [`component${st.componentNames.length === 1 ? '' : 's'}`, '']],
        [[`${fmtP(st.totalVerifiedParams)} `, 'accent'], ['verified params', '']],
        [[`${st.tensorCount.toLocaleString()} `, 'accent'], [`SafeTensor${st.tensorCount === 1 ? '' : 's'}`, '']],
      ],
      targetX: rootNodes[0].leftX - 4,
      targetY: rootNodes[0].y + 24,
    })
  }

  const topNode = rootNodes[0]
  const botNode = rootNodes[rootNodes.length - 1]
  const externalIO: DiagramLayout['externalIO'] =
    topNode && botNode
      ? {
          outputLabel: st.pipelineClass || 'Verified SafeTensors Output',
          outputSource: { cx: topNode.cx, topY: topNode.topY },
          inputLabel: `Checkpoint Inputs (${st.componentNames.join(' · ') || 'weights'})`,
          inputTargets: [{ cx: botNode.cx, bottomY: botNode.bottomY }],
        }
      : undefined

  return {
    width: totalWidth,
    height: totalHeight,
    viewBox: `0 0 ${totalWidth} ${totalHeight}`,
    modality: spec.modality,
    rootNodes,
    allNodes,
    residualRails: [],
    externalIO,
    spineEdges,
    internalEdges,
    magnifiedInsets,
    callouts,
    structuralContainers,
    outerContainer: {
      x: outerX,
      y: 106,
      w: outerW,
      h: Math.max(180, y - 94),
      label: st.pipelineClass || 'SafeTensors Structural Graph',
    },
  }
}
