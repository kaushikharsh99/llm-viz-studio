import { ACT_COLOR, AGG_COLOR, GAP_X, GAP_Y, WEIGHT_COLOR, featLen, fmtNum, type AtlasBlock } from '../core'
import type { FfnResult, LayerCtx } from './context'

/** Mixture of Experts: router, expert scores, the routed experts (idle ones ghosted), shared experts. */
export function buildMoeFfn(ctx: LayerCtx, ln2: AtlasBlock, top: number): FfnResult {
  const { b, WT, T, H, sk, stream, p, fH, lnL, lnC, tokenDim, chanDim, layer, cfg } = ctx
  const y2 = top
  const mlpR = ctx.lnL - GAP_X
  const mlpStages = [sk('ffn_or_moe')]
  let mlpOut: AtlasBlock
  let downTop: number
  const moeCfg = cfg.moe!
  const E = moeCfg.E
  const fE = featLen(E)
  const router = b.mk({
    id: `${p}router`,
    name: 'Router W_r',
    desc: `Scores all ${E} experts for each token. Only the top ${moeCfg.k} are used.`,
    role: 'weight',
    right: mlpR,
    w: Math.max(4, fE),
    top: y2,
    h: fH,
    cells: [E, H, 1],
    shape: `[${E}, ${fmtNum(H)}]`,
    dimX: `E = ${E}`,
    dimY: chanDim,
    stream,
    layer,
  })
  const logitsTop = y2 - fH - GAP_Y
  const logits = b.mk({
    id: `${p}router_logits`,
    name: 'Expert scores',
    desc: `Router softmax over ${E} experts for each token; the ${moeCfg.k} highest win.`,
    role: 'agg',
    right: mlpR,
    w: Math.max(4, fE),
    top: logitsTop,
    h: WT,
    cells: [E, T, 1],
    shape: `[${E}, ${T}]`,
    dimX: `E = ${E}`,
    dimY: tokenDim,
    tokenAxis: 'y',
    stream,
    layer,
  })
  b.flow(sk('moe_router'), 'matmul', [{ dst: logits.id, a: ln2.id, b: router.id }])
  b.arrow(`${p}a_ln2_rt`, [lnC, ln2.y - fH / 2 - 0.2], [router.x + router.dx / 2 + 0.4, logitsTop - WT / 2], ACT_COLOR, [sk('moe_router')], 0.9)
  b.arrow(`${p}a_wr_scores`, [router.x, y2 - fH - 0.2], [logits.x, logitsTop + 0.4], WEIGHT_COLOR, [sk('moe_router')], 0.9)

  const active = new Set<number>((moeCfg.routing?.activeExperts ?? []).slice(0, moeCfg.k))
  if (active.size === 0) for (let i = 0; i < moeCfg.k; i++) active.add(i)
  const shown: number[] = [...active].sort((a, c) => a - c)
  for (let e = 0; shown.length < Math.min(E, 6) && e < E; e++) if (!active.has(e)) shown.push(e)
  shown.sort((a, c) => a - c)
  const fIm = featLen(moeCfg.I)
  const expTop = y2
  const expR = router.x - router.dx / 2 - GAP_X
  const expertIds: string[] = []
  let firstActiveExp: AtlasBlock | null = null
  shown.forEach((e, i) => {
    const ox = -i * 2.2
    const oz = -i * 3.4
    const on = active.has(e)
    const ex = b.mk({
      id: `${p}expert${e}`,
      name: `Expert ${e}${on ? ' (active)' : ''}`,
      desc: on
        ? `Expert ${e} was selected by the router for this token; it is a full ${cfg.gated ? 'gated ' : ''}MLP of width ${fmtNum(moeCfg.I)}.`
        : `Expert ${e} is idle for this token (not in the top ${moeCfg.k}). Its weights still exist but are skipped.`,
      role: 'weight',
      right: expR + ox,
      w: fIm,
      top: expTop,
      h: fH,
      z: oz,
      cells: [moeCfg.I, H, cfg.gated ? 3 : 2],
      shape: `[${fmtNum(moeCfg.I)}, ${fmtNum(H)}] x ${cfg.gated ? 3 : 2}`,
      dimX: `I = ${fmtNum(moeCfg.I)}`,
      dimY: chanDim,
      stream,
      layer,
      ghost: !on,
    })
    if (on && !firstActiveExp) firstActiveExp = ex
    expertIds.push(ex.id)
  })
  if (firstActiveExp) {
    const fe: AtlasBlock = firstActiveExp
    b.arrow(`${p}a_scores_exp`, [logits.x - logits.dx / 2 - 0.2, logits.y], [fe.x + fe.dx / 2 + 0.4, fe.y], AGG_COLOR, [sk('moe_experts')], 0.9)
  }
  let sharedBlk: AtlasBlock | null = null
  if (moeCfg.shared > 0) {
    const shI = moeCfg.sharedI || moeCfg.I
    const fShI = featLen(shI)
    const shTop = logitsTop - WT - GAP_Y
    const sh = b.mk({
      id: `${p}shared_expert`,
      name: `Shared expert${moeCfg.shared > 1 ? `s x${moeCfg.shared}` : ''}`,
      desc: `Always-on dense expert (I=${fmtNum(shI)}) that every token passes through alongside the top-${moeCfg.k} routed experts.`,
      role: 'weight',
      right: mlpR,
      w: fShI,
      top: shTop,
      h: fH * 0.72,
      cells: [shI, H, cfg.gated ? 3 : 2],
      shape: `[${fmtNum(shI)}, ${fmtNum(H)}] x ${cfg.gated ? 3 : 2}`,
      dimX: `I_sh = ${fmtNum(shI)}`,
      dimY: chanDim,
      stream,
      layer,
    })
    sharedBlk = sh
    expertIds.push(sh.id)
    b.text({
      id: `${p}shared_lbl`,
      text: moeCfg.shared > 1 ? `Shared experts x${moeCfg.shared}` : 'Shared expert (always on)',
      x: sh.x - sh.dx / 2,
      y: sh.y - sh.dy / 2 - 1.3,
      z: 0.5,
      size: 1.15,
      weight: 650,
      color: '#1e293b',
      stages: [...mlpStages, sk('moe_experts')],
    })
  }
  if (E > shown.length) {
    b.text({
      id: `${p}more_exp`,
      text: `${E - shown.length} more experts idle (not drawn)`,
      x: expR - fIm,
      y: expTop + 1.6,
      z: 0.4,
      size: 0.95,
      weight: 600,
      color: '#64748b',
      stages: mlpStages,
    })
  }
  downTop = Math.min(logits.y - logits.dy / 2, ...expertIds.map(id => {
    const bb = b.blockById.get(id)!
    return bb.y - bb.dy / 2
  })) - GAP_Y
  mlpOut = b.mk({
    id: `${p}mlp_out`,
    name: 'MoE output',
    desc: `Gate-weighted sum of the selected top-${moeCfg.k} experts${moeCfg.shared > 0 ? ' plus shared expert output' : ''} for each token.`,
    role: 'act',
    xc: lnC,
    w: WT,
    top: downTop,
    h: fH,
    cells: [T, H, 1],
    shape: `[${T}, ${fmtNum(H)}]`,
    dimX: tokenDim,
    dimY: chanDim,
    tokenAxis: 'x',
    stream,
    layer,
  })
  if (firstActiveExp) {
    const fe: AtlasBlock = firstActiveExp
    b.arrow(`${p}a_exp_out`, [fe.x, fe.y - fe.dy / 2 - 0.2], [lnL - 0.4, downTop - fH / 2], WEIGHT_COLOR, [sk('moe_experts')])
  }
  if (sharedBlk) {
    b.arrow(`${p}a_sh_out`, [sharedBlk.x + sharedBlk.dx / 2 + 0.2, sharedBlk.y], [lnL - 0.4, downTop - fH / 2], WEIGHT_COLOR, [sk('moe_experts')], 0.9)
  }
  b.flow(sk('moe_experts'), 'map', [{ dst: mlpOut.id, a: ln2.id }], expertIds.filter(id => !b.blockById.get(id)?.ghost))
  b.flow(sk('ffn_or_moe'), 'focus', [], [router.id, logits.id, ...expertIds, mlpOut.id])
  return { out: mlpOut }
}
