import type {
  ArchFamilyPlugin,
  FamilyPatternRule,
  ProjectorFamilyContext,
  TextFamilyOverrides,
  VisionFamilyContext,
  VisionFamilyOverrides,
} from './types'
import type { ArchSpec, FusionSpec, ModelModality, ProjectorSpec } from '../spec'

const FAMILIES: ArchFamilyPlugin[] = []

export function registerArchFamily(family: ArchFamilyPlugin): void {
  const existing = FAMILIES.findIndex(f => f.id === family.id)
  if (existing >= 0) {
    FAMILIES[existing] = family
  } else {
    FAMILIES.push(family)
  }
}

export function getRegisteredFamilies(): readonly ArchFamilyPlugin[] {
  return FAMILIES
}

export function resolveTextFamilyOverrides(ctx: {
  mt: string
  outerMt: string
  outerArch: string
  modality: ModelModality
  cfg: Record<string, any>
  layers: number | null
}): TextFamilyOverrides {
  const merged: TextFamilyOverrides = {}
  for (const fam of FAMILIES) {
    const matched = fam.matchesText
      ? fam.matchesText(ctx.mt, ctx.outerMt, ctx.outerArch, ctx.cfg)
      : fam.modelTypes.includes(ctx.mt) ||
        fam.modelTypes.includes(ctx.outerMt) ||
        Boolean(fam.architectures?.includes(ctx.outerArch))
    if (!matched || !fam.applyTextOverrides) continue
    const ov = fam.applyTextOverrides(ctx)
    if (ov) Object.assign(merged, ov)
  }
  return merged
}

export function resolveVisionFamilyOverrides(ctx: VisionFamilyContext): VisionFamilyOverrides {
  const merged: VisionFamilyOverrides = {}
  for (const fam of FAMILIES) {
    const matched = fam.matchesVision
      ? fam.matchesVision(ctx.vmt, ctx.outerArch, ctx.vcfg)
      : fam.modelTypes.includes(ctx.vmt) || Boolean(fam.architectures?.includes(ctx.outerArch))
    if (!matched || !fam.applyVisionOverrides) continue
    const ov = fam.applyVisionOverrides(ctx)
    if (ov) Object.assign(merged, ov)
  }
  return merged
}

export function resolveProjectorByFamily(ctx: ProjectorFamilyContext): ProjectorSpec | null {
  for (const fam of FAMILIES) {
    if (!fam.buildProjector) continue
    const proj = fam.buildProjector(ctx)
    if (proj) return proj
  }
  return null
}

export function resolveFusionByFamily(rawCfg: Record<string, any>, textRaw: Record<string, any>): FusionSpec | null {
  for (const fam of FAMILIES) {
    if (!fam.buildFusion) continue
    const fusion = fam.buildFusion(rawCfg, textRaw)
    if (fusion) return fusion
  }
  return null
}

export function getRegisteredFamilyTensorRules(): FamilyPatternRule[] {
  const out: FamilyPatternRule[] = []
  for (const fam of FAMILIES) {
    if (fam.tensorRules?.length) {
      out.push(...fam.tensorRules)
    }
  }
  return out
}

export function mergeArchSpecField<K extends keyof ArchSpec>(base: ArchSpec, key: K, val: ArchSpec[K]): void {
  base[key] = val
}
