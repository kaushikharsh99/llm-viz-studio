/**
 * Unified entry point for Tier-3 per-architecture custom code modules across all 18 Domain Families.
 */
import type { DomainFamilyId } from '../../domains/types'
import { resolveAudioCustomizer } from './audioCustomizers'
import { resolveMultimodalCustomizer } from './multimodalCustomizers'
import { resolveSpecializedCustomizer } from './specializedCustomizers'
import { resolveTextCustomizer } from './textCustomizers'
import type { CustomArchitectureSpec } from './types'
import { resolveVideoAnd3dCustomizer } from './videoAnd3dCustomizers'
import { resolveVisionCustomizer } from './visionCustomizers'

export type { CustomArchitectureSpec, CustomStageDelta } from './types'

export function getCustomArchitectureSpec(opts: {
  archKey: string
  family: DomainFamilyId
  subfamilyId: string
}): CustomArchitectureSpec {
  const { archKey, family, subfamilyId } = opts

  if (family === 'text') {
    return (
      resolveTextCustomizer(archKey, subfamilyId) ??
      resolveSpecializedCustomizer(archKey, 'text', subfamilyId)
    )
  }
  if (family === 'multimodal') {
    return (
      resolveMultimodalCustomizer(archKey, subfamilyId) ??
      resolveSpecializedCustomizer(archKey, 'multimodal', subfamilyId)
    )
  }
  if (family === 'vision') {
    return (
      resolveVisionCustomizer(archKey, subfamilyId) ??
      resolveSpecializedCustomizer(archKey, 'vision', subfamilyId)
    )
  }
  if (family === 'audio') {
    return (
      resolveAudioCustomizer(archKey, subfamilyId) ??
      resolveSpecializedCustomizer(archKey, 'audio', subfamilyId)
    )
  }
  if (family === 'video' || family === 'world_models' || family === 'spatial_3d') {
    return (
      resolveVideoAnd3dCustomizer(archKey, family, subfamilyId) ??
      resolveSpecializedCustomizer(archKey, family, subfamilyId)
    )
  }
  return resolveSpecializedCustomizer(archKey, family, subfamilyId)
}
