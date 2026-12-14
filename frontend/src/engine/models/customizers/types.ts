/**
 * Modular Per-Architecture Customizer types.
 * Allows each unique model architecture (keyed by model_type, Diffusers _class_name, or repo alias)
 * to inject bespoke 2D annotations, 3D Atlas labels/accents, and Watch Live Explanation insights
 * without duplicating shared Family/Subfamily scaffolding.
 */
import type { DomainFamilyId } from '../../domains/types'

export interface CustomStageDelta {
  label?: string
  badge?: string
  formula?: string
  summary?: string
  callout?: string
}

export interface CustomArchitectureSpec {
  archKey: string
  displayName: string
  family: DomainFamilyId
  paperOrFamily: string
  architectureSummary: string
  distinctiveMechanisms: string[]
  accentColor?: string
  stageDeltas?: Record<string, CustomStageDelta>
  liveExplanationFocus?: string
  isCustomCurated: boolean
}
