/**
 * Modular 3-Tier Model Architecture Manifest Registry.
 * Maps 1,203+ Hugging Face repo IDs and 460+ unique architecture keys into their
 * Level-1 Domain Family and Level-2 Subfamily without duplicating explanations or code.
 */
import type { DomainFamilyId } from '../domains/types'
import { getCustomArchitectureSpec, type CustomArchitectureSpec } from './customizers'

import audioManifest from './families/audio.json'
import bioOmicsManifest from './families/bio_omics.json'
import biosignalManifest from './families/biosignal.json'
import classicalMlManifest from './families/classical_ml.json'
import geospatialManifest from './families/geospatial.json'
import graphManifest from './families/graph.json'
import medicalManifest from './families/medical.json'
import multimodalManifest from './families/multimodal.json'
import recommendationManifest from './families/recommendation.json'
import roboticsControlManifest from './families/robotics_control.json'
import sciencePhysicsManifest from './families/science_physics.json'
import spatial3dManifest from './families/spatial_3d.json'
import tabularManifest from './families/tabular.json'
import textManifest from './families/text.json'
import timeSeriesManifest from './families/time_series.json'
import videoManifest from './families/video.json'
import visionManifest from './families/vision.json'
import worldModelsManifest from './families/world_models.json'

export interface ModularArchEntry {
  archKey: string
  subfamilyId: string
  priority: string
  repos: string[]
}

export interface FamilyArchManifest {
  family: DomainFamilyId
  architectures: ModularArchEntry[]
}

export interface ResolvedModularArch {
  family: DomainFamilyId
  archKey: string
  subfamilyId: string
  priority: string
  siblingRepos: string[]
  matchedBy: 'repo' | 'archKey'
  customSpec: CustomArchitectureSpec
}

const MANIFESTS: FamilyArchManifest[] = [
  textManifest,
  multimodalManifest,
  visionManifest,
  audioManifest,
  videoManifest,
  spatial3dManifest,
  bioOmicsManifest,
  timeSeriesManifest,
  roboticsControlManifest,
  medicalManifest,
  sciencePhysicsManifest,
  geospatialManifest,
  worldModelsManifest,
  tabularManifest,
  biosignalManifest,
  graphManifest,
  recommendationManifest,
  classicalMlManifest,
] as FamilyArchManifest[]

const REPO_INDEX = new Map<string, ResolvedModularArch>()
const ARCH_KEY_INDEX = new Map<string, ResolvedModularArch>()
const BY_SUBFAMILY = new Map<string, ModularArchEntry[]>()

let totalReposCount = 0
let totalArchKeysCount = 0

for (const mf of MANIFESTS) {
  for (const entry of mf.architectures) {
    totalArchKeysCount += 1
    const list = BY_SUBFAMILY.get(entry.subfamilyId) ?? []
    list.push(entry)
    BY_SUBFAMILY.set(entry.subfamilyId, list)

    const resolvedKey: ResolvedModularArch = {
      family: mf.family,
      archKey: entry.archKey,
      subfamilyId: entry.subfamilyId,
      priority: entry.priority,
      siblingRepos: entry.repos,
      matchedBy: 'archKey',
      customSpec: getCustomArchitectureSpec({
        archKey: entry.archKey,
        family: mf.family,
        subfamilyId: entry.subfamilyId,
      }),
    }
    const lowKey = entry.archKey.toLowerCase()
    if (!ARCH_KEY_INDEX.has(lowKey)) {
      ARCH_KEY_INDEX.set(lowKey, resolvedKey)
    }

    for (const r of entry.repos) {
      totalReposCount += 1
      REPO_INDEX.set(r.toLowerCase(), {
        ...resolvedKey,
        matchedBy: 'repo',
      })
    }
  }
}

export function resolveModularArchitecture(opts: {
  modelId?: string
  modelType?: string | null
  pipelineClass?: string | null
}): ResolvedModularArch | null {
  const lowId = (opts.modelId ?? '').trim().toLowerCase()
  if (lowId) {
    const byRepo = REPO_INDEX.get(lowId)
    if (byRepo) return byRepo
  }
  const lowMt = (opts.modelType ?? '').trim().toLowerCase()
  if (lowMt) {
    const byMt = ARCH_KEY_INDEX.get(lowMt)
    if (byMt) return byMt
  }
  const lowCls = (opts.pipelineClass ?? '').trim().toLowerCase()
  if (lowCls) {
    const byCls = ARCH_KEY_INDEX.get(lowCls)
    if (byCls) return byCls
  }
  return null
}

export function listArchitecturesForSubfamily(subfamilyId: string): ModularArchEntry[] {
  return BY_SUBFAMILY.get(subfamilyId) ?? []
}

export function getAllModularManifests(): FamilyArchManifest[] {
  return MANIFESTS
}

export function getModularCatalogStats(): {
  familyCount: number
  architectureCount: number
  repoCount: number
  subfamiliesCovered: number
} {
  return {
    familyCount: MANIFESTS.length,
    architectureCount: totalArchKeysCount,
    repoCount: totalReposCount,
    subfamiliesCovered: BY_SUBFAMILY.size,
  }
}
