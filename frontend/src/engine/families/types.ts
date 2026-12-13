import type { ModelComponent } from '../../graph/types'
import type { ArchSpec, EncoderDecoderSpec, FusionSpec, ModelModality, ProjectorSpec, VisionSpec } from '../spec'

export interface FamilyPatternRule {
  re: RegExp
  component: ModelComponent
  module: string
  category: string
  submodule: string
  visionStage?: 'local' | 'global'
}

export interface TextFamilyOverrides {
  hidden?: number
  layers?: number
  heads?: number
  headDimKeys?: string[]
  intermediateSize?: number
  intermediateKeys?: string[]
  slidingWindowKeys?: string[]
  ropeThetaKeys?: string[]
  defaultRopeTheta?: number
  activation?: string
  isGatedMlp?: boolean
  attentionBiasDefault?: boolean
  oProjBiasDefault?: boolean
  qkvFusedDefault?: boolean
  mlpBiasDefault?: boolean
  normTypeDefault?: 'layernorm' | 'rmsnorm'
  normTypeOverride?: 'layernorm' | 'rmsnorm'
  normMode?: ArchSpec['norm_mode']
  qkNorm?: boolean
  qkNormPerHead?: boolean
  parallelBlock?: boolean
  parallelNorms?: 1 | 2
  positional?: ArchSpec['positional']
  slidingPattern?: string | null
  layerTypes?: string[] | null
  ropeLayers?: boolean[] | null
  delta?: ArchSpec['delta']
  encoderDecoder?: EncoderDecoderSpec | null
  encoderHeadType?: ArchSpec['encoder_head_type']
  extraAttnSublayers?: number
  diffNote?: string | null
}

export interface VisionFamilyContext {
  vmt: string
  outerArch: string
  vcfg: Record<string, any>
  outerCfg: Record<string, any>
  isStandalone: boolean
}

export interface VisionFamilyOverrides {
  hidden?: number
  layers?: number
  heads?: number
  intermediateSize?: number
  patchSize?: number
  imageSize?: number | [number, number] | null
  temporalPatchSize?: number | null
  hasClsToken?: boolean
  numRegisterTokens?: number
  positional?: VisionSpec['positional']
  activation?: string
  mlpType?: 'mlp' | 'swiglu'
  normType?: 'layernorm' | 'rmsnorm'
  layerscale?: boolean
  qkvFused?: boolean
  attentionMode?: VisionSpec['attention']['attention_mode']
  preNorm?: boolean
  postNorm?: boolean
  attentionBiasDefault?: boolean
  headType?: VisionSpec['head_type']
  stages?: VisionSpec['stages']
  diffNote?: string | null
}

export interface ProjectorFamilyContext {
  mt: string
  vmt: string
  rawCfg: Record<string, any>
  vcfg: Record<string, any>
  vision: VisionSpec
  textSpec: ArchSpec
  estimateParams: (spec: ProjectorSpec, visHidden: number) => number
}

export interface ArchFamilyPlugin {
  id: string
  modelTypes: readonly string[]
  architectures?: readonly string[]
  defaultModality?: ModelModality
  matchesText?: (mt: string, outerMt: string, outerArch: string, cfg: Record<string, any>) => boolean
  applyTextOverrides?: (ctx: {
    mt: string
    outerMt: string
    outerArch: string
    modality: ModelModality
    cfg: Record<string, any>
    layers: number | null
  }) => TextFamilyOverrides | null
  matchesVision?: (vmt: string, outerArch: string, vcfg: Record<string, any>) => boolean
  applyVisionOverrides?: (ctx: VisionFamilyContext) => VisionFamilyOverrides | null
  buildProjector?: (ctx: ProjectorFamilyContext) => ProjectorSpec | null
  buildFusion?: (rawCfg: Record<string, any>, textRaw: Record<string, any>) => FusionSpec | null
  tensorRules?: FamilyPatternRule[]
}
