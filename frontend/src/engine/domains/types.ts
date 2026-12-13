export type DomainFamilyId =
  | 'text'
  | 'vision'
  | 'video'
  | 'audio'
  | 'multimodal'
  | 'spatial_3d'
  | 'time_series'
  | 'graph'
  | 'tabular'
  | 'recommendation'
  | 'science_physics'
  | 'bio_omics'
  | 'robotics_control'
  | 'world_models'
  | 'geospatial'
  | 'medical'
  | 'biosignal'
  | 'classical_ml'

export type InspectionMode =
  | 'semantic_full'
  | 'semantic_partial'
  | 'structural_checkpoint_tree'
  | 'metadata_only'

export type SupportStage =
  | 'semantic_full'
  | 'semantic_partial'
  | 'structural_only'
  | 'planned'

export type ClassificationConfidence =
  | 'explicit'
  | 'manifest'
  | 'config_signature'
  | 'tensor_signature'
  | 'heuristic'

export type GenerativeParadigmId =
  | 'generative.autoregressive'
  | 'generative.gan'
  | 'generative.vae'
  | 'generative.vq_latent'
  | 'generative.diffusion_score'
  | 'generative.discrete_diffusion'
  | 'generative.flow_matching'
  | 'generative.normalizing_flow'
  | 'generative.energy_based'
  | 'generative.consistency'
  | 'generative.adversarial_distillation'
  | 'generative.latent_world_model'

export type TrainingObjectiveId =
  | 'objective.causal_next_token'
  | 'objective.masked_token_prediction'
  | 'objective.span_corruption'
  | 'objective.contrastive_alignment'
  | 'objective.masked_reconstruction'
  | 'objective.joint_embedding_prediction'
  | 'objective.self_distillation'
  | 'objective.reconstruction'
  | 'objective.metric_learning'
  | 'objective.preference_optimization'
  | 'objective.reinforcement_learning'
  | 'objective.imitation_learning'
  | 'objective.physics_residual'
  | 'objective.next_event_prediction'

export type TaskHeadId =
  | 'head.sequence_classification'
  | 'head.token_classification'
  | 'head.embedding_pooling'
  | 'head.cross_encoder_score'
  | 'head.object_detection'
  | 'head.instance_segmentation'
  | 'head.semantic_segmentation'
  | 'head.keypoint_pose'
  | 'head.depth_normal'
  | 'head.ocr_document'
  | 'head.asr_ctc'
  | 'head.asr_transducer'
  | 'head.tts_acoustic'
  | 'head.vocoder'
  | 'head.forecast_point'
  | 'head.forecast_distribution'
  | 'head.anomaly_score'
  | 'head.node_classification'
  | 'head.link_prediction'
  | 'head.graph_property'
  | 'head.molecular_coordinates'
  | 'head.action_sequence'
  | 'head.reward_value'
  | 'head.survival_hazard'

export interface DomainFamilyMeta {
  id: DomainFamilyId
  label: string
  shortLabel: string
  accent: string
  defaultInput: string
  defaultOutput: string
  isOptional: boolean
  description: string
}

export interface QuantizationInfo {
  method: string
  bits?: number | null
  groupSize?: number | null
}

export interface PerLayerSchedule {
  layerTypes: string[] | null
  mlpLayerTypes: string[] | null
  headsPerLayer: number[] | null
  kvHeadsPerLayer: number[] | null
  mtpLayerTypes: string[] | null
  hasHeterogeneousSchedule: boolean
}

export interface DomainClassification {
  domainFamily: DomainFamilyId
  domainLabel: string
  subfamilyId: string
  subfamilyLabel: string
  archPluginId: string | null
  inspectionMode: InspectionMode
  supportStage: SupportStage
  confidence: ClassificationConfidence
  evidence: string[]
  generativeParadigms: GenerativeParadigmId[]
  trainingObjectives: TrainingObjectiveId[]
  taskHeads: TaskHeadId[]
  libraryName?: string | null
  quantization?: QuantizationInfo | null
  requiresTrustRemoteCode?: boolean
  isCompositeWrapper?: boolean
  collapsedSubConfigs?: string[]
  compatibilityAliases?: string[]
}

export type TopologyStageOpKind =
  | 'io'
  | 'embed'
  | 'conv'
  | 'attention'
  | 'cross_attention'
  | 'ssm'
  | 'rnn'
  | 'mlp'
  | 'moe'
  | 'graph_mp'
  | 'spectral'
  | 'latent'
  | 'sampler'
  | 'renderer'
  | 'memory'
  | 'projector'
  | 'pool'
  | 'head'

export type PreviewMatrixKind =
  | 'causal'
  | 'sliding_window'
  | 'bidirectional'
  | 'windowed_vision'
  | 'prefix_bidirectional'
  | 'cross_attention'
  | 'norm'
  | 'ffn'
  | 'embed'
  | 'head'
  | 'moe'

export interface TopologyStageTemplate {
  id: string
  label: string
  badge: string
  opKind: TopologyStageOpKind
  column?: 'left' | 'center' | 'right'
  repeatCountKey?: string
  defaultRepeatCount?: number
  dimExpr?: string
  shapeExpr: string
  formula: string
  summary: string
  subModules: string[]
  tensorPatterns?: string[]
  previewKind?: PreviewMatrixKind
  edgesFrom?: string[]
  edgeLabel?: string
  isDashedEdge?: boolean
}

export interface SubfamilyCatalogEntry {
  id: string
  domainFamily: DomainFamilyId
  title: string
  priority: 'P1' | 'P2' | 'P3' | 'P4' | 'P5' | 'P6'
  status: 'supported' | 'partial' | 'planned' | 'optional'
  usesNativeTransformerRenderer?: boolean
  compatibilityAliases?: string[]
  generativeParadigms?: GenerativeParadigmId[]
  trainingObjectives?: TrainingObjectiveId[]
  taskHeads?: TaskHeadId[]
  modelTypes?: string[]
  architectures?: string[]
  diffusersClasses?: string[]
  libraryNames?: string[]
  configKeys?: string[]
  tensorPatterns?: string[]
  pipelineTags?: string[]
  repoKeywords?: string[]
  stages?: TopologyStageTemplate[]
}

export interface ConcreteTopologyNode {
  id: string
  label: string
  badge: string
  opKind: TopologyStageOpKind
  column: 'left' | 'center' | 'right'
  repeatCount: number
  shapeStr: string
  dimSummary: string
  formula: string
  summary: string
  subModules: string[]
  tensorPatterns: string[]
  previewKind: PreviewMatrixKind
  params: number | null
  verifiedParams: number | null
  paramSource: 'safetensors' | 'config_estimate' | 'partial' | 'unknown'
}

export interface ConcreteTopologyEdge {
  from: string
  to: string
  label?: string
  dashed?: boolean
}

export interface SubfamilyEngineIR {
  domainFamily: DomainFamilyId
  domainLabel: string
  subfamilyId: string
  subfamilyTitle: string
  inputLabel: string
  outputLabel: string
  nodes: ConcreteTopologyNode[]
  edges: ConcreteTopologyEdge[]
}

export interface DomainCatalogFile {
  version: number
  families: DomainFamilyMeta[]
  subfamilies: SubfamilyCatalogEntry[]
}
