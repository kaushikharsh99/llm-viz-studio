import traits from './traits.json'
import { registerArchFamily } from './registry'
import { qwenFamily } from './qwen'
import { gemmaFamily } from './gemma'
import { olmoSmolFamily } from './olmoSmol'
import { classicAndParallelFamily } from './classicAndParallel'
import { encodersFamily } from './encoders'
import { visionVlmFamily } from './visionVlm'
import { t5AndSeq2SeqFamily } from './t5AndSeq2Seq'
import { deepseekFamily } from './deepseek'
import { llama4AndMllamaFamily } from './llama4AndMllama'
import { mistralAndMixtralFamily } from './mistralAndMixtral'
import { glmAndKimiFamily } from './glmAndKimi'
import { ssmAndHybridFamily } from './ssmAndHybrid'

export const QK_NORM_MODEL_TYPES = new Set<string>(traits.qkNormModelTypes)
export const POST_NORM_MODEL_TYPES = new Set<string>(traits.postNormModelTypes)
export const SANDWICH_NORM_MODEL_TYPES = new Set<string>(traits.sandwichNormModelTypes)
export const ENCODER_ONLY_MODEL_TYPES = new Set<string>(traits.encoderOnlyModelTypes)
export const VISION_MODEL_TYPES = new Set<string>(traits.visionModelTypes)
export const VISION_ARCHITECTURES = new Set<string>(traits.visionArchitectures)
export const DUAL_ENCODER_ARCHITECTURES = new Set<string>(traits.dualEncoderArchitectures)
export const MOE_MODEL_TYPES = new Set<string>(traits.moeTypes)

registerArchFamily(classicAndParallelFamily)
registerArchFamily(olmoSmolFamily)
registerArchFamily(gemmaFamily)
registerArchFamily(qwenFamily)
registerArchFamily(encodersFamily)
registerArchFamily(t5AndSeq2SeqFamily)
registerArchFamily(visionVlmFamily)
registerArchFamily(deepseekFamily)
registerArchFamily(llama4AndMllamaFamily)
registerArchFamily(mistralAndMixtralFamily)
registerArchFamily(glmAndKimiFamily)
registerArchFamily(ssmAndHybridFamily)

export * from './types'
export * from './registry'
export { ENCODER_ONLY_ARCH_RE } from './encoders'
export {
  QWEN_HYBRID_TYPES,
  QWEN_VL_MODEL_TYPES,
  completeTable,
  deltaAt,
  deltaParams,
  parseQwenDelta,
  parseQwenTables,
  tableAt,
} from './qwen'
export { smolRopeLayers } from './olmoSmol'
