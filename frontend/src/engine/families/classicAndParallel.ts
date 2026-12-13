import type { ArchFamilyPlugin } from './types'

const PARALLEL_TYPES = new Set(['falcon', 'gpt_neox', 'gptj', 'codegen', 'phi', 'cohere'])

export const classicAndParallelFamily: ArchFamilyPlugin = {
  id: 'classic_and_parallel',
  modelTypes: ['gpt2', 'opt', 'bloom', 'phi3', 'phi4', 'falcon', 'gpt_neox', 'gptj', 'codegen', 'phi', 'cohere'],
  architectures: ['Phi3ForCausalLM', 'Phi4ForCausalLM'],
  applyTextOverrides({ mt, outerArch, cfg }) {
    const ov: Record<string, any> = {}

    if (mt === 'gpt2') {
      ov.isGatedMlp = Boolean(cfg.use_swiglu_ffn)
      ov.attentionBiasDefault = true
      ov.qkvFusedDefault = true
      ov.mlpBiasDefault = true
      ov.positional = 'learned'
    }

    if (mt === 'opt' || mt === 'phi') {
      ov.mlpBiasDefault = true
    }

    if (mt === 'bloom') {
      ov.attentionBiasDefault = true
      ov.qkvFusedDefault = true
      ov.positional = 'alibi'
      ov.normTypeDefault = 'layernorm'
      ov.mlpBiasDefault = true
    }

    if (mt === 'phi3' || mt === 'phi4' || outerArch.includes('Phi3') || outerArch.includes('Phi4')) {
      ov.qkvFusedDefault = true
    }

    const parallelBlock =
      Boolean(cfg.parallel_attn) ||
      (mt === 'gpt_neox' && cfg.use_parallel_residual !== false) ||
      (PARALLEL_TYPES.has(mt) && mt !== 'gpt_neox' && mt !== 'falcon')

    if (parallelBlock) {
      ov.parallelBlock = true
      ov.normMode = 'parallel'
      ov.parallelNorms = mt === 'gpt_neox' || Boolean(cfg.new_decoder_architecture) ? 2 : 1
    }

    return ov
  },
}
