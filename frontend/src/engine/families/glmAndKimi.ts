/**
 * Zhipu GLM (GLM-4 / GLM-4-MoE / GLM-5 / GLM-4V / ChatGLM) & Moonshot Kimi (K2 / K2.5 / K3 / Linear) plugin.
 * Handles fused QKV bias patterns, MLA + DSA indexer attention, and hybrid Kimi-Linear DeltaNet recurrence.
 */
import type { ArchFamilyPlugin } from './types'

export const glmAndKimiFamily: ArchFamilyPlugin = {
  id: 'glm_and_kimi',
  modelTypes: [
    'glm', 'glm4', 'glm4_moe', 'glm_moe_dsa', 'glm5_next', 'glm4v', 'glm4v_moe', 'chatglm',
    'kimi_k2', 'kimi_k25', 'kimi_k3', 'kimi_k31', 'kimi_vl', 'kimi_linear',
  ],
  architectures: [
    'GlmForCausalLM', 'Glm4ForCausalLM', 'Glm4MoeForCausalLM', 'GlmMoeDsaForCausalLM',
    'ChatGLMModel', 'KimiForCausalLM', 'KimiVLForConditionalGeneration',
  ],
  applyTextOverrides({ mt, cfg }) {
    const isKimiLinear = mt === 'kimi_linear' || Boolean(cfg.linear_num_key_heads)
    const isGlm5 = mt === 'glm_moe_dsa' || mt === 'glm5_next'
    return {
      isGatedMlp: true,
      normTypeDefault: 'rmsnorm',
      positional: 'rope',
      qkvFusedDefault: mt === 'chatglm',
      attentionBiasDefault: Boolean(cfg.add_qkv_bias || cfg.attention_bias),
      ...(isKimiLinear ? { diffNote: 'Kimi Linear DeltaNet + Sparse Global Attention Hybrid' } : {}),
      ...(isGlm5 ? { diffNote: 'GLM-5 / DSA Dynamic Sparse Indexer Attention + MoE' } : {}),
    }
  },
}
