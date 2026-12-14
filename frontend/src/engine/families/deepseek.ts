/**
 * DeepSeek native family plugin (V2, V3, R1, V3.2, V4, V4.1-Flash, Multi-Modality VL/Janus).
 * Supports Multi-Head Latent Attention (kv_lora_rank/q_lora_rank), DeepSeek Sparse Attention (DSA indexers),
 * fine-grained shared + routed MoE, and Multi-Token Prediction (MTP) auxiliary heads.
 */
import type { ArchFamilyPlugin } from './types'

export const deepseekFamily: ArchFamilyPlugin = {
  id: 'deepseek',
  modelTypes: ['deepseek', 'deepseek_v2', 'deepseek_v3', 'deepseek_v32', 'deepseek_v4', 'deepseek_v41', 'multi_modality', 'motif'],
  architectures: ['DeepseekForCausalLM', 'DeepseekV2ForCausalLM', 'DeepseekV3ForCausalLM', 'DeepseekV4ForCausalLM', 'MotifForCausalLM'],
  applyTextOverrides({ cfg }) {
    const hasDsa = Boolean(cfg.index_topk || cfg.index_head_dim || cfg.indexer_heads)
    const mtp = typeof cfg.num_nextn_predict_layers === 'number' && cfg.num_nextn_predict_layers > 0
      ? cfg.num_nextn_predict_layers
      : 0
    return {
      isGatedMlp: true,
      normTypeDefault: 'rmsnorm',
      positional: 'rope',
      diffNote: hasDsa
        ? 'DeepSeek MLA + Sparse Indexer Attention (DSA) + Fine-Grained MoE'
        : mtp > 0
          ? `DeepSeek MLA + Shared/Routed MoE (+${mtp} MTP prediction heads)`
          : undefined,
    }
  },
}
