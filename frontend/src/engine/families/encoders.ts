import traits from './traits.json'
import type { ArchFamilyPlugin } from './types'

const ENC_SET = new Set(traits.encoderOnlyModelTypes)
export const ENCODER_ONLY_ARCH_RE =
  /^(?:Bert|Roberta|XLMRoberta|MPNet|ModernBert|NomicBert|Gte|DistilBert|Deberta(?:V2)?|Camembert|Albert|Electra|Ernie)(?:Model|ForMaskedLM|ForSequenceClassification|ForTokenClassification|ForQuestionAnswering|ForMultipleChoice|ForNextSentencePrediction)$/

const ENC_LAYER_PRE =
  '(?:(?:(?:bert|roberta|new|deberta)\\.)?encoder\\.layers?|distilbert\\.transformer\\.layer|modernbert\\.layers|layers)\\.(?<layer>\\d+)\\.'

export const encodersFamily: ArchFamilyPlugin = {
  id: 'encoders',
  modelTypes: traits.encoderOnlyModelTypes,
  defaultModality: 'encoder_only',
  matchesText(mt, outerMt, outerArch) {
    return ENC_SET.has(mt) || ENC_SET.has(outerMt) || ENCODER_ONLY_ARCH_RE.test(outerArch)
  },
  applyTextOverrides({ mt, modality, cfg, layers }) {
    if (modality !== 'encoder_only') return null
    const ov: Record<string, any> = {
      normTypeDefault: !('rms_norm_eps' in cfg) ? 'layernorm' : undefined,
      normMode: mt !== 'modernbert' && !cfg.pre_layernorm ? 'post' : 'pre',
      attentionBiasDefault: mt !== 'modernbert' && mt !== 'nomic_bert',
    }
    if (mt === 'distilbert') {
      ov.intermediateKeys = ['hidden_dim']
    }
    if (mt === 'gte' || mt === 'modernbert') {
      const rawAct = String(cfg.hidden_act ?? cfg.hidden_activation ?? cfg.activation_function ?? 'gelu').toLowerCase()
      if (rawAct === 'gelu' || rawAct === 'gelu_new') ov.activation = 'geglu'
      ov.qkvFusedDefault = true
    }
    if (mt === 'modernbert') {
      ov.slidingWindowKeys = ['local_attention']
      ov.ropeThetaKeys = ['global_rope_theta', 'local_rope_theta']
      if (typeof cfg.global_attn_every_n_layers === 'number' && cfg.global_attn_every_n_layers > 1) {
        ov.slidingPattern = `${cfg.global_attn_every_n_layers - 1} local : 1 global`
        if (layers) {
          ov.layerTypes = Array.from({ length: layers }, (_, i) =>
            i % cfg.global_attn_every_n_layers === 0 ? 'full_attention' : 'sliding_attention'
          )
        }
      }
    }
    if (mt === 'nomic_bert') {
      ov.qkvFusedDefault = true
      if (String(cfg.activation_function || '').toLowerCase() === 'swiglu') {
        ov.activation = 'swiglu'
      }
    }
    if (mt.startsWith('deberta')) {
      // DeBERTa uses relative content/position embeddings rather than standard absolute pos_emb
      ov.positional = 'nope'
    }
    return ov
  },
  tensorRules: [
    {
      re: new RegExp(`^${ENC_LAYER_PRE}(?:attention\\.self\\.query|attention\\.attn\\.q|attention\\.q_lin)\\.(?:weight|bias)$`),
      component: 'text',
      module: 'q_proj',
      category: 'attention',
      submodule: 'Query Projection',
    },
    {
      re: new RegExp(`^${ENC_LAYER_PRE}(?:attention\\.self\\.key|attention\\.attn\\.k|attention\\.k_lin)\\.(?:weight|bias)$`),
      component: 'text',
      module: 'k_proj',
      category: 'attention',
      submodule: 'Key Projection',
    },
    {
      re: new RegExp(`^${ENC_LAYER_PRE}(?:attention\\.self\\.value|attention\\.attn\\.v|attention\\.v_lin)\\.(?:weight|bias)$`),
      component: 'text',
      module: 'v_proj',
      category: 'attention',
      submodule: 'Value Projection',
    },
    {
      re: new RegExp(`^${ENC_LAYER_PRE}(?:attention\\.qkv_proj|attn\\.Wqkv)\\.(?:weight|bias)$`),
      component: 'text',
      module: 'attention_qkv_fused',
      category: 'attention',
      submodule: 'Fused QKV Projection',
    },
    {
      re: new RegExp(`^${ENC_LAYER_PRE}(?:attention\\.output\\.dense|attention\\.attn\\.o|attention\\.out_lin|attention\\.o_proj|attn\\.(?:Wo|out_proj))\\.(?:weight|bias)$`),
      component: 'text',
      module: 'o_proj',
      category: 'attention',
      submodule: 'Attention Output Projection',
    },
    {
      re: new RegExp(`^${ENC_LAYER_PRE}attn_norm\\.(?:weight|bias|gamma|beta)$`),
      component: 'text',
      module: 'input_layernorm',
      category: 'norm',
      submodule: 'Pre-Attention LayerNorm',
    },
    {
      re: new RegExp(`^${ENC_LAYER_PRE}(?:attention\\.(?:output\\.)?LayerNorm|sa_layer_norm|attn_ln|norm1)\\.(?:weight|bias|gamma|beta)$`),
      component: 'text',
      module: 'post_attention_layernorm',
      category: 'norm',
      submodule: 'Post-Attention LayerNorm',
    },
    {
      re: new RegExp(`^${ENC_LAYER_PRE}mlp_norm\\.(?:weight|bias|gamma|beta)$`),
      component: 'text',
      module: 'post_attention_layernorm',
      category: 'norm',
      submodule: 'Pre-FFN LayerNorm',
    },
    {
      re: new RegExp(`^${ENC_LAYER_PRE}mlp\\.(?:Wi|up_gate_proj)\\.(?:weight|bias)$`),
      component: 'text',
      module: 'mlp_gate_up_fused',
      category: 'mlp',
      submodule: 'Fused Gate-Up Projection',
    },
    {
      re: new RegExp(`^${ENC_LAYER_PRE}mlp\\.fc11\\.(?:weight|bias)$`),
      component: 'text',
      module: 'gate_proj',
      category: 'mlp',
      submodule: 'Gate Projection',
    },
    {
      re: new RegExp(`^${ENC_LAYER_PRE}mlp\\.fc12\\.(?:weight|bias)$`),
      component: 'text',
      module: 'up_proj',
      category: 'mlp',
      submodule: 'Up Projection',
    },
    {
      re: new RegExp(`^${ENC_LAYER_PRE}mlp\\.(?:Wo|fc2|down_proj)\\.(?:weight|bias)$`),
      component: 'text',
      module: 'down_proj',
      category: 'mlp',
      submodule: 'Down Projection',
    },
    {
      re: new RegExp(`^${ENC_LAYER_PRE}(?:intermediate\\.dense|ffn\\.lin1)\\.(?:weight|bias)$`),
      component: 'text',
      module: 'fc1',
      category: 'mlp',
      submodule: 'FFN Up / FC1 Projection',
    },
    {
      re: new RegExp(`^${ENC_LAYER_PRE}(?:output\\.dense|ffn\\.lin2)\\.(?:weight|bias)$`),
      component: 'text',
      module: 'fc2',
      category: 'mlp',
      submodule: 'FFN Down / FC2 Projection',
    },
    {
      re: new RegExp(`^${ENC_LAYER_PRE}(?:output\\.LayerNorm|output_layer_norm|mlp_ln|norm2)\\.(?:weight|bias|gamma|beta)$`),
      component: 'text',
      module: 'post_feedforward_layernorm',
      category: 'norm',
      submodule: 'Post-FFN LayerNorm',
    },
  ],
}
