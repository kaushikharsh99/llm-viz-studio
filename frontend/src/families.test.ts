import { describe, expect, it } from 'vitest'
import { EXAMPLES } from './data/curatedModels'
import {
  getRegisteredFamilyTensorRules,
  registerArchFamily,
  type ArchFamilyPlugin,
} from './engine/families'
import { parseConfig } from './engine/spec'

describe('Modular family plugin registry & curated presets', () => {
  it('registers curated home presets outside React components', () => {
    expect(EXAMPLES.length).toBeGreaterThanOrEqual(8)
    expect(EXAMPLES.every(ex => ex.id && ex.label && ex.tag && ex.category)).toBe(true)
    const categories = new Set(EXAMPLES.map(ex => ex.category))
    expect(categories.has('llm')).toBe(true)
    expect(categories.has('vlm')).toBe(true)
    expect(categories.has('vision')).toBe(true)
  })

  it('supports adding an external family plugin without modifying spec.ts or mapping.ts', () => {
    const customPlugin: ArchFamilyPlugin = {
      id: 'unit_test_custom_family',
      modelTypes: ['unit_test_custom_net'],
      architectures: ['UnitTestCustomForCausalLM'],
      applyTextOverrides: () => ({
        positional: 'alibi',
        normTypeDefault: 'layernorm',
        attentionBiasDefault: true,
        qkNorm: true,
        ropeThetaKeys: ['custom_rope_base'],
      }),
      tensorRules: [
        {
          re: /^custom_enc\.block\.(\d+)\.attn\.weight$/,
          component: 'text',
          module: 'attention',
          category: 'attention',
          submodule: 'custom_attn',
        },
      ],
    }

    registerArchFamily(customPlugin)

    const spec = parseConfig({
      model_type: 'unit_test_custom_net',
      architectures: ['UnitTestCustomForCausalLM'],
      hidden_size: 256,
      num_hidden_layers: 4,
      num_attention_heads: 4,
      intermediate_size: 1024,
      vocab_size: 32000,
    })

    expect(spec.positional).toBe('alibi')
    expect(spec.norm_type).toBe('layernorm')
    expect(spec.attention.attention_bias).toBe(true)
    expect(spec.attention.qk_norm).toBe(true)

    const rules = getRegisteredFamilyTensorRules()
    expect(rules.some(r => r.re.test('custom_enc.block.0.attn.weight'))).toBe(true)
  })
})
