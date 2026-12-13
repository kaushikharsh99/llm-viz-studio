import type { ArchFamilyPlugin } from './types'

// Despite its name, HF no_rope_layers uses 1 for a layer that applies RoPE.
export function smolRopeLayers(cfg: Record<string, any>, layers: number): boolean[] | null {
  const flags = cfg.no_rope_layers
  if (flags != null) {
    return Array.isArray(flags) && flags.length === layers && flags.every(x => [0, 1, true, false].includes(x))
      ? flags.map(Boolean)
      : null
  }
  const interval = cfg.no_rope_layer_interval
  return Number.isInteger(interval) && interval > 0
    ? Array.from({ length: layers }, (_, i) => (i + 1) % interval !== 0)
    : null
}

export const olmoSmolFamily: ArchFamilyPlugin = {
  id: 'olmo_smol',
  modelTypes: ['olmo2', 'olmo3', 'smollm3'],
  applyTextOverrides({ mt, cfg, layers }) {
    if (mt === 'smollm3') {
      return layers ? { ropeLayers: smolRopeLayers(cfg, layers) } : null
    }
    return {
      normMode: 'post',
      qkNormPerHead: false,
    }
  },
}
