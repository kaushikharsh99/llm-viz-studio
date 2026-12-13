import { describe, expect, it } from 'vitest'
import { parseConfig } from '../spec'
import { buildArchitectureIR } from './architectureIR'

describe('Unified ArchitectureIR', () => {
  it('produces encoder -> decoder towers for T5 encoder_decoder models', () => {
    const spec = parseConfig({
      model_type: 't5',
      architectures: ['T5ForConditionalGeneration'],
      is_encoder_decoder: true,
      d_model: 512,
      d_ff: 2048,
      d_kv: 64,
      num_heads: 8,
      num_layers: 6,
      vocab_size: 32128,
      relative_attention_num_buckets: 32,
    }, 'google-t5/t5-small')

    expect(spec.modality).toBe('encoder_decoder')
    expect(spec.total_params).toBe(60_506_112)

    const ir = buildArchitectureIR(spec, { selectedLayer: 2 })
    expect(ir.isEncoderDecoder).toBe(true)
    expect(ir.towers.map(t => t.id)).toEqual(['encoder', 'decoder'])
    expect(ir.encoderTower?.attention.isCausal).toBe(false)
    expect(ir.encoderTower?.attention.maskMode).toBe('bidirectional')
    expect(ir.decoderTower?.attention.isCausal).toBe(true)
    expect(ir.decoderTower?.crossAttention?.sourceTower).toBe('encoder')
    expect(ir.decoderTower?.head.kind).toBe('lm_head')
  })

  it('produces vision -> projector -> encoder -> decoder towers for Florence-2', () => {
    const spec = parseConfig({
      model_type: 'florence2',
      architectures: ['Florence2ForConditionalGeneration'],
      projection_dim: 768,
      vision_config: {
        model_type: 'davit',
        dim_embed: [128, 256, 512, 1024],
        depths: [1, 1, 9, 1],
        num_heads: [4, 8, 16, 32],
        patch_size: [7, 3, 3, 3],
        window_size: 12,
      },
      text_config: {
        is_encoder_decoder: true,
        d_model: 768,
        encoder_layers: 6,
        decoder_layers: 6,
        encoder_attention_heads: 12,
        decoder_attention_heads: 12,
        encoder_ffn_dim: 3072,
        decoder_ffn_dim: 3072,
        vocab_size: 51289,
        max_position_embeddings: 1024,
        normalize_before: false,
      },
    }, 'microsoft/Florence-2-base')

    expect(spec.modality).toBe('encoder_decoder')
    expect(spec.vision?.num_layers).toBe(12)
    expect(spec.projector?.in_dim).toBe(1024)
    expect(spec.projector?.out_dim).toBe(768)

    const ir = buildArchitectureIR(spec)
    expect(ir.towers.map(t => t.id)).toEqual(['vision', 'projector', 'encoder', 'decoder'])
    expect(ir.hasVision).toBe(true)
    expect(ir.hasProjector).toBe(true)
    expect(ir.hasEncoder).toBe(true)
    expect(ir.hasDecoder).toBe(true)
  })

  it('classifies Chronos-2 as bidirectional encoder_only and Chronos-Bolt as encoder_decoder', () => {
    const c2 = parseConfig({
      model_type: 't5',
      architectures: ['Chronos2Model'],
      d_model: 768,
      d_ff: 3072,
      d_kv: 64,
      num_heads: 12,
      num_layers: 12,
      rope_theta: 10000.0,
      vocab_size: 2,
      chronos_config: { context_length: 8192, input_patch_size: 16, max_output_patches: 64, output_patch_size: 16, quantiles: [0.1, 0.5, 0.9] },
    }, 'autogluon/chronos-2')
    expect(c2.modality).toBe('encoder_only')
    expect(c2.kv_cache_per_token_bytes).toBe(0)
    expect(buildArchitectureIR(c2).towers.map(t => t.id)).toEqual(['encoder'])

    const cb = parseConfig({
      model_type: 't5',
      architectures: ['ChronosBoltModelForForecasting'],
      is_encoder_decoder: true,
      d_model: 512,
      d_ff: 2048,
      d_kv: 64,
      num_heads: 8,
      num_layers: 6,
      num_decoder_layers: 6,
      vocab_size: 2,
      chronos_config: { context_length: 2048, input_patch_size: 16, prediction_length: 64, quantiles: [0.1, 0.5, 0.9] },
    }, 'autogluon/chronos-bolt-small')
    expect(cb.modality).toBe('encoder_decoder')
    expect(cb.kv_cache_per_token_bytes).toBeGreaterThan(0)
    const ir = buildArchitectureIR(cb)
    expect(ir.decoderTower?.head.kind).toBe('forecast_head')
  })
})
