import { describe, it, expect } from 'vitest'
import {
  DOMAIN_FAMILIES,
  classifyDomainArchitecture,
  collapseSubConfigModelType,
  extractPerLayerSchedule,
  getCatalogSubfamilies,
  inferQuantization,
  inferTaskHeads,
  unwrapCompositeConfig,
} from './engine/domains'
import { parseConfig } from './engine/spec'
import { buildArchitectureIR } from './engine/ir/architectureIR'
import { buildSemanticTree } from './engine/semantic/tree'
import { computeDiagramLayout } from './engine/semantic/layout'
import { renderSemanticDiagram } from './engine/semantic/render'
import { buildModelAtlas } from './visualization/diagram/atlas/buildAtlas'
import { buildFlowTimeline } from './engine/semantic/flowSimulation'
import { getWalkthroughSteps } from './engine/semantic/walkthroughSteps'
import type { DomainFamilyId } from './engine/domains/types'
import type { WorkspaceState } from './engine/semantic/types'

const ALL_18_FAMILIES: DomainFamilyId[] = [
  'text',
  'vision',
  'video',
  'audio',
  'multimodal',
  'spatial_3d',
  'time_series',
  'graph',
  'tabular',
  'recommendation',
  'science_physics',
  'bio_omics',
  'robotics_control',
  'world_models',
  'geospatial',
  'medical',
  'biosignal',
  'classical_ml',
]

const REPRESENTATIVE_FIXTURES: Record<DomainFamilyId, { cfg: Record<string, any>; modelId: string }> = {
  text: {
    modelId: 'Qwen/Qwen3-0.6B',
    cfg: { model_type: 'qwen3', architectures: ['Qwen3ForCausalLM'], hidden_size: 1024, num_hidden_layers: 28, num_attention_heads: 16, num_key_value_heads: 8, intermediate_size: 3072, vocab_size: 151936 },
  },
  vision: {
    modelId: 'google/vit-base-patch16-224',
    cfg: { model_type: 'vit', architectures: ['ViTForImageClassification'], hidden_size: 768, num_hidden_layers: 12, num_attention_heads: 12, intermediate_size: 3072, image_size: 224, patch_size: 16 },
  },
  video: {
    modelId: 'MCG-NJU/videomae-base',
    cfg: { model_type: 'videomae', architectures: ['VideoMAEForVideoClassification'], hidden_size: 768, num_hidden_layers: 12, num_attention_heads: 12, num_frames: 16, tubelet_size: 2 },
  },
  audio: {
    modelId: 'openai/whisper-small',
    cfg: { model_type: 'whisper', architectures: ['WhisperForConditionalGeneration'], d_model: 768, encoder_layers: 12, decoder_layers: 12, num_mel_bins: 80, vocab_size: 51865 },
  },
  multimodal: {
    modelId: 'Qwen/Qwen2.5-VL-7B-Instruct',
    cfg: {
      model_type: 'qwen2_5_vl',
      architectures: ['Qwen2_5_VLForConditionalGeneration'],
      vision_config: { hidden_size: 1280, depth: 32, num_heads: 16, patch_size: 14, spatial_merge_size: 2 },
      text_config: { model_type: 'qwen2_5_vl_text', hidden_size: 3584, num_hidden_layers: 28, num_attention_heads: 28, num_key_value_heads: 4, intermediate_size: 18944, vocab_size: 152064 },
    },
  },
  spatial_3d: {
    modelId: 'naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt',
    cfg: { model_type: 'dust3r', architectures: ['AsymmetricCroCo3DStereo'], hidden_size: 1024, num_hidden_layers: 12 },
  },
  time_series: {
    modelId: 'autogluon/chronos-2',
    cfg: { model_type: 't5', architectures: ['Chronos2Model'], chronos_config: { context_length: 8192, input_patch_size: 16 }, d_model: 768, d_ff: 3072, d_kv: 64, num_heads: 12, num_layers: 12, vocab_size: 2 },
  },
  graph: {
    modelId: 'clefourrier/graphormer-base-pcqm4mv1',
    cfg: { model_type: 'graphormer', architectures: ['GraphormerForGraphClassification'], embedding_dim: 768, num_hidden_layers: 12, num_attention_heads: 32 },
  },
  tabular: {
    modelId: 'Prior-Labs/TabPFN-v2-clf',
    cfg: { model_type: 'tabpfn', hidden_size: 512, num_layers: 12, num_features: 100, max_num_classes: 10 },
  },
  recommendation: {
    modelId: 'demo/sasrec-movie-ranker',
    cfg: { model_type: 'sasrec', hidden_size: 256, num_hidden_layers: 4, user_embedding_dim: 256, item_embedding_dim: 256 },
  },
  science_physics: {
    modelId: 'google/weathernext2-mesh',
    cfg: { model_type: 'weathernext2', hidden_size: 512, num_layers: 16, mesh_splits: 6, noise_channels: 16 },
  },
  bio_omics: {
    modelId: 'facebook/esmfold_v1',
    cfg: { model_type: 'esmfold2', architectures: ['ESMFold2'], hidden_size: 1024, pairwise_hidden_size: 128, num_hidden_layers: 48 },
  },
  robotics_control: {
    modelId: 'physical-intelligence/pi05-base',
    cfg: { model_type: 'pi05', hidden_size: 1024, num_hidden_layers: 18, chunk_size: 50, max_action_dim: 32 },
  },
  world_models: {
    modelId: 'facebook/vjepa2-vitl-fpc64-256',
    cfg: { model_type: 'vjepa2', hidden_size: 1024, num_hidden_layers: 24, predictor_embed_dim: 384, predictor_depth: 12 },
  },
  geospatial: {
    modelId: 'ibm-nasa-geospatial/Prithvi-EO-2.0',
    cfg: { model_type: 'prithvi', hidden_size: 768, num_hidden_layers: 12, num_bands: 6, wavelengths: [0.49, 0.56, 0.66, 0.86, 1.61, 2.2] },
  },
  medical: {
    modelId: 'MONAI/swinunetr-btcv',
    cfg: { model_type: 'swinunetr', hidden_size: 768, num_hidden_layers: 12, spatial_dims: 3, in_channels: 1, out_channels: 14 },
  },
  biosignal: {
    modelId: 'wanglab/ecg-fm-base',
    cfg: { model_type: 'ecg_fm', hidden_size: 768, num_hidden_layers: 12, num_leads: 12, sampling_rate_hz: 500 },
  },
  classical_ml: {
    modelId: 'demo/xgboost-fraud-classifier',
    cfg: { model_type: 'xgboost', library_name: 'xgboost', n_estimators: 250, max_depth: 6, learning_rate: 0.05 },
  },
}

describe('18 Level-One Domain Family Automatic Pipeline (P0)', () => {
  it('registers all 18 canonical domain families (17 neural + 1 optional classical_ml)', () => {
    expect(DOMAIN_FAMILIES.length).toBe(18)
    const ids = DOMAIN_FAMILIES.map(f => f.id)
    for (const fam of ALL_18_FAMILIES) {
      expect(ids).toContain(fam)
    }
    const optionalCount = DOMAIN_FAMILIES.filter(f => f.isOptional).length
    expect(optionalCount).toBe(1)
    expect(getCatalogSubfamilies().length).toBeGreaterThanOrEqual(30)
  })

  it('routes every one of the 18 domain families end-to-end through 2D, 3D Atlas, and Watch Live Explanation', () => {
    const state: WorkspaceState = {
      preset: 2,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer: 0,
      selectedVisionLayer: 0,
      selectedNodeId: null,
      focusedNodeId: null,
    }

    for (const fam of ALL_18_FAMILIES) {
      const { cfg, modelId } = REPRESENTATIVE_FIXTURES[fam]
      const spec = parseConfig(cfg, modelId)
      expect(spec.domainClassification?.domainFamily).toBe(fam)

      const ir = buildArchitectureIR(spec, { selectedLayer: 0, selectedVisionLayer: 0 })
      expect(ir.domainClassification?.domainFamily).toBe(fam)

      const tree = buildSemanticTree(spec, [], 0, 0)
      expect(tree.children?.length).toBeGreaterThan(0)

      const layout = computeDiagramLayout(tree, spec, state)
      expect(layout.rootNodes.length).toBeGreaterThan(0)

      const svg = renderSemanticDiagram(layout, spec, state)
      expect(svg).toContain('<svg')

      const atlas = buildModelAtlas(spec, {
        preset: 2,
        depth: 'compact',
        selectedLayer: 0,
        selectedVisionLayer: 0,
        grid: null,
        tokens: [{ text: '<s>', tokenId: 1 }],
      })
      expect(atlas.blocks.length).toBeGreaterThan(0)
      expect(atlas.sections.length).toBeGreaterThan(0)

      const flow = buildFlowTimeline(spec, tree, layout, {
        prompt: 'Sample input',
        preset: 2,
        selectedLayer: 0,
        selectedVisionLayer: 0,
      })
      expect(flow.length).toBeGreaterThan(0)

      const tour = getWalkthroughSteps(spec, tree, layout, 2, 0, 0)
      expect(tour.length).toBeGreaterThan(0)
      expect(tour[0].formula.length).toBeGreaterThan(0)
    }
  })

  it('handles P0 upgrades: composite wrappers, sub-config collapse, per-layer schedules, manifests, task heads, quantization & auto_map', () => {
    // 1. Sub-config collapse
    expect(collapseSubConfigModelType('llama_text_model')).toBe('llama')
    expect(collapseSubConfigModelType('siglip2_vision_model')).toBe('siglip2')

    // 2. Composite wrapper unwrapping
    const unwrapped = unwrapCompositeConfig({
      model_type: 'vision-encoder-decoder',
      architectures: ['VisionEncoderDecoderModel'],
      encoder: { model_type: 'vit', hidden_size: 768 },
      decoder: { model_type: 'roberta', hidden_size: 768, num_hidden_layers: 12, vocab_size: 50000 },
    })
    expect(unwrapped.isCompositeWrapper).toBe(true)
    expect(unwrapped.collapsedSubConfigs).toEqual(['vit', 'roberta'])
    expect(unwrapped.effectiveConfig.hidden_size).toBe(768)

    // 3. Per-layer heterogeneous schedule
    const sched = extractPerLayerSchedule({
      layer_types: ['linear_attention', 'full_attention'],
      num_attention_heads_per_layer: [16, 32],
      num_key_value_heads_per_layer: [4, 8],
      mlp_layer_types: ['dense', 'moe'],
      mtp_layer_types: ['mtp'],
    })
    expect(sched.hasHeterogeneousSchedule).toBe(true)
    expect(sched.kvHeadsPerLayer).toEqual([4, 8])

    // 4. Quantization & auto_map & task heads
    const quant = inferQuantization({ quantization_config: { quant_method: 'awq', bits: 4, group_size: 128 } })
    expect(quant).toEqual({ method: 'awq', bits: 4, groupSize: 128 })
    expect(inferTaskHeads({ architectures: ['Qwen3ForSequenceClassification'] }, 'BAAI/bge-reranker-v2')).toContain(
      'head.cross_encoder_score'
    )
    expect(inferTaskHeads({ architectures: ['DetrForObjectDetection'] }, 'facebook/detr-resnet-50')).toContain(
      'head.object_detection'
    )

    const customCodeRes = classifyDomainArchitecture({
      rawConfig: { model_type: 'qwen3', auto_map: { AutoModelForCausalLM: 'modeling_custom.CustomLM' }, hidden_size: 1024, num_hidden_layers: 12 },
      modelId: 'custom/repo',
    })
    expect(customCodeRes.classification.requiresTrustRemoteCode).toBe(true)

    // 5. Library manifest classification (Diffusers / Sentence-Transformers / PEFT)
    const diffRes = classifyDomainArchitecture({
      modelIndex: { _class_name: 'WanImageToVideoPipeline' },
      modelId: 'Wan-AI/Wan2.1-I2V',
    })
    expect(diffRes.classification.domainFamily).toBe('video')
    expect(diffRes.classification.inspectionMode).toBe('structural_checkpoint_tree')

    const stRes = classifyDomainArchitecture({
      modulesJson: [{ type: 'sentence_transformers.models.Transformer' }, { type: 'sentence_transformers.models.Pooling' }],
      modelId: 'sentence-transformers/all-MiniLM-L6-v2',
    })
    expect(stRes.classification.domainFamily).toBe('text')
    expect(stRes.classification.confidence).toBe('manifest')

    const peftRes = classifyDomainArchitecture({
      adapterConfig: { peft_type: 'LORA', base_model_name_or_path: 'meta-llama/Llama-3.1-8B' },
      modelId: 'demo/my-lora-adapter',
    })
    expect(peftRes.classification.domainFamily).toBe('text')
    expect(peftRes.classification.confidence).toBe('manifest')
  })
})
