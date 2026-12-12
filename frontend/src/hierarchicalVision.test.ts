import { describe, it, expect } from 'vitest'
import { parseConfig, HIERARCHICAL_VISION_MODEL_TYPES } from './engine/spec'
import { buildSemanticTree } from './engine/semantic/tree'
import { computeDiagramLayout } from './engine/semantic/layout'
import { renderSemanticDiagram } from './engine/semantic/render'
import type { WorkspaceState } from './engine/semantic/types'
import convnextConfig from '../../backend/tests/fixtures/convnext_base_224.json'
import swinConfig from '../../backend/tests/fixtures/swin_base_patch4_window7_224.json'

// ConvNeXt / Swin are feature pyramids: they publish per-stage `depths` and never a single
// (hidden_size, num_layers) pair, so they must not be coerced into flat-ViT geometry.

describe('hierarchical vision backbones', () => {
  it('parses ConvNeXt stages from depths + hidden_sizes', () => {
    const spec = parseConfig(convnextConfig as Record<string, any>, 'convnext-base')
    expect(spec.modality).toBe('vision')
    const v = spec.vision!
    expect(HIERARCHICAL_VISION_MODEL_TYPES.has(v.model_type)).toBe(true)
    expect(v.is_hierarchical).toBe(true)
    expect(v.mixer).toBe('depthwise_conv')
    expect(v.stages!.map((s) => s.kind)).toEqual(['conv', 'conv', 'conv', 'conv'])
    expect(v.stages!.map((s) => s.width)).toEqual([128, 256, 512, 1024])
    expect(v.stages!.map((s) => s.depth)).toEqual([3, 3, 27, 3])
    expect(v.stages!.map((s) => s.stride)).toEqual([4, 8, 16, 32])
    expect(v.stages!.map((s) => s.tokens)).toEqual([3136, 784, 196, 49])
    expect(v.stages!.every((s) => s.heads === null)).toBe(true)
    // summary figures derive from the pyramid instead of a fabricated flat ViT
    expect(v.hidden_size).toBe(1024)
    expect(v.num_layers).toBe(36)
    expect(v.num_patches).toBe(3136)
    expect(v.num_vision_tokens).toBe(49)
    expect(v.has_cls_token).toBe(false)
    expect(v.positional).toBe('none')
    expect(v.attention.attention_mode).toBe('bidirectional')
    expect(v.pre_norm).toBe(true)
    expect(v.post_norm).toBe(false)
    expect(v.layerscale).toBe(true)
    // 88.59M published weights include a 1000-way head; this fixture declares 2 labels
    expect(v.estimated_params).toBeGreaterThan(86.0e6)
    expect(v.estimated_params).toBeLessThan(88.0e6)
  })

  it('parses Swin stages from depths + embed_dim doubling and num_heads', () => {
    const spec = parseConfig(swinConfig as Record<string, any>, 'swin-base')
    expect(spec.modality).toBe('vision')
    const v = spec.vision!
    expect(v.is_hierarchical).toBe(true)
    expect(v.mixer).toBe('attention')
    expect(v.stages!.map((s) => s.depth)).toEqual([2, 2, 18, 2])
    expect(v.stages!.map((s) => s.width)).toEqual([128, 256, 512, 1024])
    expect(v.stages!.map((s) => s.heads)).toEqual([4, 8, 16, 32])
    expect(v.stages!.map((s) => s.window_size)).toEqual([7, 7, 7, 7])
    expect(v.hidden_size).toBe(1024)
    expect(v.num_layers).toBe(24)
    expect(v.attention.num_heads).toBe(32)
    expect(v.attention.head_dim).toBe(32)
    expect(v.attention.attention_mode).toBe('windowed')
    expect(v.attention.qkv_fused).toBe(true)
    expect(v.attention.window_size).toBe(7)
    expect(v.num_vision_tokens).toBe(49)
    expect(v.has_cls_token).toBe(false)
    expect(v.positional).toBe('none')
    expect(v.layerscale).toBe(false)
    expect(v.estimated_params).toBeGreaterThan(85.0e6)
    expect(v.estimated_params).toBeLessThan(88.0e6)
  })

  it('keeps pyramidal geometry out of flat ViT assumptions when rendering', () => {
    const spec = parseConfig(swinConfig as Record<string, any>, 'swin-base')
    const tree = buildSemanticTree(spec)
    const state: WorkspaceState = {
      preset: 1,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer: 0,
      selectedNodeId: null,
      focusedNodeId: null,
    }
    const layout = computeDiagramLayout(tree, spec, state)
    const svg = renderSemanticDiagram(layout, spec, state)
    expect(svg).toContain('<svg')
    expect(svg).toContain('</svg>')
    expect(layout.width).toBeGreaterThan(0)
    expect(layout.height).toBeGreaterThan(0)
  })
})
