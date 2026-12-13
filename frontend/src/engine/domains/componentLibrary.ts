import type { ArchSpec } from '../spec'
import type {
  ComponentKind,
  ConcreteTopologyNode,
  RichFlowStepMeta,
  StepVisualKind,
  SubfamilyEngineIR,
} from './types'
import type { FlowAnimationKind, FlowStageRole } from '../semantic/flowSimulation'

export interface ExpandedSubStepSpec {
  id: string
  title: string
  subtitle: string
  formula: string
  tensorShape: string
  role: FlowStageRole
  animationKind: FlowAnimationKind
  previewKind: ConcreteTopologyNode['previewKind']
  layerRange?: [number, number]
  dwell: number
  richMeta: RichFlowStepMeta
}

interface SubStepBlueprint {
  suffix: string
  title: (node: ConcreteTopologyNode, H: number, L: number) => string
  headline: (node: ConcreteTopologyNode, H: number, L: number) => string
  body: (node: ConcreteTopologyNode, ir: SubfamilyEngineIR, H: number, L: number) => string[]
  legend: Array<{ role: 'io' | 'weight' | 'act' | 'agg' | 'vision' | 'adapter'; text: string }>
  analogy?: string
  formula: (node: ConcreteTopologyNode) => string
  shape: (node: ConcreteTopologyNode, H: number) => string
  role: FlowStageRole
  animKind: FlowAnimationKind
  visualKind: StepVisualKind
  previewKind?: ConcreteTopologyNode['previewKind']
  tensorPatterns?: string[]
  isCascade?: boolean
  layerWords?: [string, string]
}

const fmt = (n: number) => n.toLocaleString('en-US')

export function inferComponentKind(node: ConcreteTopologyNode, ir: SubfamilyEngineIR): ComponentKind {
  if (node.componentKind) return node.componentKind
  const text = `${node.id} ${node.label} ${node.badge} ${node.summary} ${ir.subfamilyId}`.toLowerCase()

  if (/\bvae\b|autoencoderkl|kl-vae|vqvae|vqgan|vq_encoder|dcae/.test(text)) {
    return /enc|compress|quant|moment|posterior/.test(text) ? 'vae_encoder' : 'vae_decoder'
  }
  if (/timestep|sinusoid|noise_sched|sigma|noise_level/.test(text)) return 'timestep_schedule'
  if (/clip|text_enc|prompt_enc|t5_enc|cond_enc/.test(text) && node.opKind !== 'cross_attention') {
    return 'clip_text_encoder'
  }
  if (/down_block|down block|unet.*enc|unet.*down|conv_in/.test(text)) return 'unet_down'
  if (/mid_block|mid bottleneck|unet.*mid|bottleneck/.test(text)) return 'unet_bottleneck'
  if (/up_block|up block|skip.*concat|unet.*up|unet.*dec/.test(text)) return 'unet_up'
  if (/mmdit|dit|adaln|denoising_step|flow_step/.test(text) && (node.opKind === 'attention' || node.opKind === 'renderer' || node.opKind === 'sampler')) {
    return 'dit_block'
  }
  if (node.opKind === 'moe' || /mixture of experts|\bmoe\b|router|sparse expert/.test(text)) return 'moe_router'
  if (node.opKind === 'cross_attention' || /cross-attn|cross_attn|cross attention/.test(text)) return 'cross_attention'
  if (node.opKind === 'ssm' || /mamba|ssm|state space|hyena|s4|s5|retnet/.test(text)) return 'ssm_scan'
  if (/deltanet|xlstm|rwkv|linear.*attn|gla|gated linear/.test(text)) return 'linear_rnn'
  if (/rvq|codebook|quantiz|vector quant|fsq/.test(text)) return 'rvq_codebook'
  if (/vocoder|hifigan|bigvgan|vocos|istft|waveform synth/.test(text)) return 'vocoder_synth'
  if (ir.domainFamily === 'audio' && (node.opKind === 'io' || node.opKind === 'embed' || /mel|stft|spectrogram|waveform|conformer/.test(text))) {
    return 'audio_frontend'
  }
  if (node.opKind === 'graph_mp' || ir.domainFamily === 'graph' || /message pass|gnn|gat|graph/.test(text)) {
    return 'graph_mp'
  }
  if (/tree|xgboost|lightgbm|catboost|random_forest|boosted|split/.test(text)) return 'tabular_tree'
  if (ir.domainFamily === 'tabular') return 'tabular_attn'
  if (ir.domainFamily === 'world_models' || /world|rollout|imagination|dynamics|dreamer|jepa/.test(text)) {
    return 'world_dynamics'
  }
  if (ir.domainFamily === 'robotics_control' || /action|policy|mpc|servo|trajectory|vla/.test(text)) {
    return 'action_policy'
  }
  if (ir.domainFamily === 'spatial_3d' || /splat|nerf|voxel|point_cloud|mesh|occupancy|gauss/.test(text)) {
    return 'spatial_3d'
  }
  if (ir.domainFamily === 'science_physics' || ir.domainFamily === 'bio_omics' || /fourier|fno|pde|pairformer|evoformer|msa|protein|dna|rna|quantum/.test(text)) {
    return 'scientific_field'
  }
  if (node.opKind === 'conv' || /conv|resnet|resblock|downsample|pyramid/.test(text)) return 'conv_pyramid'
  if (node.opKind === 'attention') return 'attention_block'
  if (node.opKind === 'rnn') return 'linear_rnn'
  if (node.opKind === 'head' || node.opKind === 'pool' || node.opKind === 'renderer') return 'task_head'
  if (node.opKind === 'embed' || node.opKind === 'io') return 'token_embed'
  return 'attention_block'
}

const COMPONENT_BLUEPRINTS: Record<ComponentKind, SubStepBlueprint[]> = {
  token_embed: [
    {
      suffix: 'tokenize',
      title: node => `${node.label}: Input Piece Tokenization`,
      headline: () => 'Split sequence into vocabulary tokens or discrete IDs',
      body: (_node, ir) => [
        `Raw sequence text or discrete input frames enter ${ir.subfamilyTitle} and map onto fixed integer vocabulary indices.`,
        'Every token position becomes one column carried down the sequence stack.',
      ],
      legend: [{ role: 'io', text: 'Tile strip mapping each input piece to its integer ID.' }],
      formula: () => 'ids = Tokenize(input) in Z^{B x S}',
      shape: () => '[B, S] (int64 IDs)',
      role: 'tokenizer',
      animKind: 'tokens',
      visualKind: 'tokens',
      tensorPatterns: ['embed_tokens', 'word_embeddings', 'wte'],
    },
    {
      suffix: 'embed_lookup',
      title: (node, H) => `${node.label}: Learned Embedding Lookup (D=${fmt(H)})`,
      headline: (_n, H) => `Copy one ${fmt(H)}-wide learned vector per sequence index`,
      body: (node, _ir, H) => [
        `${node.summary}`,
        `Each integer ID indexes a row in embedding matrix W_E of width ${fmt(H)}, forming the initial tensor stream.`,
      ],
      legend: [
        { role: 'weight', text: 'Blue W_E learned vocabulary embedding table.' },
        { role: 'act', text: 'Green sequence vectors filling token by token.' },
      ],
      analogy: 'Like looking up every numbered word in a dictionary where each entry holds a dense vector of features.',
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'weights',
      animKind: 'embed',
      visualKind: 'embed',
      tensorPatterns: ['embeddings', 'embed_tokens', 'wte'],
    },
    {
      suffix: 'pos_signal',
      title: node => `${node.label}: Position / Coordinate Injection`,
      headline: () => 'Attach sequence ordering or segment coordinates to vectors',
      body: () => [
        'Sequence order, relative distance offsets, segment/memory IDs, or structural coordinates are folded into the activation stream before downstream mixing layers.',
      ],
      legend: [{ role: 'agg', text: 'Amber positional or structural coordinate signal added per position.' }],
      formula: () => 'H_0 = Embed(ids) + PosOrCoordSignal(pos)',
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'norm',
      visualKind: 'rope',
    },
  ],

  clip_text_encoder: [
    {
      suffix: 'tokenize',
      title: node => `${node.label}: Prompt Tokenization`,
      headline: () => 'Split prompt text into conditioning token IDs',
      body: (_node, ir) => [
        `The prompt string is segmented by the BPE tokenizer into integer token IDs with vocabulary padding up to the context length.`,
        `In ${ir.subfamilyTitle}, these tokens stay fixed across every downstream forward or denoising step so conditioning embeddings are computed once.`,
      ],
      legend: [
        { role: 'io', text: 'Token tiles mapped into fixed integer vocabulary IDs.' },
      ],
      analogy: 'Like turning a written brief into numbered blueprint codes before sending it to the factory floor.',
      formula: () => 'ids = BPE_Tokenize(prompt) in Z^{B x N_ctx}',
      shape: () => '[B, 77] (int64 token IDs)',
      role: 'tokenizer',
      animKind: 'tokens',
      visualKind: 'tokens',
      tensorPatterns: ['token_embedding', 'embeddings\\.word_embeddings'],
    },
    {
      suffix: 'text_attn',
      title: (node, H) => `${node.label}: Causal Text Self-Attention (D=${fmt(H)})`,
      headline: (_n, H) => `Contextualize prompt words across width ${fmt(H)}`,
      body: (node, _ir, H, L) => [
        `The text encoder runs ${node.repeatCount > 1 ? node.repeatCount : L} Transformer blocks of masked self-attention and MLP layers over the ${fmt(H)}-wide embeddings.`,
        `Each word absorbs modifiers around it (for example binding color adjectives to nouns) before exporting hidden states as Keys and Values.`,
      ],
      legend: [
        { role: 'weight', text: 'Blue CLIP/Text Transformer attention & MLP projection weights.' },
        { role: 'act', text: 'Green contextualized prompt vectors fed to cross-attention.' },
      ],
      formula: () => 'H_txt = TextTransformer(E[ids] + P_pos)',
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'softmax',
      visualKind: 'softmax',
      previewKind: 'causal',
      tensorPatterns: ['text_encoder', 'cond_stage_model', 'encoder\\.layers'],
    },
    {
      suffix: 'pooled_cond',
      title: node => `${node.label}: Pooled Context & Micro-Conditioning`,
      headline: () => 'Concatenate hidden states and pooled style vector',
      body: (node, _ir, H) => [
        `${node.summary}`,
        `Full per-token sequences drive spatial cross-attention, while the [EOS] pooled vector joins resolution/crop micro-embeddings and timestep signals into a ${fmt(H)}-aligned global bias.`,
      ],
      legend: [
        { role: 'adapter', text: 'Pink conditioning vector injected globally into residual blocks.' },
      ],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'adapter',
      animKind: 'merger',
      visualKind: 'adaln_mod',
      tensorPatterns: ['text_projection', 'add_embedding'],
    },
  ],

  timestep_schedule: [
    {
      suffix: 'sinusoid',
      title: node => `${node.label}: Sinusoidal Timestep Frequencies`,
      headline: () => 'Encode scalar noise step t as multi-frequency sin/cos waves',
      body: () => [
        'Each diffusion/flow iteration feeds a single scalar timestep t in [0, T]. Because scalars alone lack expressivity, sinusoidal positional frequencies map t across logarithmically spaced wavelengths.',
        'High frequencies let the network tell fine final polish steps apart from coarse early layout steps.',
      ],
      legend: [{ role: 'act', text: 'Sine and cosine frequency vector representing current noise level t.' }],
      analogy: 'Like reading both the hour hand and second hand on a clock so you know both coarse progress and tiny final ticks.',
      formula: () => 'phi(t) = [cos(t * omega_k), sin(t * omega_k)]_{k=1..D/2}',
      shape: (_n, H) => `[B, ${Math.min(1280, Math.max(256, H))}]`,
      role: 'input',
      animKind: 'rope',
      visualKind: 'denoising_loop',
      tensorPatterns: ['time_proj', 'time_embed'],
    },
    {
      suffix: 'time_mlp',
      title: node => `${node.label}: Timestep Projection MLP`,
      headline: () => 'Transform frequency wave into channel scale and shift signals',
      body: (node, _ir, H) => [
        `${node.summary}`,
        `A two-layer SiLU MLP transforms the sinusoidal basis into embedding vector t_emb of width ~${fmt(H * 4)} so every ResNet or AdaLN-Zero block can adjust normalization gain and shift for step t.`,
      ],
      legend: [
        { role: 'weight', text: 'Blue time_embedding linear projections.' },
        { role: 'agg', text: 'Amber modulation vector broadcasted into every residual block.' },
      ],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'weights',
      animKind: 'swiglu',
      visualKind: 'adaln_mod',
      tensorPatterns: ['time_embedding', 'time_mlp'],
    },
  ],

  vae_encoder: [
    {
      suffix: 'vae_conv_down',
      title: node => `${node.label}: ConvIn & Downsample Pyramid`,
      headline: () => 'Compress pixel space (H x W x 3) into spatial latent grid',
      body: () => [
        'A 3x3 input convolution expands raw RGB pixels into dense spatial feature channels, followed by stacked GroupNorm + SiLU ResNet blocks.',
        'Strided 2x2 downsampling stages compress spatial height and width by 8x (e.g., 1024x1024 -> 128x128) while preserving semantic structure.',
      ],
      legend: [
        { role: 'vision', text: 'Purple spatial convolution filters scanning neighboring pixels.' },
        { role: 'act', text: 'Green compressed spatial feature maps.' },
      ],
      analogy: 'Like zooming out an architectural floor plan until fine wallpaper texture disappears and only room geometry remains.',
      formula: () => 'h_enc = DownBlocks(GroupNorm_SiLU(ConvIn(x_img)))',
      shape: () => '[B, 512, H/8, W/8]',
      role: 'vision',
      animKind: 'patchify',
      visualKind: 'vae_spatial',
      tensorPatterns: ['vae\\.encoder', 'encoder\\.conv_in', 'encoder\\.down_blocks'],
    },
    {
      suffix: 'vae_mid_attn',
      title: node => `${node.label}: Bottleneck Self-Attention`,
      headline: () => 'Exchange global spatial context across compressed feature patches',
      body: () => [
        'At the lowest spatial resolution inside the VAE encoder, global spatial self-attention links distant regions of the image.',
        'This ensures global lighting, object boundaries, and color harmony remain consistent before sampling.',
      ],
      legend: [{ role: 'weight', text: 'Bottleneck attention matrices correlating spatial grid locations.' }],
      formula: () => 'h_mid = h + Attn(GroupNorm(h))',
      shape: () => '[B, H*W/64, 512]',
      role: 'activation',
      animKind: 'softmax',
      visualKind: 'softmax',
      previewKind: 'bidirectional',
      tensorPatterns: ['encoder\\.mid_block'],
    },
    {
      suffix: 'vae_reparam',
      title: node => `${node.label}: Gaussian Moments & Reparameterization`,
      headline: () => 'Predict mean (mu), log-variance, and sample latent code z_0',
      body: () => [
        'The final encoder conv outputs 2*C_latent channels split cleanly into mean mu and log-variance log(sigma^2).',
        'Using the reparameterization trick z = mu + exp(0.5 * logvar) * eps (eps ~ N(0, I)), stochastic noise is injected smoothly while keeping gradients differentiable.',
      ],
      legend: [
        { role: 'agg', text: 'Amber Gaussian (mu, sigma) parameter distribution.' },
        { role: 'act', text: 'Green latent tensor z_0 passed to downstream backbone or decoder.' },
      ],
      analogy: 'Instead of memorizing one rigid coordinate per image, the encoder defines a smooth probabilistic cloud centered at mu.',
      formula: () => '[mu, logvar] = Split(Conv_quant(h_mid)), z_0 = scale * (mu + exp(0.5*logvar) * eps)',
      shape: node => node.shapeStr,
      role: 'adapter',
      animKind: 'norm',
      visualKind: 'vae_reparam',
      tensorPatterns: ['quant_conv', 'conv_norm_out'],
    },
  ],

  vae_decoder: [
    {
      suffix: 'vae_post_quant',
      title: node => `${node.label}: Post-Quant Conv & Mid Attention`,
      headline: () => 'Unscale denoised latent z_0 back into decoder feature channels',
      body: () => [
        'Latents z_0 ([B, 4 or 16, H/8, W/8]) are rescaled by the VAE scale factor and passed through post_quant_conv into 512-channel spatial features.',
        'A mid-block ResNet + spatial self-attention stage restores global spatial coherence across the entire image grid before upsampling.',
      ],
      legend: [
        { role: 'act', text: 'Green denoised latent grid z_0.' },
        { role: 'vision', text: 'Purple spatial post-quant and self-attention weights.' },
      ],
      analogy: 'Unpacking a compact ZIP blueprint back onto a wide drafting desk before painting in textures.',
      formula: () => 'h_mid = MidBlock(PostQuantConv(z_0 / scale_factor))',
      shape: () => '[B, 512, H/8, W/8]',
      role: 'vision',
      animKind: 'patchify',
      visualKind: 'vae_reparam',
      tensorPatterns: ['post_quant_conv', 'decoder\\.mid_block'],
    },
    {
      suffix: 'vae_upsample_pyramid',
      title: node => `${node.label}: Multi-Scale Up-Block ResNet Pyramid`,
      headline: () => 'Upsample spatial grid 8x from H/8 back to full image resolution',
      body: () => [
        'Repeated stages alternate nearest-neighbor 2x spatial interpolation with 3x3 convolutions, GroupNorm, and SiLU ResNet blocks.',
        'At each scale (H/8 -> H/4 -> H/2 -> H), channel width steps down while spatial pixel count quadruples, reconstructing crisp edges and fine textures.',
      ],
      legend: [
        { role: 'vision', text: 'Purple upsampling ResNet blocks expanding H/8 -> H/4 -> H/2 -> H.' },
        { role: 'act', text: 'Green expanding high-resolution spatial feature map.' },
      ],
      formula: () => 'h_{s+1} = ResBlocks(Conv3x3(NearestUpsample_2x(h_s)))',
      shape: () => '[B, 128, H, W]',
      role: 'vision',
      animKind: 'patchify',
      visualKind: 'vae_spatial',
      isCascade: true,
      layerWords: ['VAE Up-Stage', 'VAE Up-Stage'],
      tensorPatterns: ['decoder\\.up_blocks', 'vae\\.decoder'],
    },
    {
      suffix: 'vae_rgb_out',
      title: node => `${node.label}: GroupNorm + ConvOut Pixel Synthesis`,
      headline: () => 'Project final spatial features into RGB pixels',
      body: (node) => [
        `${node.summary}`,
        'Final GroupNorm + SiLU activations feed a 3x3 ConvOut projection down to 3 RGB color channels (or audio waveform frames), clamped to [-1, 1] for display.',
      ],
      legend: [
        { role: 'weight', text: 'Blue 3x3 ConvOut RGB projection kernel.' },
        { role: 'io', text: 'Rendered pixel image [B, 3, H, W].' },
      ],
      formula: () => 'x_hat = ConvOut_3x3(SiLU(GroupNorm(h_final))) in R^{B x 3 x H x W}',
      shape: node => node.shapeStr,
      role: 'output',
      animKind: 'logits',
      visualKind: 'vae_spatial',
      tensorPatterns: ['decoder\\.conv_out', 'decoder\\.conv_norm_out'],
    },
  ],

  unet_down: [
    {
      suffix: 'conv_in',
      title: node => `${node.label}: Noisy Latent Stem (ConvIn 3x3)`,
      headline: () => 'Lift 4-channel noisy latent z_t into initial U-Net feature width',
      body: () => [
        'Every denoising step starts from noisy latent z_t of shape [B, 4, H/8, W/8] (16 channels for Flux/SD3).',
        'A single 3x3 conv_in layer lifts 4 channels into the base model width (320 channels in SDXL) while preserving every spatial coordinate.',
      ],
      legend: [
        { role: 'act', text: 'Green noisy latent z_t at step t.' },
        { role: 'vision', text: 'Purple 3x3 spatial convolution stem.' },
      ],
      formula: () => 'h_0 = Conv2d_3x3(z_t) in R^{B x C_0 x H/8 x W/8}',
      shape: () => '[B, 320, H/8, W/8]',
      role: 'vision',
      animKind: 'patchify',
      visualKind: 'conv_scan',
      tensorPatterns: ['conv_in'],
    },
    {
      suffix: 'down_resblock',
      title: node => `${node.label}: AdaGN Time-Conditioned ResNet Blocks`,
      headline: () => 'Inject timestep scale/shift and emit high-res skip features',
      body: () => [
        'GroupNorm standardizes channel groups, and timestep embedding t_emb injects per-channel scale and shift so residual convolutions behave differently at high vs low noise levels.',
        'Residual outputs are saved onto the skip connection stack before every 2x spatial downsample so fine edges are never lost.',
      ],
      legend: [
        { role: 'agg', text: 'Amber GroupNorm + timestep modulation scale/shift.' },
        { role: 'act', text: 'Green skip activations queued for U-Net decoder concatenation.' },
      ],
      formula: () => 'h = h_skip + Conv2(SiLU(GN(Conv1(h)) * (1 + scale(t)) + shift(t)))',
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'norm',
      visualKind: 'adaln_mod',
      tensorPatterns: ['down_blocks\\..*resnets'],
    },
    {
      suffix: 'down_cross_attn',
      title: node => `${node.label}: Spatial Self-Attn & Prompt Cross-Attn`,
      headline: () => 'Spatial latent tokens attend to CLIP prompt words',
      body: () => [
        'Each 2D spatial position is flattened into a token query Q_img, attending first to other image pixels (spatial self-attention) and then cross-attending to CLIP prompt keys and values K_txt, V_txt.',
        'This binds words like "sunset" or "red hat" directly onto exact 2D regions inside the latent feature grid.',
      ],
      legend: [
        { role: 'weight', text: 'Blue Q/K/V cross-attention projection matrices.' },
        { role: 'adapter', text: 'Pink CLIP prompt conditioning attending onto spatial queries.' },
      ],
      analogy: 'Like each pixel asking every word in the prompt: "Am I supposed to paint part of you right here?"',
      formula: () => 'Z = Softmax((Q_img * K_txt^T) / sqrt(d_k)) * V_txt',
      shape: () => '[B, H_s*W_s, C_s]',
      role: 'activation',
      animKind: 'softmax',
      visualKind: 'softmax',
      previewKind: 'cross_attention',
      tensorPatterns: ['down_blocks\\..*attentions', 'transformer_blocks'],
    },
    {
      suffix: 'down_cascade',
      title: node => `${node.label}: Multi-Scale Downsample Sweep`,
      headline: node => `Sweep across ${Math.max(1, node.repeatCount)} encoder resolution stages`,
      body: (node) => [
        `${node.summary}`,
        `Each downsample resolution (H/8 -> H/16 -> H/32) doubles or preserves channel depth while storing high-resolution skip tensors on the U-Net bridge.`,
      ],
      legend: [{ role: 'act', text: 'Progressive multi-scale encoder compression emitting skip rails.' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'aggregate',
      animKind: 'patchify',
      visualKind: 'unet_skip',
      isCascade: true,
      layerWords: ['Down Stage', 'Down Stage'],
      tensorPatterns: ['down_blocks\\.'],
    },
  ],

  unet_bottleneck: [
    {
      suffix: 'mid_res',
      title: node => `${node.label}: Bottleneck Time ResBlock`,
      headline: () => 'Refine lowest-resolution semantic layout at U-turn',
      body: () => [
        'At the narrowest, deepest point of the U-Net (highest channel width, smallest H x W), residual convolutions combine global composition with timestep t_emb.',
      ],
      legend: [{ role: 'weight', text: 'Deepest bottleneck 3x3 convolutions (1280ch in SDXL).' }],
      formula: () => 'h_mid = h + Conv_mid2(SiLU(GN(Conv_mid1(h) + proj(t_emb))))',
      shape: node => node.shapeStr,
      role: 'weights',
      animKind: 'swiglu',
      visualKind: 'conv_scan',
      tensorPatterns: ['mid_block\\.resnets'],
    },
    {
      suffix: 'mid_xattn',
      title: node => `${node.label}: Bottleneck Spatial Cross-Attention`,
      headline: () => 'Synchronize whole-canvas semantics with prompt embeddings',
      body: (node) => [
        `${node.summary}`,
        'Because the grid is small here, full spatial self-attention + prompt cross-attention is cheap and coordinates global object relationships across the entire image.',
      ],
      legend: [{ role: 'adapter', text: 'Cross-attention matrix aligning global layout with prompt semantics.' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'softmax',
      visualKind: 'softmax',
      previewKind: 'cross_attention',
      tensorPatterns: ['mid_block\\.attentions'],
    },
  ],

  unet_up: [
    {
      suffix: 'skip_concat',
      title: node => `${node.label}: Encoder-Decoder Skip Concatenation`,
      headline: () => 'Merge high-resolution encoder skip channels with decoder features',
      body: () => [
        'Each U-Net up-stage pops its paired skip activation tensor saved during downsampling and concatenates it along the channel axis.',
        'Skip connections prevent fine spatial detail from being washed out at the bottleneck.',
      ],
      legend: [
        { role: 'adapter', text: 'Pink skip connection bridging encoder stage s directly into decoder stage s.' },
        { role: 'act', text: 'Green channel-concatenated feature tensor.' },
      ],
      analogy: 'Like tracing fine outlines over a light-table copy of the original sketch while painting in the colors.',
      formula: () => 'h_cat = Concat(h_up, h_down_skip, dim=C)',
      shape: () => '[B, 2*C_s, H/2^s, W/2^s]',
      role: 'adapter',
      animKind: 'merger',
      visualKind: 'unet_skip',
      tensorPatterns: ['up_blocks\\.'],
    },
    {
      suffix: 'up_attn',
      title: node => `${node.label}: Up-Block ResNet + Cross-Attention`,
      headline: () => 'Refine upsampled textures conditioned on text and timestep',
      body: () => [
        'Time-conditioned ResBlocks reduce the doubled concatenated channel width, followed by spatial self- and cross-attention to refine fine object details.',
        'Upsample convolutions then double H and W before moving up one scale.',
      ],
      legend: [{ role: 'weight', text: 'Decoder up-block ResNet + spatial cross-attention blocks.' }],
      formula: () => 'h_up^s = Upsample2x(CrossAttn(ResBlock(h_cat, t_emb), c_txt))',
      shape: () => '[B, C_0, H/8, W/8]',
      role: 'weights',
      animKind: 'softmax',
      visualKind: 'softmax',
      previewKind: 'cross_attention',
      tensorPatterns: ['up_blocks\\..*attentions', 'up_blocks\\..*resnets'],
    },
    {
      suffix: 'noise_pred_cfg',
      title: node => `${node.label}: Noise Prediction & Classifier-Free Guidance`,
      headline: () => 'Steer predicted noise away from unconditional baseline',
      body: () => [
        'A final ConvOut projects features back to 4 latent noise channels. Under Classifier-Free Guidance (CFG), two passes (unconditional + prompted) are combined with guidance scale w.',
        'The guided residual eps_hat subtracts structured noise along the scheduler step size.',
      ],
      legend: [{ role: 'agg', text: 'Amber CFG weighted difference steering toward the text prompt.' }],
      formula: () => 'eps_hat = eps_uncond + w * (eps_cond - eps_uncond)',
      shape: () => '[B, 4, H/8, W/8]',
      role: 'aggregate',
      animKind: 'residual',
      visualKind: 'denoising_loop',
      tensorPatterns: ['conv_out'],
    },
    {
      suffix: 'denoise_loop',
      title: node => `${node.label}: Iterative Denoising Schedule Loop`,
      headline: () => 'Repeat U-Net denoising across T scheduler steps (t = T -> 0)',
      body: (node) => [
        `${node.summary}`,
        'Across 20-50 Euler/DPM-Solver denoising iterations, pure Gaussian noise z_T sharpens step-by-step: early high-noise steps settle global composition while late low-noise steps add crisp edges before passing clean latent z_0 to the VAE decoder.',
      ],
      legend: [{ role: 'act', text: 'Green latent z_t progressively clearing from pure noise into clean structure.' }],
      analogy: 'Like a sculptor carving coarse mass first and switching to fine sandpaper on the final passes.',
      formula: () => 'z_{t-1} = Step_Scheduler(z_t, eps_hat_t, sigma_t) for t = T .. 1 -> z_0',
      shape: node => node.shapeStr,
      role: 'vision',
      animKind: 'residual',
      visualKind: 'denoising_loop',
      isCascade: true,
      layerWords: ['Denoise Step', 'Denoise Step'],
      tensorPatterns: ['unet', 'conv_out'],
    },
  ],

  dit_block: [
    {
      suffix: 'dit_patch',
      title: node => `${node.label}: Latent Patchify + 2D/3D RoPE`,
      headline: () => 'Flatten spatial/video latents into patch tokens with rotary coords',
      body: () => [
        'Instead of 2D U-Net skip pyramids, Diffusion Transformers patchify VAE latents directly into a unified token sequence.',
        '2D or 3D Rotary Position Embeddings (RoPE) preserve aspect ratios and temporal frame coordinates natively.',
      ],
      legend: [{ role: 'vision', text: 'Purple latent patch projection + rotary coordinate grid.' }],
      formula: () => 'X_0 = PatchEmbed(z_t) in R^{B x N_lat x D}',
      shape: node => node.shapeStr,
      role: 'vision',
      animKind: 'patchify',
      visualKind: 'patchify',
      tensorPatterns: ['pos_embed', 'x_embedder', 'patch_embed'],
    },
    {
      suffix: 'dit_adaln',
      title: node => `${node.label}: AdaLN-Zero Scale, Shift & Gate`,
      headline: () => 'Modulate LayerNorm and residual gates directly from timestep t_emb',
      body: () => [
        'Each DiT block predicts 6 modulation vectors (shift/scale/gate for Attention and FFN) from the timestep + pooled text vector.',
        'Zero-initializing the residual gate alpha makes deep DiT blocks start near identity for stable flow-matching training.',
      ],
      legend: [{ role: 'agg', text: 'Amber (gamma, beta, alpha) modulation signals scaling token norms.' }],
      formula: () => 'x_mod = LayerNorm(x) * (1 + gamma(t)) + beta(t), out = x + alpha(t) * f(x_mod)',
      shape: node => node.shapeStr,
      role: 'aggregate',
      animKind: 'norm',
      visualKind: 'adaln_mod',
      tensorPatterns: ['norm1', 'adaLN_modulation'],
    },
    {
      suffix: 'dit_attn',
      title: node => `${node.label}: Joint / Cross-Modal DiT Attention`,
      headline: () => 'Jointly attend across latent patches and conditioning text tokens',
      body: () => [
        'MMDiT / DiT attention lets visual latent tokens and text prompt tokens communicate bidirectionally (with modality-specific QKV projections in dual-stream blocks).',
      ],
      legend: [{ role: 'weight', text: 'Blue joint or dual-stream attention Q/K/V weights.' }],
      formula: () => 'Attn([Q_img; Q_txt], [K_img; K_txt], [V_img; V_txt])',
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'softmax',
      visualKind: 'softmax',
      previewKind: 'bidirectional',
      tensorPatterns: ['attn', 'double_blocks', 'single_blocks'],
    },
    {
      suffix: 'dit_cascade',
      title: node => `${node.label}: Deep DiT Block Stack & Flow Denoising`,
      headline: node => `Sweep across ${Math.max(1, node.repeatCount)} DiT blocks & velocity steps`,
      body: (node) => [
        `${node.summary}`,
        'Repeating stacked DiT blocks predict the rectified-flow velocity v_theta(z_t, t), integrating cleanly along straight trajectories z_{t-dt} = z_t - dt * v_theta to yield clean latents.',
      ],
      legend: [{ role: 'act', text: 'Green latent trajectory integrating velocity across DiT depth & time.' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'weights',
      animKind: 'swiglu',
      visualKind: 'denoising_loop',
      isCascade: true,
      layerWords: ['DiT Block', 'DiT Block'],
      tensorPatterns: ['blocks\\.', 'transformer_blocks'],
    },
  ],

  conv_pyramid: [
    {
      suffix: 'conv_stem',
      title: node => `${node.label}: Spatial / Temporal Convolution Stem`,
      headline: () => 'Extract local edges and patterns with sliding conv kernels',
      body: () => [
        'Sliding learned filter kernels (3x3, 5x5, or 7x7 depthwise) sweep across spatial/temporal positions to detect oriented edges, textures, and local gradients.',
      ],
      legend: [{ role: 'vision', text: 'Purple sliding convolution receptive field computing local dot products.' }],
      formula: () => 'y[p] = sum_{k in K} W[k] * x[p + k] + b',
      shape: node => node.shapeStr,
      role: 'vision',
      animKind: 'patchify',
      visualKind: 'conv_scan',
      tensorPatterns: ['conv', 'stem', 'downsample'],
    },
    {
      suffix: 'conv_res',
      title: node => `${node.label}: Depthwise / Bottleneck Residual Blocks`,
      headline: () => 'Mix channels pointwise and add skip residual across pyramid scales',
      body: (node) => [
        `${node.summary}`,
        'Each scale expands channels via 1x1 convolutions (or inverted bottleneck), applies GroupNorm/LayerNorm + SiLU/GELU, and adds the skip residual back cleanly.',
      ],
      legend: [{ role: 'act', text: 'Green pyramidal feature activations flowing across scales.' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'residual',
      visualKind: 'layer_stack',
      isCascade: true,
      layerWords: ['Conv Block', 'Conv Block'],
      tensorPatterns: ['stages', 'layers', 'blocks'],
    },
    {
      suffix: 'conv_pool',
      title: node => `${node.label}: Multi-Scale Feature Aggregation`,
      headline: () => 'Pool spatial grids into compact semantic representation',
      body: () => [
        'Global average pooling or pyramidal feature concatenation compresses high-level semantic channels for downstream prediction heads.',
      ],
      legend: [{ role: 'agg', text: 'Amber channel-pooled summary vector.' }],
      formula: () => 'z_pool = Mean_{h, w}(h_final[b, :, h, w])',
      shape: node => node.shapeStr,
      role: 'aggregate',
      animKind: 'norm',
      visualKind: 'norm',
    },
  ],

  ssm_scan: [
    {
      suffix: 'ssm_inproj',
      title: node => `${node.label}: In-Projection Split (Value x + Gate z)`,
      headline: () => 'Split normalized input into scan branch x and multiplicative gate z',
      body: () => [
        'An input linear projection lifts hidden state D into two parallel inner branches: a main sequence path x processed by Conv1D + SSM scan, and a smooth SiLU gate branch z.',
      ],
      legend: [{ role: 'weight', text: 'Blue in_proj linear matrix producing [x, z].' }],
      formula: () => '[x, z] = Split(W_in * Norm(h))',
      shape: node => node.shapeStr,
      role: 'weights',
      animKind: 'qkv',
      visualKind: 'qkv',
      tensorPatterns: ['in_proj'],
    },
    {
      suffix: 'ssm_conv1d',
      title: node => `${node.label}: Short Causal Depthwise Conv1D`,
      headline: () => 'Mix local K=4 neighboring tokens before recurrent state update',
      body: () => [
        'A fast depthwise 1D causal convolution mixes the current token with its immediate K-1 predecessors so n-gram boundaries enter the state scan cleanly.',
      ],
      legend: [{ role: 'vision', text: 'Purple causal 1D sliding window mixing recent positions.' }],
      formula: () => 'x_conv = SiLU(CausalConv1d(x, k=4))',
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'patchify',
      visualKind: 'conv_scan',
      tensorPatterns: ['conv1d'],
    },
    {
      suffix: 'ssm_select',
      title: node => `${node.label}: Selective Recurrent Scan (A_bar, B_bar, C)`,
      headline: () => 'Selectively update O(N) recurrent hidden state h_t token by token',
      body: (node) => [
        `${node.summary}`,
        'Step size Delta_t, input matrix B_t, and readout C_t are projected dynamically from x_conv, allowing each token to remember critical context or forget irrelevant noise in O(N) linear time without a KV cache.',
      ],
      legend: [{ role: 'agg', text: 'Amber evolving recurrent state h_t compressed across sequence length.' }],
      analogy: 'Like taking structured running notes in a fixed-size notepad instead of keeping a copy of every earlier page.',
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'aggregate',
      animKind: 'rope',
      visualKind: 'ssm_scan',
      isCascade: true,
      layerWords: ['SSM Block', 'SSM Block'],
      tensorPatterns: ['A_log', 'dt_proj', 'x_proj'],
    },
    {
      suffix: 'ssm_outgate',
      title: node => `${node.label}: SiLU Gated Output & Residual Add`,
      headline: () => 'Multiply scan state by gate z and project back to residual stream',
      body: () => [
        'Elementwise gating y * SiLU(z) filters out irrelevant channels before out_proj returns the vector to the residual stream.',
      ],
      legend: [{ role: 'act', text: 'Green gated SSM output merged into residual stream.' }],
      formula: () => 'h_next = h + W_out * (y_scan (*) SiLU(z))',
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'residual',
      visualKind: 'residual',
      tensorPatterns: ['out_proj'],
    },
  ],

  linear_rnn: [
    {
      suffix: 'lrnn_proj',
      title: node => `${node.label}: Input / Forget-Gate Projections`,
      headline: () => 'Project sequence vectors alongside data-dependent forget & update gates',
      body: () => [
        'Unlike quadratic softmax attention, linear-time recurrence computes Q/K/V or cell gates directly from normalized hidden states.',
      ],
      legend: [{ role: 'weight', text: 'Blue Q/K/V and recurrent gate projection weights.' }],
      formula: () => 'q_t, k_t, v_t, alpha_t = Projections(Norm(h_t))',
      shape: node => node.shapeStr,
      role: 'weights',
      animKind: 'qkv',
      visualKind: 'qkv',
      tensorPatterns: ['q_proj', 'k_proj', 'v_proj', 'g_proj', 'weight_ih'],
    },
    {
      suffix: 'lrnn_state',
      title: node => `${node.label}: Associative Matrix / Recurrent State Update`,
      headline: () => 'Accumulate recurrent hidden state h_t / S_t in linear time',
      body: (node) => [
        `${node.summary}`,
        'The recurrent memory updates token-by-token (h_t = f_t * h_{t-1} + i_t * z_t or S_t = alpha_t * S_{t-1} + k_t * v_t^T), keeping inference memory constant O(1) per step.',
      ],
      legend: [{ role: 'agg', text: 'Amber constant-size recurrent memory updating across sequence steps.' }],
      analogy: 'Like updating a live summary ledger at every new entry instead of rereading the whole archive.',
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'aggregate',
      animKind: 'rope',
      visualKind: 'ssm_scan',
      tensorPatterns: ['o_proj', 'decay', 'weight_hh'],
    },
    {
      suffix: 'lrnn_stack',
      title: node => `${node.label}: Output Gate & Recurrent Stack Sweep`,
      headline: node => `Gate output and sweep ${Math.max(1, node.repeatCount)} stacked recurrent layers`,
      body: (node) => [
        'Multiplicative output gating filters recalled memory features before projecting back to residual width.',
        node.repeatCount > 1 ? `This recurrent mixer stacks across ${node.repeatCount} independent layers.` : 'Signals advance to the prediction head.',
      ],
      legend: [{ role: 'act', text: 'Green gated recurrent activations passing down residual depth.' }],
      formula: () => 'y = h + W_out * (gate (*) StateReadout)',
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'residual',
      visualKind: 'layer_stack',
      isCascade: true,
      layerWords: ['Recurrent Layer', 'Recurrent Layer'],
      tensorPatterns: ['o_proj', 'out_proj'],
    },
  ],

  attention_block: [
    {
      suffix: 'attn_norm',
      title: node => `${node.label}: Input Normalization`,
      headline: (_n, H) => `Standardize ${fmt(H)}-wide activation vectors before projection`,
      body: (_n, _ir, H) => [
        `LayerNorm or RMSNorm scales every vector across width ${fmt(H)} so attention and MLP gradients remain bounded across deep layers.`,
      ],
      legend: [{ role: 'agg', text: 'Amber normalized stream vectors.' }],
      formula: () => 'x_norm = Norm(x) * gamma',
      shape: node => node.shapeStr,
      role: 'aggregate',
      animKind: 'norm',
      visualKind: 'norm',
    },
    {
      suffix: 'attn_qkv',
      title: node => `${node.label}: Q, K, V & Structural Projections`,
      headline: () => 'Project normalized states into Query, Key, and Value spaces',
      body: (node) => [
        `${node.summary}`,
        'Learned projection matrices split representations into parallel attention heads so different heads specialize on local patterns, syntax, or global dependencies.',
      ],
      legend: [{ role: 'weight', text: 'Blue Q, K, V linear projection weights.' }],
      formula: () => 'Q = x*W_q, K = x*W_k, V = x*W_v',
      shape: node => node.shapeStr,
      role: 'weights',
      animKind: 'qkv',
      visualKind: 'qkv',
      tensorPatterns: ['q_proj', 'k_proj', 'v_proj', 'qkv'],
    },
    {
      suffix: 'attn_softmax',
      title: node => `${node.label}: Attention Score Matrix & Aggregation`,
      headline: () => 'Compute scaled dot-product weights and aggregate V',
      body: (node) => [
        `Scaled Q . K^T scores pass through softmax (with ${node.previewKind.replace(/_/g, ' ')} eligibility) to weight Value vectors into context summaries.`,
      ],
      legend: [{ role: 'agg', text: 'Amber attention weight matrix showing active query-to-key focus.' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'softmax',
      visualKind: 'softmax',
      previewKind: undefined,
      tensorPatterns: ['attn', 'self_attn'],
    },
    {
      suffix: 'attn_ffn_stack',
      title: node => `${node.label}: MLP Transform & Block Stack Sweep`,
      headline: node => `Expand MLP and sweep ${Math.max(1, node.repeatCount)} stacked blocks`,
      body: (node, _ir, H) => [
        `Non-linear FFN transforms refine each vector independently around width ${fmt(H)} before residual addition.`,
        node.repeatCount > 1
          ? `This block repeats across ${node.repeatCount} independent layers, each with its own weights.`
          : 'Output feeds cleanly into the next architectural stage.',
      ],
      legend: [{ role: 'act', text: 'Green residual activations refining across stacked layers.' }],
      formula: () => 'y = x_mid + MLP(Norm(x_mid))',
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'swiglu',
      visualKind: 'layer_stack',
      isCascade: true,
      layerWords: ['Block', 'Block'],
      tensorPatterns: ['mlp', 'fc1', 'fc2', 'o_proj'],
    },
  ],

  cross_attention: [
    {
      suffix: 'xattn_proj',
      title: node => `${node.label}: Cross-Modal Q / K, V Projections`,
      headline: () => 'Build Queries from target stream and Keys/Values from conditioning stream',
      body: () => [
        'Unlike self-attention where Q, K, and V share one source, cross-attention pairs target-modality queries Q with conditioning-modality Keys and Values (such as prompt text, encoder memory, or visual features).',
      ],
      legend: [{ role: 'weight', text: 'Blue cross-attention W_q, W_k, W_v weights bridging modalities.' }],
      formula: () => 'Q = Norm(X_target)*W_q, K = Z_cond*W_k, V = Z_cond*W_v',
      shape: node => node.shapeStr,
      role: 'weights',
      animKind: 'qkv',
      visualKind: 'qkv',
      tensorPatterns: ['cross_attn', 'encoder_attn'],
    },
    {
      suffix: 'xattn_scores',
      title: node => `${node.label}: Cross-Modal Alignment Heatmap`,
      headline: () => 'Align every target token against relevant conditioning slots',
      body: (node) => [
        `${node.summary}`,
        'Softmax normalizes attention weights across conditioning tokens so every target element pulls focused context from the conditioning stream.',
      ],
      legend: [{ role: 'adapter', text: 'Pink cross-attention correspondence matrix across target and source.' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'adapter',
      animKind: 'softmax',
      visualKind: 'softmax',
      previewKind: 'cross_attention',
      tensorPatterns: ['cross_attn', 'attn2'],
    },
    {
      suffix: 'xattn_gate',
      title: node => `${node.label}: Output Projection & Residual Merge`,
      headline: () => 'Project retrieved cross-modal context back into target stream',
      body: () => [
        'The weighted value mixture passes through W_o (and optional tanh/scalar gating) before adding back into the target residual stream.',
      ],
      legend: [{ role: 'act', text: 'Green conditioned residual output ready for next stage.' }],
      formula: () => 'X_out = X_target + gate * (CrossCtx * W_o)',
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'residual',
      visualKind: 'residual',
      tensorPatterns: ['to_out'],
    },
  ],

  moe_router: [
    {
      suffix: 'moe_gate',
      title: node => `${node.label}: Sparse Router Top-K Gating`,
      headline: () => 'Score all experts and activate only top-K specialists per token',
      body: () => [
        'A lightweight router linear layer assigns scores across all N experts for every token independently, then Top-K masking keeps only the highest-scoring specialists active.',
      ],
      legend: [{ role: 'adapter', text: 'Amber router bars showing active expert specialization weights.' }],
      analogy: 'Like a triage desk sending each question only to the 2 most relevant specialists instead of convening all 64.',
      formula: () => 'p = TopK(Softmax(x * W_router), k)',
      shape: node => node.shapeStr,
      role: 'adapter',
      animKind: 'moe',
      visualKind: 'moe',
      tensorPatterns: ['router', 'gate\\.'],
    },
    {
      suffix: 'moe_experts',
      title: node => `${node.label}: Routed + Shared Expert MLPs`,
      headline: () => 'Execute sparse selected experts + shared dense paths in parallel',
      body: (node) => [
        `${node.summary}`,
        'Only active routed experts multiply the token vector (plus any always-on shared expert), yielding high total knowledge capacity with low active FLOPs.',
      ],
      legend: [{ role: 'weight', text: 'Blue active expert SwiGLU / FFN parameter slices.' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'weights',
      animKind: 'swiglu',
      visualKind: 'swiglu',
      tensorPatterns: ['experts'],
    },
    {
      suffix: 'moe_combine',
      title: node => `${node.label}: Weighted Expert Scatter & Residual`,
      headline: () => 'Recombine weighted expert outputs back to original token order',
      body: () => [
        'Active expert outputs are scaled by their normalized router probabilities and added back into the main residual stream.',
      ],
      legend: [{ role: 'act', text: 'Green recombined residual activations.' }],
      formula: () => 'y = x + sum_{e in TopK} p_e * Expert_e(x) + SharedExpert(x)',
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'residual',
      visualKind: 'residual',
    },
  ],

  audio_frontend: [
    {
      suffix: 'audio_stft',
      title: node => `${node.label}: Waveform Framing & Mel Spectrogram`,
      headline: () => 'Convert continuous 1D waveform into time-frequency spectrogram frames',
      body: () => [
        'Raw audio pressure samples are sliced into overlapping Hamming/Hann frames, transformed via STFT, and projected onto perceptual Mel frequency bins.',
        'Each time slice becomes a frequency spectrum vector suitable for 1D/2D convolutions or transformer patches.',
      ],
      legend: [
        { role: 'io', text: '1D waveform pressure trace across sample time.' },
        { role: 'vision', text: 'Time-frequency Mel spectrogram heatmap.' },
      ],
      analogy: 'Like turning an orchestra recording into sheet music bars showing pitch height across time.',
      formula: () => 'S_mel = log(MelFilterbank * |STFT(waveform)|^2 + eps)',
      shape: node => node.shapeStr,
      role: 'input',
      animKind: 'patchify',
      visualKind: 'waveform_spec',
      tensorPatterns: ['feature_extractor', 'conv1', 'subsampling'],
    },
    {
      suffix: 'audio_conv',
      title: node => `${node.label}: Causal / Strided Acoustic Conv Stem`,
      headline: () => 'Downsample high-rate audio frames into semantic acoustic tokens',
      body: (node) => [
        `${node.summary}`,
        'Strided Conv1D blocks compress high frame rates (e.g., 100 Hz spectrograms or 24 kHz waveforms) down to 12.5-50 Hz semantic/acoustic embeddings.',
      ],
      legend: [{ role: 'weight', text: 'Blue strided temporal Conv1D feature extractors.' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'vision',
      animKind: 'patchify',
      visualKind: 'conv_scan',
      tensorPatterns: ['feature_projection', 'encoder\\.conv'],
    },
    {
      suffix: 'audio_pos',
      title: node => `${node.label}: Subsampled Framing & Relative Pos Encoding`,
      headline: () => 'Add temporal positional structure to compressed acoustic frames',
      body: () => [
        'Compressed acoustic embeddings receive relative positional encodings, RoPE, or grouped conv-position embeddings so attention tracks syllable timing and prosodic phrasing.',
      ],
      legend: [{ role: 'act', text: 'Green temporally indexed acoustic frame stream.' }],
      formula: () => 'H_0 = LayerNorm(Proj(H_conv)) + RelPosEmb(t)',
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'rope',
      visualKind: 'rope',
      tensorPatterns: ['pos_conv_embed', 'embed_positions'],
    },
  ],

  rvq_codebook: [
    {
      suffix: 'rvq_lookup',
      title: node => `${node.label}: Multi-Level Residual Codebook Quantization`,
      headline: () => 'Approximate continuous audio vector across coarse-to-fine codebooks',
      body: (node) => [
        `${node.summary}`,
        'Level 1 matches the nearest semantic/coarse centroid e_1, then subtracts it (r_1 = z - e_1). Levels 2..Q repeatedly quantize the remaining acoustic residual error.',
      ],
      legend: [
        { role: 'agg', text: 'Amber stacked RVQ codebook levels refining residual precision.' },
        { role: 'act', text: 'Green quantized discrete code indices emitted per frame.' },
      ],
      analogy: 'Like describing a height first to the nearest foot, then remaining inches, then millimeters.',
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'adapter',
      animKind: 'moe',
      visualKind: 'rvq_codebook',
      isCascade: true,
      layerWords: ['RVQ Level', 'RVQ Level'],
      tensorPatterns: ['quantizer', 'codebook'],
    },
    {
      suffix: 'rvq_commit',
      title: node => `${node.label}: Residual Error Hierarchy & Codebook Alignment`,
      headline: () => 'Preserve semantic identity in Level-1 and acoustic texture in Levels 2..Q',
      body: () => [
        'Coarse quantizer levels encode phonetic identity and pitch contour while deeper residual levels capture speaker timbre, room acoustics, and high-frequency transients.',
      ],
      legend: [{ role: 'weight', text: 'Blue learned VQ/FSQ codebook tables across residual depths.' }],
      formula: () => 'r_q = r_{q-1} - e_q, idx_q = argmin_k ||r_{q-1} - C_q[k]||_2^2',
      shape: node => node.shapeStr,
      role: 'weights',
      animKind: 'moe',
      visualKind: 'rvq_codebook',
      tensorPatterns: ['codebook', 'vq'],
    },
    {
      suffix: 'rvq_reconstruct',
      title: node => `${node.label}: Summed Quantized Embedding Stream`,
      headline: () => 'Sum selected codebook vectors back into quantized acoustic latent',
      body: () => [
        'Discrete codebook lookups from levels 1..Q sum together cleanly to reconstruct the quantized latent frame fed to generation or decoding.',
      ],
      legend: [{ role: 'act', text: 'Green summed RVQ representation ready for vocoder or acoustic decoder.' }],
      formula: () => 'z_q = sum_{q=1}^{Q} Codebook_q[idx_q]',
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'residual',
      visualKind: 'residual',
    },
  ],

  vocoder_synth: [
    {
      suffix: 'vocoder_upsample',
      title: node => `${node.label}: Transposed Conv Upsampling & MRF`,
      headline: () => 'Expand acoustic frames by 256x-480x back to sample rate',
      body: () => [
        'Multi-scale transposed 1D convolutions (e.g. strides 8x, 8x, 2x, 2x) upsample compact acoustic frames toward 24 kHz or 44.1 kHz audio sample resolution.',
        'Multi-Receptive Field (MRF) dilated residual blocks with periodic Snake/LeakyReLU activations synthesize realistic harmonic phases.',
      ],
      legend: [{ role: 'vision', text: 'Purple multi-scale transposed 1D convolutions & MRF filters.' }],
      formula: () => 'h_up = Sum_k ResBlock_dilation_k(ConvTranspose1d(h))',
      shape: node => node.shapeStr,
      role: 'vision',
      animKind: 'patchify',
      visualKind: 'vae_spatial',
      isCascade: true,
      layerWords: ['Upsample Stage', 'Upsample Stage'],
      tensorPatterns: ['ups', 'resblocks'],
    },
    {
      suffix: 'vocoder_phase',
      title: node => `${node.label}: Harmonic Snake Activation & Spectral Filtering`,
      headline: () => 'Shape periodic vocal/instrument harmonics and magnitude/phase bins',
      body: () => [
        'Periodic Snake(x) = x + (1/alpha) sin^2(alpha * x) nonlinearities or inverse-STFT magnitude/phase branches build crisp glottal pulses and bright high-frequency overtones.',
      ],
      legend: [{ role: 'agg', text: 'Amber harmonic overtone spectra and periodic activation curves.' }],
      formula: () => 'h_harm = h_up + (1/alpha) * sin^2(alpha * h_up)',
      shape: node => node.shapeStr,
      role: 'aggregate',
      animKind: 'swiglu',
      visualKind: 'waveform_spec',
      tensorPatterns: ['snake', 'postnet', 'istft'],
    },
    {
      suffix: 'vocoder_wave',
      title: node => `${node.label}: Output Waveform Synthesis`,
      headline: () => 'Project harmonic activations into continuous mono/stereo waveform',
      body: (node) => [
        `${node.summary}`,
        'A final Conv1d / iSTFT head emits continuous pressure samples bounded by tanh to output clean speech or music audio.',
      ],
      legend: [{ role: 'io', text: 'Rendered continuous audio waveform [B, C, T_samples].' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'output',
      animKind: 'logits',
      visualKind: 'waveform_spec',
      tensorPatterns: ['conv_post', 'istft'],
    },
  ],

  graph_mp: [
    {
      suffix: 'graph_msg',
      title: node => `${node.label}: Edge Message Construction`,
      headline: () => 'Compute pairwise messages m_{j->i} along connected graph edges',
      body: () => [
        'Every directed or undirected edge (j -> i) combines source node features h_j, destination node features h_i, and edge attributes e_ij (e.g., bond type or distance).',
      ],
      legend: [
        { role: 'adapter', text: 'Pink glowing message packets flowing across graph edges.' },
        { role: 'act', text: 'Green node states updated by neighborhood connectivity.' },
      ],
      analogy: 'Like neighbors passing status notes across streets connected on a city map.',
      formula: () => 'm_{j->i}^(l) = MLP_msg(h_i^(l), h_j^(l), e_{ij})',
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'softmax',
      visualKind: 'graph_mp',
      tensorPatterns: ['edge', 'msg', 'conv'],
    },
    {
      suffix: 'graph_agg',
      title: node => `${node.label}: Permutation-Invariant Aggregation & Update`,
      headline: () => 'Aggregate incoming edge messages and update every node vector',
      body: (node) => [
        `${node.summary}`,
        'Sum, mean, max, or attention-weighted aggregation guarantees order invariance regardless of node numbering, followed by a GRU/MLP residual node update.',
      ],
      legend: [{ role: 'agg', text: 'Amber aggregated neighborhood summary feeding node update.' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'aggregate',
      animKind: 'residual',
      visualKind: 'graph_mp',
      isCascade: true,
      layerWords: ['GNN Hop', 'GNN Hop'],
      tensorPatterns: ['mpnn', 'gat', 'gcn', 'layers'],
    },
    {
      suffix: 'graph_norm',
      title: node => `${node.label}: Residual Node State & GraphNorm`,
      headline: () => 'Stabilize over-smoothing across multi-hop message passing layers',
      body: () => [
        'Skip residuals and GraphNorm/LayerNorm rescale node embeddings per graph instance so multi-hop propagation preserves distinct structural node roles.',
      ],
      legend: [{ role: 'agg', text: 'Amber normalized node representation across graph topology.' }],
      formula: () => 'h_i^(l+1) = GraphNorm(h_i^(l) + MLP_upd(h_i^(l), m_i^(l)))',
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'norm',
      visualKind: 'norm',
      tensorPatterns: ['norm', 'skip', 'residual'],
    },
  ],

  tabular_tree: [
    {
      suffix: 'tree_split',
      title: node => `${node.label}: Feature Threshold Split Routing`,
      headline: () => 'Route tabular row down threshold comparisons (f_j <= tau)',
      body: () => [
        'Unlike continuous dot products, tree learners compare individual column values against learned split thresholds at internal nodes, routing each row left or right.',
      ],
      legend: [{ role: 'agg', text: 'Amber highlighted decision path traversing tree thresholds.' }],
      analogy: 'Like following a crisp clinical diagnostic flowchart yes/no question by question.',
      formula: () => 'node_next = x[j] <= tau ? left_child : right_child',
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'moe',
      visualKind: 'tree_ensemble',
      tensorPatterns: ['trees', 'feature_importances'],
    },
    {
      suffix: 'tree_gain',
      title: node => `${node.label}: Oblivious / Orthogonal Split Selection & Margin`,
      headline: () => 'Evaluate information gain / entmax soft-routing across ensemble splits',
      body: () => [
        'Gradient-boosted trees select threshold partitions minimizing second-order Hessian loss, while differentiable NODE trees compute smooth entmax leaf mixtures.',
      ],
      legend: [{ role: 'adapter', text: 'Highlighted split branch probabilities across decision depth.' }],
      formula: () => 'score_split = Entmax_or_Gain(f_j - tau, log_scale)',
      shape: node => node.shapeStr,
      role: 'adapter',
      animKind: 'moe',
      visualKind: 'tree_ensemble',
      tensorPatterns: ['thresholds', 'log_temperatures'],
    },
    {
      suffix: 'tree_leaf',
      title: node => `${node.label}: Ensemble Leaf Residual Accumulation`,
      headline: () => 'Sum weighted leaf predictions across trees in the ensemble',
      body: (node) => [
        `${node.summary}`,
        'Bagged forests average leaf probabilities across parallel trees, while gradient-boosted ensembles add scaled leaf residuals eta * f_k(x) sequentially.',
      ],
      legend: [{ role: 'weight', text: 'Ensemble leaf weights aggregated across K estimators.' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'output',
      animKind: 'residual',
      visualKind: 'tree_ensemble',
      isCascade: true,
      layerWords: ['Tree', 'Tree'],
    },
  ],

  tabular_attn: [
    {
      suffix: 'tab_embed',
      title: node => `${node.label}: Numerical + Categorical Feature Tokenization`,
      headline: () => 'Turn every spreadsheet column into its own embedding token',
      body: () => [
        'Scalar numbers pass through periodic/linear feature tokenizers (W_j * x_j + b_j) while categorical columns look up learned table rows, aligning all columns into width D.',
      ],
      legend: [{ role: 'io', text: 'One token vector created per tabular column/feature.' }],
      formula: () => 'T_j = FeatureEmbed_j(x_j) in R^{B x 1 x D}',
      shape: node => node.shapeStr,
      role: 'tokenizer',
      animKind: 'embed',
      visualKind: 'embed',
    },
    {
      suffix: 'tab_attn',
      title: node => `${node.label}: Feature / Context-Row Attention`,
      headline: () => 'Capture cross-column interactions (and in-context support rows)',
      body: (node) => [
        `${node.summary}`,
        'Bidirectional self-attention across feature columns (and support-example rows in TabPFN-style ICL) models complex non-linear feature interactions.',
      ],
      legend: [{ role: 'weight', text: 'Feature-to-feature attention matrix across table columns.' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'softmax',
      visualKind: 'softmax',
      previewKind: 'bidirectional',
      isCascade: true,
      layerWords: ['Table Layer', 'Table Layer'],
    },
    {
      suffix: 'tab_residual',
      title: node => `${node.label}: Tabular Feature FFN & Column Residual Refinement`,
      headline: () => 'Refine attended column representations with non-linear tabular MLP',
      body: () => [
        'GEGLU or ReGLU point-wise MLPs refine mixed column representations per row while residual connections preserve raw calibrated feature magnitudes.',
      ],
      legend: [{ role: 'act', text: 'Green refined tabular feature embeddings per row.' }],
      formula: () => 'T_out = T_attn + FFN_GEGLU(LayerNorm(T_attn))',
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'residual',
      visualKind: 'residual',
    },
  ],

  world_dynamics: [
    {
      suffix: 'world_obs',
      title: node => `${node.label}: Latent World State Representation`,
      headline: () => 'Encode sensor observations into compact predictive latent state z_t',
      body: () => [
        'Visual or sensory inputs encode into latent state z_t (or discrete stochastic tokens) discarding unpredictable pixel clutter while retaining physics and geometry.',
      ],
      legend: [{ role: 'vision', text: 'Purple world state encoding summarizing current environment state.' }],
      formula: () => 'z_t = Enc_obs(o_t)',
      shape: node => node.shapeStr,
      role: 'vision',
      animKind: 'patchify',
      visualKind: 'world_rollout',
    },
    {
      suffix: 'world_stoch',
      title: node => `${node.label}: Stochastic Prior vs Posterior Dynamics Matching`,
      headline: () => 'Sample uncertain environment transitions via discrete/Gaussian latents',
      body: () => [
        'RSSM/Dreamer and token world models match stochastic prior transition p(z_t | h_t) against observation posterior q(z_t | h_t, o_t) via KL balancing.',
      ],
      legend: [{ role: 'adapter', text: 'Stochastic latent state transition distribution matching real observations.' }],
      formula: () => 'z_t ~ p_theta(z_t | h_t) with KL(q(z_t | h_t, x_t) || p(z_t | h_t))',
      shape: node => node.shapeStr,
      role: 'adapter',
      animKind: 'rope',
      visualKind: 'vae_reparam',
    },
    {
      suffix: 'world_rollout',
      title: node => `${node.label}: Action-Conditioned Dynamics Imagination`,
      headline: () => 'Roll out latent state z_t -> z_{t+1} -> ... -> z_{t+H} under actions',
      body: (node) => [
        `${node.summary}`,
        'Conditioned on candidate action a_t, the recurrent/transformer dynamics transition predicts future states z_{t+k} inside latent space without rendering pixels at every step.',
      ],
      legend: [{ role: 'act', text: 'Green imagined trajectory of latent states across horizon H.' }],
      analogy: 'Like mentally simulating several chess moves ahead in your head before moving a piece.',
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'rope',
      visualKind: 'world_rollout',
      isCascade: true,
      layerWords: ['Rollout Step', 'Rollout Step'],
    },
  ],

  action_policy: [
    {
      suffix: 'act_cond',
      title: node => `${node.label}: Multimodal Observation + Proprioception Conditioning`,
      headline: () => 'Combine camera features, language goal, and robot joint state',
      body: () => [
        'Multi-view camera tokens, optional instruction embeddings, and robot joint/end-effector proprioception q_t are fused into a policy conditioning vector.',
      ],
      legend: [{ role: 'adapter', text: 'Pink fused sensory + instruction conditioning vector.' }],
      formula: () => 'c_policy = Concat(Z_vis, Z_lang, Embed(q_proprio))',
      shape: node => node.shapeStr,
      role: 'adapter',
      animKind: 'merger',
      visualKind: 'adaln_mod',
    },
    {
      suffix: 'act_refine',
      title: node => `${node.label}: Temporal Policy Flow / Noise Refinement`,
      headline: () => 'Denoise continuous multimodal action distribution over K horizon steps',
      body: () => [
        'Action expert blocks iteratively denoise Gaussian noise toward kinematically smooth multi-DOF joint trajectories under AdaLN conditioning.',
      ],
      legend: [{ role: 'agg', text: 'Amber action trajectory iteratively converging across denoising steps.' }],
      formula: () => 'a_{t-dt} = a_t - dt * v_theta(a_t, t, c_policy)',
      shape: node => node.shapeStr,
      role: 'aggregate',
      animKind: 'residual',
      visualKind: 'denoising_loop',
    },
    {
      suffix: 'act_chunk',
      title: node => `${node.label}: Action Chunk Horizon Synthesis`,
      headline: () => 'Generate K future robot control waypoints as a smooth trajectory chunk',
      body: (node) => [
        `${node.summary}`,
        'Rather than predicting 1 noisy motor command at a time, predicting an action chunk a_{t:t+K} (via Diffusion, Flow Matching, or ACT) yields smooth temporally coherent robot motion.',
      ],
      legend: [{ role: 'io', text: 'Predicted K-step action chunk [B, K_horizon, D_act].' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'output',
      animKind: 'residual',
      visualKind: 'world_rollout',
    },
  ],

  spatial_3d: [
    {
      suffix: 'sp3d_encode',
      title: node => `${node.label}: 3D Geometric / Voxel / Splat Field Encoding`,
      headline: () => 'Organize 3D coordinates, voxels, or Gaussians in metric space',
      body: () => [
        'Sparse 3D points, camera rays, or voxel features are encoded with positional harmonics or sparse 3D convolutions while preserving metric XYZ topology.',
      ],
      legend: [{ role: 'vision', text: 'Purple 3D geometric field primitives (points, voxels, or Gaussians).' }],
      formula: () => 'F_3D = SparseSpatialEncoder(X_xyz, feat_in)',
      shape: node => node.shapeStr,
      role: 'vision',
      animKind: 'patchify',
      visualKind: 'spatial_3d',
    },
    {
      suffix: 'sp3d_attributes',
      title: node => `${node.label}: Anisotropic 3D Covariance & Spherical Harmonics`,
      headline: () => 'Parameterize metric 3D scales, rotations, opacity, and view color',
      body: () => [
        'Predicted 3D primitives decode position XYZ, quaternion rotation, anisotropic 3-axis scales (Covariance = R S S^T R^T), alpha opacity, and view-dependent Spherical Harmonics.',
      ],
      legend: [{ role: 'weight', text: 'Blue 3D geometric attribute heads (XYZ, Scale, Quat, SH Color).' }],
      formula: () => 'Sigma = R * S * S^T * R^T, Color = sum_{l,m} sh_{lm} * Y_{lm}(ray)',
      shape: node => node.shapeStr,
      role: 'weights',
      animKind: 'merger',
      visualKind: 'spatial_3d',
    },
    {
      suffix: 'sp3d_render',
      title: node => `${node.label}: Differentiable Volumetric / Splat Projection`,
      headline: () => 'Integrate or rasterize 3D primitives into views or 3D predictions',
      body: (node) => [
        `${node.summary}`,
        'Alpha-blended ray marching or differentiable 3D Gaussian splatting projects 3D scene parameters onto target camera rays cleanly.',
      ],
      legend: [{ role: 'act', text: 'Green rendered projections / 3D geometric attributes.' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'output',
      animKind: 'merger',
      visualKind: 'spatial_3d',
      isCascade: true,
      layerWords: ['3D Stage', '3D Stage'],
    },
  ],

  scientific_field: [
    {
      suffix: 'sci_input',
      title: node => `${node.label}: Physical / Biological Coordinate & Spectral Lift`,
      headline: () => 'Encode physical coordinates, residues, or spectral modes into tensor space',
      body: () => [
        'Continuous PDE coordinates, molecular 3D frames, MSA alignments, or quantum circuit parameters lift into structured equivariant/spectral latent representations.',
      ],
      legend: [{ role: 'vision', text: 'Spectral / equivariant input field tensor.' }],
      formula: () => 'u_0 = SpectralOrEquivariantLift(X_phys)',
      shape: node => node.shapeStr,
      role: 'input',
      animKind: 'patchify',
      visualKind: 'graph_mp',
    },
    {
      suffix: 'sci_operator',
      title: node => `${node.label}: Domain Operator / Pairformer Evolution`,
      headline: () => 'Evolve physical fields or pairwise geometric couplings across layers',
      body: (node) => [
        `${node.summary}`,
        'Equivariant message updates, Fourier spectral multiplications, or triangle multiplicative updates enforce physical conservation and symmetry constraints.',
      ],
      legend: [{ role: 'agg', text: 'Amber field operator updating coupled scientific states.' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'softmax',
      visualKind: 'graph_mp',
      isCascade: true,
      layerWords: ['Operator Block', 'Operator Block'],
    },
    {
      suffix: 'sci_conserve',
      title: node => `${node.label}: Physical Symmetry & Flux Residual Check`,
      headline: () => 'Preserve physical conservation, equivariance, and boundary consistency',
      body: () => [
        'Operator residuals preserve divergence/energy bounds or SE(3) rotation/translation equivariance before advancing the continuous-time physical rollout.',
      ],
      legend: [{ role: 'act', text: 'Green physically consistent field update respecting domain invariants.' }],
      formula: () => 'u_{l+1} = sigma(W * u_l + K_op(u_l)) + ConserveResidual(u_l)',
      shape: node => node.shapeStr,
      role: 'aggregate',
      animKind: 'residual',
      visualKind: 'residual',
    },
  ],

  task_head: [
    {
      suffix: 'head_norm_pool',
      title: node => `${node.label}: Final Norm & Task Readout Pool`,
      headline: () => 'Normalize final representations before task projection',
      body: () => [
        'Final LayerNorm / RMSNorm rescales representations across the last layer and pools sequence/spatial tokens according to the downstream task objective.',
      ],
      legend: [{ role: 'agg', text: 'Amber final normalized features ready for head projection.' }],
      formula: () => 'h_final = ReadoutPool(FinalNorm(H))',
      shape: node => node.shapeStr,
      role: 'aggregate',
      animKind: 'norm',
      visualKind: 'norm',
    },
    {
      suffix: 'head_proj',
      title: node => `${node.label}: Task Output Projection`,
      headline: () => 'Map final hidden representations to target logits or scores',
      body: (node) => [
        `${node.summary}`,
        `The output projection transforms representations cleanly into target space (${node.shapeStr}).`,
      ],
      legend: [
        { role: 'weight', text: 'Blue linear/conv output head weights.' },
        { role: 'io', text: 'Final model output logits before distribution sampling.' },
      ],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'weights',
      animKind: 'logits',
      visualKind: 'logits',
      tensorPatterns: ['lm_head', 'head', 'classifier', 'conv_out', 'proj_out'],
    },
    {
      suffix: 'head_dist',
      title: node => `${node.label}: Output Distribution & Decoding`,
      headline: () => 'Convert raw logits or predictions into final model outputs',
      body: () => [
        'Softmax / task calibration turns raw projection scores into final normalized probabilities, predicted coordinates, or structured decisions.',
      ],
      legend: [{ role: 'io', text: 'Final output probability / prediction distribution.' }],
      formula: () => 'p(y | x) = NormalizeOrDecode(Logits)',
      shape: node => node.shapeStr,
      role: 'output',
      animKind: 'logits',
      visualKind: 'logits',
    },
  ],
}

/**
 * Expand a single composable topology node into 2-5 rich, animated sub-steps using either
 * explicit `node.subSteps` authored on the subfamily catalog OR reusable `componentKind` templates.
 */
export function expandComposableNodeSteps(
  node: ConcreteTopologyNode,
  ir: SubfamilyEngineIR,
  spec: ArchSpec,
  _edgeCtx: { prevIds: string[]; nextIds: string[] },
  stageIdx: number,
  totalStages: number
): ExpandedSubStepSpec[] {
  const H = spec.hidden_size || 768
  const L = spec.num_layers || 12
  const kind = inferComponentKind(node, ir)
  const chapter = `${ir.domainLabel} · ${node.label}`

  // Custom sub-steps authored directly in the subfamily JSON override reusable defaults cleanly while inheriting legends/analogies
  if (node.subSteps && node.subSteps.length > 0) {
    return node.subSteps.map((st, sIdx) => {
      const layerRange: [number, number] | undefined = st.layerRange
        ? st.layerRange
        : sIdx === node.subSteps!.length - 1 && node.repeatCount > 1
          ? [0, node.repeatCount - 1]
          : undefined
      const vKind: StepVisualKind = st.visualKind ?? node.visualKind ?? (layerRange ? 'layer_stack' : 'norm')
      const aKind: FlowAnimationKind =
        vKind === 'tokens'
          ? 'tokens'
          : vKind === 'embed'
            ? 'embed'
            : vKind === 'softmax'
              ? 'softmax'
              : vKind === 'moe'
                ? 'moe'
                : vKind === 'qkv'
                  ? 'qkv'
                  : vKind === 'swiglu'
                    ? 'swiglu'
                    : vKind === 'logits'
                      ? 'logits'
                      : vKind === 'patchify' || vKind === 'conv_scan' || vKind === 'vae_spatial'
                        ? 'patchify'
                        : vKind === 'merger' || vKind === 'unet_skip'
                          ? 'merger'
                          : vKind === 'residual' || vKind === 'denoising_loop'
                            ? 'residual'
                            : 'norm'

      return {
        id: `flow_${node.id}__${st.id}`,
        title: st.label,
        subtitle: `${st.badge} · ${st.summary}`,
        formula: st.formula,
        tensorShape: st.shapeExpr || node.shapeStr,
        role: sIdx === 0 && stageIdx === 0 ? 'input' : sIdx === node.subSteps!.length - 1 && stageIdx === totalStages - 1 ? 'output' : 'activation',
        animationKind: aKind,
        previewKind: st.previewKind ?? node.previewKind,
        layerRange,
        dwell: layerRange ? Math.min(4, 1.1 + (layerRange[1] - layerRange[0] + 1) * 0.14) : 1.3,
        richMeta: {
          chapter,
          headline: st.label,
          body: st.body?.length ? st.body : [st.summary, `Active stage ${stageIdx + 1}/${totalStages} in ${ir.subfamilyTitle}.`],
          legend: [
            { role: 'weight', text: `Blue weights / operators inside ${node.label}.` },
            { role: 'act', text: `Green tensor activations (${st.shapeExpr || node.shapeStr}).` },
          ],
          analogy: st.analogy,
          visualKind: vKind,
          componentKind: kind,
          layerWords: st.layerWords,
          repeatCount: node.repeatCount,
          tensorPatterns: st.tensorPatterns?.length ? st.tensorPatterns : node.tensorPatterns,
          flopsEstimate: Math.round(H * H * 4),
        },
      }
    })
  }

  const blueprints = COMPONENT_BLUEPRINTS[kind] ?? COMPONENT_BLUEPRINTS.attention_block
  return blueprints.map((bp, bIdx) => {
    const isRepeat = Boolean(bp.isCascade && node.repeatCount > 1)
    const layerRange: [number, number] | undefined = isRepeat ? [0, node.repeatCount - 1] : undefined
    const vKind: StepVisualKind = bIdx === 0 && node.visualKind ? node.visualKind : bp.visualKind
    const shapeStr = bp.shape(node, H)
    const patterns = Array.from(new Set([...(bp.tensorPatterns ?? []), ...node.tensorPatterns]))

    return {
      id: `flow_${node.id}_${bp.suffix}`,
      title: bp.title(node, H, L),
      subtitle: `${node.badge} · ${node.summary}`,
      formula: bp.formula(node),
      tensorShape: shapeStr,
      role: bp.role,
      animationKind: bp.animKind,
      previewKind: bp.previewKind ?? node.previewKind,
      layerRange,
      dwell: isRepeat ? Math.min(4, 1.1 + node.repeatCount * 0.14) : 1.3,
      richMeta: {
        chapter,
        headline: bp.headline(node, H, L),
        body: bp.body(node, ir, H, L),
        legend: bp.legend,
        analogy: bp.analogy,
        visualKind: vKind,
        componentKind: kind,
        layerWords: bp.layerWords,
        repeatCount: node.repeatCount,
        tensorPatterns: patterns,
        flopsEstimate: Math.round(H * H * 4),
      },
    }
  })
}
