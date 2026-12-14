/**
 * Custom per-architecture specifications for Text, LLM, Encoder, Seq2Seq & SSM/Hybrid architectures.
 */
import type { CustomArchitectureSpec } from './types'

type PartialCustom = Omit<CustomArchitectureSpec, 'archKey' | 'family' | 'isCustomCurated'>

const RAW_TEXT_SPECS: Record<string, PartialCustom> = {
  llama: {
    displayName: 'Llama Causal Pre-RMSNorm SwiGLU Transformer',
    paperOrFamily: 'Meta AI Llama 2 / 3 / 3.1 / 3.2 / SmolLM2',
    architectureSummary: 'Standard Pre-RMSNorm decoder-only Transformer with Grouped-Query Attention (GQA), rotary position embeddings (RoPE), and bias-free SwiGLU feed-forward blocks.',
    distinctiveMechanisms: ['Pre-RMSNorm residual stream', 'Grouped-Query Attention (GQA) KV sharing', 'Bias-free SwiGLU gated FFN'],
    liveExplanationFocus: 'Highlights how shared KV heads compress memory bandwidth while RoPE rotates query/key pairs cleanly.',
  },
  llama4: {
    displayName: 'Llama 4 iRoPE Interleaved Chunked-Attn MoE',
    paperOrFamily: 'Meta AI Llama 4 (Scout / Maverick)',
    architectureSummary: 'Interleaves chunked local RoPE attention layers with NoPE (rotary-free) global full-attention layers, paired with fine-grained routed + shared MoE FFN layers.',
    distinctiveMechanisms: ['iRoPE interleaved local chunked vs global NoPE', 'Shared + Top-K routed MoE experts', 'Early-fusion vision-language token concatenation'],
    liveExplanationFocus: 'Traces chunked 8k local attention alternating with NoPE global layers and shared+routed expert execution.',
  },
  qwen2: {
    displayName: 'Qwen 2 / 2.5 Bias-QKV GQA Decoder',
    paperOrFamily: 'Alibaba Qwen Team (Qwen2 / Qwen2.5)',
    architectureSummary: 'Pre-RMSNorm GQA Transformer featuring fused/biased QKV projections for extended context stability and bias-free SwiGLU feed-forward networks.',
    distinctiveMechanisms: ['Non-zero QKV attention biases (o_proj unbiased)', 'High-theta YaRN/RoPE long context', 'SwiGLU 3-matrix gated MLP'],
  },
  qwen3: {
    displayName: 'Qwen 3 QK-Norm GQA Decoder',
    paperOrFamily: 'Alibaba Qwen Team (Qwen3)',
    architectureSummary: 'Removes QKV biases in favor of per-head Q/K RMSNorm stabilization before rotary position embeddings and scaled dot-product attention.',
    distinctiveMechanisms: ['Per-head QK-Norm (RMSNorm on Q & K heads)', 'Zero QKV/MLP biases', 'Unified thinking + non-thinking GQA stack'],
  },
  qwen3_moe: {
    displayName: 'Qwen 3 Fine-Grained Sparse MoE',
    paperOrFamily: 'Alibaba Qwen3-30B-A3B / 235B-A22B',
    architectureSummary: '128-expert global-batch load-balanced Top-K Mixture-of-Experts with per-head QK-Norm attention and optional shared expert paths.',
    distinctiveMechanisms: ['Top-8 of 128 sparse expert routing', 'Per-head QK-Norm GQA', 'Bias-free SwiGLU experts'],
  },
  qwen3_next: {
    displayName: 'Qwen 3 Next Hybrid DeltaNet + MoE',
    paperOrFamily: 'Alibaba Qwen3-Next',
    architectureSummary: 'Hybridizes 3:1 Gated DeltaNet linear recurrence layers with QK-Norm GQA layers and fine-grained Top-K + shared expert routing.',
    distinctiveMechanisms: ['Gated DeltaNet O(1)-state matrix memory', 'Periodic full GQA recall layers', 'Zero-centered weight-decayed RMSNorm'],
  },
  qwen3_5: {
    displayName: 'Qwen 3.5 Hybrid Gated DeltaNet Dense',
    paperOrFamily: 'Alibaba Qwen3.5 Dense Series',
    architectureSummary: 'Combines periodic gated GQA layers with linear-time Gated DeltaNet recurrent attention and multi-dimensional M-RoPE.',
    distinctiveMechanisms: ['3x Gated DeltaNet : 1x Gated GQA ratio', 'M-RoPE positional encoding', 'Dense SwiGLU MLP across layers'],
  },
  qwen3_5_moe: {
    displayName: 'Qwen 3.5 / 3.6 Hybrid DeltaNet Sparse MoE',
    paperOrFamily: 'Alibaba Qwen3.5-MoE / Qwen3.6-35B-A3B',
    architectureSummary: 'Pairs recurrent Gated DeltaNet linear layers with gated GQA layers and 256-expert Top-K + shared expert MoE layers.',
    distinctiveMechanisms: ['Gated DeltaNet linear recurrence + Gated GQA', '256 routed + shared MoE experts', 'Multi-stream M-RoPE'],
  },
  qwen4_moe: {
    displayName: 'Qwen 4 Multi-Stream DeltaNet + Indexed GQA MoE',
    paperOrFamily: 'Alibaba Qwen4-35B-A3B',
    architectureSummary: 'Introduces grouped hyper-connection residual streams, N-gram sparse lookup on early layers, Gated DeltaNet memory, and Top-K sparse indexer GQA.',
    distinctiveMechanisms: ['Grouped hyper-connection multi-stream residual', 'N-gram table lookup + PLE gates', 'Gated DeltaNet + Budget-Indexed GQA + 256-expert MoE'],
  },
  deepseek_v2: {
    displayName: 'DeepSeek-V2 Multi-Head Latent Attention MoE',
    paperOrFamily: 'DeepSeek-AI (DeepSeek-V2 / V2-Lite)',
    architectureSummary: 'Pioneers Multi-Head Latent Attention (MLA) compressing KV caches via low-rank down-projection (c_KV) and decoupled RoPE keys alongside shared+routed DeepSeekMoE.',
    distinctiveMechanisms: ['MLA low-rank KV compression (kv_lora_rank)', 'Decoupled RoPE & NoPE Q/K subspaces', 'Shared + fine-grained routed DeepSeekMoE'],
  },
  deepseek_v3: {
    displayName: 'DeepSeek-V3 / R1 Aux-Loss-Free MLA + MTP MoE',
    paperOrFamily: 'DeepSeek-AI (DeepSeek-V3 / DeepSeek-R1)',
    architectureSummary: 'Combines MLA KV compression, aux-loss-free bias-based Top-8/256 MoE load balancing, FP8 mixed precision block scaling, and Multi-Token Prediction (MTP).',
    distinctiveMechanisms: ['Q+KV LoRA latent compression (MLA)', 'Aux-loss-free sigmoid bias routing (256 experts)', 'Multi-Token Prediction (MTP) auxiliary heads'],
  },
  deepseek_v32: {
    displayName: 'DeepSeek-V3.2 Sparse Indexer Attention (DSA) + MLA',
    paperOrFamily: 'DeepSeek-AI (DeepSeek-V3.2 / V3.2-Exp)',
    architectureSummary: 'Augments DeepSeek-V3 MLA with DeepSeek Sparse Attention (DSA) lightning indexer scoring to attend selectively over top-k context pages in O(L*k).',
    distinctiveMechanisms: ['Lightning Indexer top-k token selection (DSA)', 'MLA compressed KV latent vectors', '256-expert shared+routed DeepSeekMoE'],
  },
  deepseek_v4: {
    displayName: 'DeepSeek-V4 / V4.1 Next-Gen MLA + Sparse MoE',
    paperOrFamily: 'DeepSeek-AI (DeepSeek-V4 / V4.1-Flash)',
    architectureSummary: 'Extends DeepSeek-V3.2 MLA and sparse indexer routing with expanded hidden width, multi-token speculative prediction, and ultra-sparse expert specialization.',
    distinctiveMechanisms: ['Sparse indexer MLA (O(L*k))', 'High-sparsity DeepSeekMoE routing', 'MTP parallel speculative heads'],
  },
  glm4: {
    displayName: 'GLM-4 SwiGLU RoPE Decoder',
    paperOrFamily: 'Zhipu AI (GLM-4-9B / 32B)',
    architectureSummary: 'Pre-RMSNorm GQA Transformer featuring partial 2D/interleaved RoPE, biased QKV projections, and SwiGLU FFN tuned for long context & tool calling.',
    distinctiveMechanisms: ['Partial RoPE rotary dimensions', 'QKV attention bias + RMSNorm', 'SwiGLU gated feed-forward'],
  },
  glm4_moe: {
    displayName: 'GLM-4.5 / 4.6 / 4.7 Sparse MoE + QK-Norm',
    paperOrFamily: 'Zhipu AI (GLM-4.5 / 4.6 / 4.7)',
    architectureSummary: 'Combines GLM GQA + QK-Norm with dense prefix layers followed by high-granularity shared + routed MoE and multi-token prediction.',
    distinctiveMechanisms: ['Dense prefix -> sparse shared+routed MoE', 'Per-head QK-Norm attention', 'MTP auxiliary speculative heads'],
  },
  glm_moe_dsa: {
    displayName: 'GLM-5 Dynamic Sparse Indexer + MLA MoE',
    paperOrFamily: 'Zhipu AI (GLM-5 / GLM-5.1 / GLM-5.2)',
    architectureSummary: 'Pairs DeepSeek-style MLA latent KV compression with dynamic sparse attention indexing and high-ratio MoE expert routing.',
    distinctiveMechanisms: ['Dynamic Sparse Indexer Attention (DSA)', 'Low-rank MLA KV compression', 'Fine-grained shared + routed MoE'],
  },
  kimi_k2: {
    displayName: 'Kimi-K2 Trillion-Scale MLA + DeepSeekMoE',
    paperOrFamily: 'Moonshot AI (Kimi-K2-Base / Instruct / Thinking)',
    architectureSummary: '1T-total / 32B-active MLA Transformer optimized with MuonClip QK-clipping stability and 384 routed + 1 shared fine-grained experts.',
    distinctiveMechanisms: ['MLA KV compression (1T total / 32B active)', 'MuonClip-stabilized 384-expert MoE routing', 'Multi-step reasoning latent heads'],
  },
  kimi_k3: {
    displayName: 'Kimi-K3 / K3.1 Linear Attention + MLA MoE',
    paperOrFamily: 'Moonshot AI (Kimi-K3 / Kimi-K3.1-Pro)',
    architectureSummary: 'Integrates Kimi-Linear attention residual blocks with high-capacity sparse MoE experts and multimodal MoonViT projection.',
    distinctiveMechanisms: ['Linear DeltaNet + attention residual blocks', 'Sparse Top-K MoE experts', 'Integrated MoonViT visual tokens'],
  },
  kimi_linear: {
    displayName: 'Kimi-Linear Gated DeltaNet + MLA Hybrid',
    paperOrFamily: 'Moonshot AI (Kimi-Linear-48B-A3B)',
    architectureSummary: 'Replaces 3 of every 4 full attention layers with Kimi Delta Attention (KDA) linear recurrence while retaining MLA for global recall layers.',
    distinctiveMechanisms: ['3:1 Kimi Delta Attention to MLA ratio', 'NoPE on global MLA layers', 'Constant-memory recurrent KV state'],
  },
  mistral: {
    displayName: 'Mistral Sliding-Window GQA Decoder',
    paperOrFamily: 'Mistral AI (Mistral-7B / NeMo / Small)',
    architectureSummary: 'Employs Rolling Buffer Sliding-Window Attention alongside Grouped-Query Attention and SwiGLU FFN for fast bounded-KV generation.',
    distinctiveMechanisms: ['Sliding-window causal attention mask', 'Grouped-Query Attention (8 KV groups)', 'SwiGLU gated MLP'],
  },
  mixtral: {
    displayName: 'Mixtral Sparse 8-Expert MoE Decoder',
    paperOrFamily: 'Mistral AI (Mixtral-8x7B / 8x22B)',
    architectureSummary: 'Routes every token dynamically via softmax top-2 gating across 8 parallel SwiGLU experts (w1/w2/w3) per layer.',
    distinctiveMechanisms: ['Softmax Top-2 of 8 sparse experts', 'w1/w2/w3 SwiGLU expert weights', 'GQA sliding/full attention'],
  },
  mistral_large4: {
    displayName: 'Mistral-Large-4 Deep Sparse MoE',
    paperOrFamily: 'Mistral AI (Mistral-Large-4-1T-A52B)',
    architectureSummary: 'Frontierscale Mistral sparse MoE pairing high-head-count GQA/MLA attention with 52B active parameters per token.',
    distinctiveMechanisms: ['Ultra-wide sparse expert pool', 'Low-rank / grouped KV sharing', 'Deep residual SwiGLU hierarchy'],
  },
  gemma2: {
    displayName: 'Gemma 2 4-Norm Sandwich Sliding/Global Decoder',
    paperOrFamily: 'Google DeepMind (Gemma 2 2B / 9B / 27B)',
    architectureSummary: 'Applies 4 RMSNorms per block (pre/post attention and pre/post GeGLU FFN) with strict 1:1 alternating local sliding window and global attention plus logit soft-capping.',
    distinctiveMechanisms: ['4-Norm Sandwich residual structure', '1:1 alternating Sliding vs Full Attention', 'Attention & final logit tanh soft-capping'],
  },
  gemma3_text: {
    displayName: 'Gemma 3 5:1 Local/Global QK-Norm Decoder',
    paperOrFamily: 'Google DeepMind (Gemma 3 1B..27B Text)',
    architectureSummary: 'Uses 5 local sliding-window (1024-tok) layers per 1 global RoPE layer with QK-Norm stabilization and 4-norm sandwich GeGLU blocks.',
    distinctiveMechanisms: ['5 local : 1 global attention schedule', 'Per-head QK-Norm + 4-Norm sandwich', 'Dual local/global RoPE frequencies'],
  },
  gemma3n_text: {
    displayName: 'Gemma 3n Per-Layer Embeddings (PLE) MatFormer',
    paperOrFamily: 'Google DeepMind (Gemma 3n E2B / E4B)',
    architectureSummary: 'On-device MatFormer architecture injecting token-conditioned Per-Layer Embeddings (PLE) and KV sharing across top decoder layers.',
    distinctiveMechanisms: ['Per-Layer Embeddings (PLE) skip modulation', 'MatFormer elastic FFN sub-networks', 'AltUp / KV-cache sharing'],
  },
  olmo2: {
    displayName: 'OLMo 2 Post-Norm Full-Width QK-Norm Decoder',
    paperOrFamily: 'AllenAI (OLMo 2 7B / 13B / 32B)',
    architectureSummary: 'Uses strict Post-Norm residual ordering (normalizing branch outputs prior to addition) with full-width Q/K RMSNorm across attention projections.',
    distinctiveMechanisms: ['Post-Norm block placement', 'Full-width Q/K RMSNorm', 'Unbiased SwiGLU + RoPE'],
  },
  olmo3: {
    displayName: 'OLMo 3 Sliding+Full Post-Norm Decoder',
    paperOrFamily: 'AllenAI (OLMo 3 7B / 32B)',
    architectureSummary: 'Extends OLMo 2 Post-Norm and full-width QK-Norm with layer-scheduled sliding-window vs full-attention masks.',
    distinctiveMechanisms: ['Per-layer sliding/full schedule', 'Post-Norm residual stability', 'Full-width Q/K RMSNorm'],
  },
  mamba: {
    displayName: 'Mamba Selective State-Space Model (S6)',
    paperOrFamily: 'Gu & Dao (Mamba-130M..2.8B)',
    architectureSummary: 'Replaces quadratic self-attention with hardware-aware input-selective SSM scans (Delta, B, C) preceded by a depthwise 1D causal convolution.',
    distinctiveMechanisms: ['Input-dependent Delta/B/C selective scan', 'Depthwise causal conv1d mixer', 'O(N) sequence time & O(1) inference state'],
    stageDeltas: {
      ssm_conv: { badge: 'CONV1D k=4', callout: 'Short causal conv captures local bigram context before SSM scan' },
      ssm_scan: { badge: 'SELECTIVE S6', formula: 'h_t = exp(Delta_t * A) h_{t-1} + Delta_t B_t x_t', callout: 'Content-aware discretization compresses history into [D_state]' },
    },
  },
  mamba2: {
    displayName: 'Mamba-2 State-Space Duality (SSD) Model',
    paperOrFamily: 'Dao & Gu (Mamba-2-130M..2.7B)',
    architectureSummary: 'Unifies structured state spaces with linear masked attention via block-matrix State-Space Duality (SSD) tensor cores with multi-head scalar decay A.',
    distinctiveMechanisms: ['Tensor-core SSD block decomposition', 'Multi-head scalar decay A_t', 'RMSNorm gated pre-projection output'],
  },
  jamba: {
    displayName: 'Jamba Hybrid Attention-Mamba-MoE Transformer',
    paperOrFamily: 'AI21 Labs (Jamba 1.5 Mini / Large)',
    architectureSummary: 'Interleaves 1 Transformer GQA layer every 7 Mamba SSM layers (1:7 ratio) and applies sparse Top-2 MoE every other block.',
    distinctiveMechanisms: ['1:7 Attention-to-Mamba layer ratio', 'Sparse MoE on alternating blocks', 'Hybrid KV + SSM fixed-size cache'],
  },
  nemotron_h: {
    displayName: 'Nemotron-H / Nemotron-3 Hybrid Mamba2-Attention-MoE',
    paperOrFamily: 'NVIDIA (Nemotron-H / Nemotron-3-Nano / Super)',
    architectureSummary: 'Follows explicit character pattern strings mixing Mamba-2 (M), Attention (*), MLP (-), and sparse LatentMoE (E) layers for ultra-high throughput.',
    distinctiveMechanisms: ['Explicit pattern schedule (M / * / E)', 'Mamba-2 SSD + GQA recall layers', 'Squared ReLU MLP / LatentMoE routing'],
  },
  falcon_h1: {
    displayName: 'Falcon-H1 Parallel Attention + Mamba-2 Hybrid',
    paperOrFamily: 'TII (Falcon-H1-0.5B..34B)',
    architectureSummary: 'Runs GQA Attention and Mamba-2 SSM heads **in parallel inside the same layer** rather than alternating layers sequentially.',
    distinctiveMechanisms: ['Intra-layer parallel Attn + Mamba-2 heads', 'Unified residual summation', 'Multiplier-scaled RoPE + SwiGLU'],
  },
  lfm2: {
    displayName: 'Liquid LFM2 Short-Conv + GQA Hybrid',
    paperOrFamily: 'Liquid AI (LFM2-350M..2.6B / LFM2-MoE)',
    architectureSummary: 'Alternates multiplicative gated short-convolution LIV operators with sparse GQA layers designed specifically for edge RAM and CPU latency.',
    distinctiveMechanisms: ['Multiplicative gated short-conv blocks', 'Periodic sparse GQA recall', 'Edge-optimized dense/MoE FFN'],
  },
  rwkv6: {
    displayName: 'RWKV-6 Finch Time-Mix & Channel-Mix Linear RNN',
    paperOrFamily: 'RWKV Foundation (v6 Finch)',
    architectureSummary: 'Eliminates softmax attention via data-dependent LoRA Time-Mix exponential decay and token-shift recurrence for constant memory inference.',
    distinctiveMechanisms: ['Token-shift temporal mixing', 'Dynamic LoRA data-dependent WKV decay', 'O(1) per-token recurrent state'],
  },
  rwkv7: {
    displayName: 'RWKV-7 Goose Generalized Delta-Rule Linear RNN',
    paperOrFamily: 'RWKV Foundation (v7 Goose)',
    architectureSummary: 'Upgrades RWKV state updates to vector-valued Generalized Delta Rule (dynamic rank-1 state erasure + in-context learning gradient steps).',
    distinctiveMechanisms: ['Vector-valued delta state evolution', 'In-context learning weight matrix update', 'Dynamic remove+add key-value keys'],
  },
  bert: {
    displayName: 'BERT Bidirectional Post-LN Multi-Head Encoder',
    paperOrFamily: 'Google Research (BERT / MiniLM / BGE)',
    architectureSummary: 'Classic Post-LN bidirectional encoder with learned absolute + segment token-type embeddings supporting MLM or dense [CLS] pooling.',
    distinctiveMechanisms: ['Unmasked bidirectional MHA', 'Learned abs + segment type embeddings', 'Post-LN LayerNorm after residual add'],
  },
  modernbert: {
    displayName: 'ModernBERT Pre-LN Alternated RoPE GeGLU Encoder',
    paperOrFamily: 'Answer.AI / LightOn (ModernBERT-Base / Large)',
    architectureSummary: 'Modernizes BERT to Pre-LN with fused Wqkv, bias-free GeGLU FFNs, FlashAttention RoPE, and 3:1 sliding-window to global layer schedule.',
    distinctiveMechanisms: ['Pre-LN + zero bias projections', 'Fused Wqkv + GeGLU MLP', 'Local sliding vs every-3rd global RoPE'],
  },
  t5: {
    displayName: 'T5 Relative-Bias Pre-RMSNorm Seq2Seq',
    paperOrFamily: 'Google Research (T5 / Flan-T5 / mT5)',
    architectureSummary: 'Canonical encoder-decoder with bias-free T5LayerNorm (RMSNorm), shared bucketed relative attention bias, and encoder-decoder cross-attention.',
    distinctiveMechanisms: ['Shared 32-bucket relative position bias', 'Bias-free T5-RMSNorm pre-layer scaling', 'Encoder -> Decoder cross-attention bridge'],
  },
  gpt_oss: {
    displayName: 'GPT-OSS Alternating Banded MoE Decoder',
    paperOrFamily: 'OpenAI (gpt-oss-20b / 120b)',
    architectureSummary: 'MXFP4-quantized sparse Mixture-of-Experts decoder alternating banded sliding-window and dense global attention with sink-token attention weights.',
    distinctiveMechanisms: ['MXFP4 4-bit block-quantized experts', 'Alternating banded window / full attention', 'Learned attention sink offsets'],
  },
  motif: {
    displayName: 'Motif-3 MLA + Interleaved MoE + mHC (PolyNorm)',
    paperOrFamily: 'Motif Technologies (Motif-3-Beta)',
    architectureSummary: 'Combines Multi-Head Latent Attention (kv_lora_rank=512, q_lora_rank=1024) with interleaved PolyNorm + mHC manifold hyper-connections, 384 routed + 1 shared MoE experts, and Multi-Token Prediction (MTP).',
    distinctiveMechanisms: ['MLA KV compression + GDLA sliding/full interleave', 'mHC hyper-connected residual streams + PolyNorm', 'Top-8 of 384 routed MoE + 1 shared expert + MTP'],
  },
}

const PREFIX_FALLBACK_SPECS: Array<[RegExp, string, string]> = [
  [/^ernie/i, 'Baidu ERNIE Sparse / Dense Decoder', 'Applies ERNIE Pre-RMSNorm GQA or MoE expert routing with unified Chinese-English tokenizer.'],
  [/^phi/i, 'Microsoft Phi Fused-QKV Long-Context Decoder', 'Uses fused QKV and Gate-Up linear projections tuned for synthetic reasoning corpora.'],
  [/^granite/i, 'IBM Granite Enterprise Scaled Decoder / Hybrid', 'Employs muP-style residual/logit multipliers for predictable scaling across long-context enterprise tasks.'],
  [/^falcon/i, 'TII Falcon MQA/GQA Parallel Architecture', 'Combines Multi-Query/Grouped-Query attention with low-memory KV footprints and parallel or hybrid blocks.'],
  [/^hunyuan/i, 'Tencent Hunyuan Cla-Share Sparse MoE', 'Features Cross-Layer Attention (CLA) KV sharing alongside high-sparsity routed + shared MoE layers.'],
  [/^internlm/i, 'Shanghai AI Lab InternLM Pre-Norm GQA Decoder', 'High-context interleaved RoPE GQA Transformer engineered for bilingual reasoning and math.'],
  [/^baichuan/i, 'Baichuan ALiBi/RoPE GQA Decoder', 'Combines ALiBi extrapolation or high-theta RoPE with SwiGLU feed-forward projections.'],
  [/^mimo/i, 'Xiaomi MiMo Reasoning / Speculative MTP Decoder', 'Integrates compact GQA decoding with Multi-Token Prediction (MTP) auxiliary layers.'],
  [/^solar/i, 'Upstage Solar Depth-Upscaled Pre-Norm Decoder', 'Depth-upscaled or MoE-extended Llama-lineage architecture with RMSNorm + SwiGLU.'],
  [/^smollm/i, 'HuggingFace SmolLM Compact Edge Decoder', 'Edge-optimized GQA/NoPE decoder balancing parameter efficiency with 64K-128K context windows.'],
  [/^exaone/i, 'LG AI EXAONE Bilingual Scientific Decoder', 'SwiGLU Pre-RMSNorm GQA/MoE architecture optimized for scientific and bilingual synthesis.'],
  [/^cohere/i, 'Cohere Command Parallel/QK-Norm Decoder', 'Uses QK-Norm or parallel attn+MLP blocks with sliding/full context mixing and bias-free linear layers.'],
  [/^minimax/i, 'MiniMax Lightning Linear-Attention Hybrid MoE', 'Balances 7:1 Lightning linear attention with full softmax recall and sparse top-k MoE experts.'],
]

export function resolveTextCustomizer(
  archKey: string,
  subfamilyId: string
): CustomArchitectureSpec | null {
  const low = archKey.toLowerCase()
  const exact = RAW_TEXT_SPECS[low]
  if (exact) {
    return {
      archKey,
      family: 'text',
      isCustomCurated: true,
      ...exact,
    }
  }
  for (const [re, name, summary] of PREFIX_FALLBACK_SPECS) {
    if (re.test(low)) {
      return {
        archKey,
        displayName: `${name} (${archKey})`,
        family: 'text',
        paperOrFamily: `${archKey} architecture specification`,
        architectureSummary: summary,
        distinctiveMechanisms: [
          `Architecture key: ${archKey}`,
          `Inherits ${subfamilyId} topology & attention schedule`,
        ],
        isCustomCurated: true,
      }
    }
  }
  return null
}
