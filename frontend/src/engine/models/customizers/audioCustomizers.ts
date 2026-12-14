/**
 * Custom per-architecture specifications for Audio, Speech ASR, TTS, Codecs & Music generation.
 */
import type { CustomArchitectureSpec } from './types'

type PartialCustom = Omit<CustomArchitectureSpec, 'archKey' | 'family' | 'isCustomCurated'>

const RAW_AUDIO_SPECS: Record<string, PartialCustom> = {
  whisper: {
    displayName: 'Whisper Log-Mel Encoder-Decoder Multitask ASR',
    paperOrFamily: 'OpenAI (Whisper-Tiny..Large-v3 / Turbo)',
    architectureSummary: 'Converts 80/128-bin log-Mel spectrograms via two strided Conv1d stems + sinusoidal positions into a bidirectional Transformer encoder feeding a causal cross-attention text decoder.',
    distinctiveMechanisms: ['80/128-channel Log-Mel Conv1d 2x subsampler', 'Multitask special tokens (<|transcribe|>/<|translate|>)', 'Cross-attention acoustic-to-text decoding'],
  },
  wav2vec2: {
    displayName: 'Wav2Vec 2.0 / WavLM Raw-Waveform Masked Contrastive SSL',
    paperOrFamily: 'Meta AI (Wav2Vec2 / HuBERT / WavLM)',
    architectureSummary: 'Encodes raw 16kHz PCM audio through 7 temporal CNN feature extractor blocks followed by Gumbel-softmax/k-means masked latent quantization and a RoPE/rel-pos Transformer.',
    distinctiveMechanisms: ['7-layer 20ms-stride raw-waveform CNN encoder', 'Masked latent span prediction in Transformer', 'Rel-pos / gated relative position bias (WavLM)'],
  },
  cohere_asr_v2: {
    displayName: 'FastConformer CTC / RNN-T / Transcribe Streaming ASR',
    paperOrFamily: 'NVIDIA Parakeet / Canary & Cohere-Transcribe',
    architectureSummary: 'Downsamples Mel frames 8x using depthwise separable convolutions before FastConformer blocks (Macaron FFN + MHSA + Conv module) driving CTC or TDT transducer decoding.',
    distinctiveMechanisms: ['8x depthwise convolutional subsampling', 'Macaron-Net Half-FFN + Depthwise Conv + MHSA', 'Linear-time CTC / RNN-T / TDT alignment'],
  },
  musicgen: {
    displayName: 'MusicGen Single-Stage Delay-Pattern RVQ Audio LM',
    paperOrFamily: 'Meta AI (MusicGen / AudioGen)',
    architectureSummary: 'Models 4-codebook EnCodec discrete tokens concurrently using a staggered codebook delay pattern conditioned on frozen T5 text embeddings.',
    distinctiveMechanisms: ['Staggered 4-codebook delay interleaving', 'Cross-attention T5 text conditioning', '32kHz EnCodec discrete decoder reconstruction'],
  },
  dual_ar: {
    displayName: 'Dual-AR Coarse+Fine Depth Speech LM (Fish Speech / CSM)',
    paperOrFamily: 'Fish Audio / Sesame CSM / OpenAudio',
    architectureSummary: 'Separates slow semantic frame autoregression (Llama-style backbone) from fast multi-codebook acoustic refinement via an orthogonal Fast Depth Transformer per timestep.',
    distinctiveMechanisms: ['Slow temporal backbone + Fast depth codebook AR', 'Zero-phoneme G2P-free direct audio+text modeling', 'Firefly/Mimi neural audio codec reconstruction'],
  },
  diffrhythm: {
    displayName: 'DiffRhythm Diffusion Transformer Full-Song Latent Generator',
    paperOrFamily: 'ASLP-Lab (DiffRhythm-Base / Full)',
    architectureSummary: 'Generates complete stereo accompaniment + vocals in one non-autoregressive DiT forward diffusion sweep over continuous VAE latents conditioned on aligned lyrics.',
    distinctiveMechanisms: ['Non-autoregressive full-song latent DiT', 'Aligned lyric-timestep embedding conditioning', 'Stereo VAE waveform synthesis'],
  },
  acestep: {
    displayName: 'ACE-Step / Stable Audio Flow-Matching Music DiT',
    paperOrFamily: 'ACE-Step / Stability Stable Audio',
    architectureSummary: 'Applies linear Transformer/DiT flow matching over DCAE/Oobleck continuous audio latents paired with Lyric Encoder + Speaker/Style Conditioning for rapid full-track synthesis.',
    distinctiveMechanisms: ['Flow-matching DiT with linear/rope attention', 'Deep Compression Audio Autoencoder (DCAE)', 'Joint lyric + genre + timbre conditioning'],
  },
  vits: {
    displayName: 'VITS End-to-End Conditional VAE + Normalizing Flow TTS',
    paperOrFamily: 'Kim et al. / Meta MMS-TTS',
    architectureSummary: 'Links a posterior acoustic encoder, normalizing flow prior, stochastic duration predictor, and HiFi-GAN waveform generator directly end-to-end.',
    distinctiveMechanisms: ['Monotonic Alignment Search (MAS) duration aligner', 'Affine coupling Normalizing Flow prior', 'Integrated HiFi-GAN multi-period discriminator generator'],
  },
  seamless_m4t_v2: {
    displayName: 'SeamlessM4T v2 Unified Multilingual Speech-to-Speech & ASR',
    paperOrFamily: 'Meta AI (SeamlessM4T v2)',
    architectureSummary: 'Couples a 24-layer w2v-BERT 2.0 Conformer speech encoder with a non-autoregressive UnitY text-to-unit translator and HiFi-GAN vocoder for 100-language S2TT, ASR, and S2ST.',
    distinctiveMechanisms: ['UnitY hierarchical Conformer -> Text -> Acoustic Unit decoder', 'Monotonic multi-head attention streaming T2U aligner', 'Multilingual HiFi-GAN waveform vocoder'],
  },
  llm_codec_tts: {
    displayName: 'LLM-Backbone Neural Codec Speech Synthesizer',
    paperOrFamily: 'Orpheus / Llasa / OuteTTS / NeuTTS / Maya1',
    architectureSummary: 'Adapts a pretrained causal LLM backbone (Llama / Qwen2) with expanded neural audio codec token vocabularies to autoregressively synthesize expressive zero-shot speech.',
    distinctiveMechanisms: ['Llama/Qwen2 Transformer over discrete audio codec tokens', 'Special speech start/end & emotion/voice conditioning tokens', 'Zero-shot acoustic reconstruction via neural audio decoder'],
  },
  tangoflux: {
    displayName: 'TangoFlux & Spectrogram Rectified-Flow Audio Diffusion',
    paperOrFamily: 'DeCLAP / Riffusion / TangoFlux',
    architectureSummary: 'Applies MMDiT/Flux or latent U-Net denoising trajectories over DAC/VAE audio or spectrogram latents conditioned on duration and CLAP/Flan-T5 text prompts.',
    distinctiveMechanisms: ['CLAP / T5 text + audio duration conditioning', 'Latent MMDiT / U-Net iterative denoising', 'Stable-Audio VAE or neural vocoder waveform synthesis'],
  },
}

export function resolveAudioCustomizer(
  archKey: string,
  subfamilyId: string
): CustomArchitectureSpec | null {
  const low = archKey.toLowerCase()
  const exact = RAW_AUDIO_SPECS[low]
  if (exact) {
    return { archKey, family: 'audio', isCustomCurated: true, ...exact }
  }
  if (/cosyvoice|f5-tts|kokoro|bigvgan|styletts/i.test(low)) {
    return {
      archKey,
      displayName: `High-Fidelity Flow/Vocoder Speech Synthesis (${archKey})`,
      family: 'audio',
      paperOrFamily: `${archKey} Speech Generation`,
      architectureSummary: 'Synthesizes natural expressive prosody and zero-shot voice cloning via conditional flow matching or harmonic iSTFT neural vocoding.',
      distinctiveMechanisms: ['Speaker timbre + semantic token disentanglement', 'ODE flow-matching or BigVGAN/iSTFTNet synthesis', 'Sub-frame phase coherence'],
      isCustomCurated: true,
    }
  }
  if (/stt|tts|moshi|kyutai|bark|mimi/i.test(low)) {
    return {
      archKey,
      displayName: `Streaming Dual-Stream / RVQ Speech Model (${archKey})`,
      family: 'audio',
      paperOrFamily: `${archKey} Conversational Speech`,
      architectureSummary: 'Jointly models user and system acoustic RVQ streams over Mimi codebooks with causal depth transformers for sub-200ms dialogue latency.',
      distinctiveMechanisms: ['Temporal + Depth hierarchical AR transformers', 'Residual Vector Quantizer (RVQ) streaming frames', 'Full-duplex turn-taking modeling'],
      isCustomCurated: true,
    }
  }
  return {
    archKey,
    displayName: `${archKey} Audio / Speech Architecture`,
    family: 'audio',
    paperOrFamily: `${subfamilyId} acoustic pipeline`,
    architectureSummary: 'Transforms raw PCM waveforms or Mel spectrograms through acoustic encoders, discrete RVQ/flow stages, and phase-coherent synthesis heads.',
    distinctiveMechanisms: ['Time-frequency spectrogram or waveform filterbank', 'Discrete acoustic tokens or continuous latents', `Subfamily topology: ${subfamilyId}`],
    isCustomCurated: true,
  }
}
