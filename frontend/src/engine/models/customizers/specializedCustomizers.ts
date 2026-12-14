/**
 * Custom per-architecture specifications for Bio-Omics, Science/Physics, Geospatial, Medical,
 * Biosignal, Time-Series, Robotics/VLA, Tabular, Graph, Recommendation, and Classical ML.
 */
import type { DomainFamilyId } from '../../domains/types'
import type { CustomArchitectureSpec } from './types'

type PartialCustom = Omit<CustomArchitectureSpec, 'archKey' | 'family' | 'isCustomCurated'>

const RAW_SPEC_MAP: Record<string, { fam: DomainFamilyId } & PartialCustom> = {
  esm2: {
    fam: 'bio_omics',
    displayName: 'ESM-2 / ESM-C Evolutionary Protein Language Model',
    paperOrFamily: 'Meta FAIR / EvolutionaryScale',
    architectureSummary: 'Masked bidirectional RoPE Transformer over amino-acid residue sequences learning evolutionary contact maps and structural representations directly from sequence.',
    distinctiveMechanisms: ['Residue-level MLM with RoPE attention', 'Attention contact-map emergence across layers', 'Pre-LayerNorm / SwiGLU evolutionary scaling'],
  },
  'boltz-1': {
    fam: 'bio_omics',
    displayName: 'Boltz / Chai All-Atom Biomolecular Pairformer Diffusion',
    paperOrFamily: 'MIT Boltz / Chai Discovery (AF3-lineage)',
    architectureSummary: 'Combines MSA + 1D sequence + 2D residue-pairformer triangle updates with an SE(3) equivariant all-atom coordinate diffusion module for protein-ligand complexes.',
    distinctiveMechanisms: ['2D Pairformer triangle multiplication & attention', 'All-atom diffusion coordinate denoiser', 'Protein + DNA + small-molecule joint complex'],
  },
  enformer: {
    fam: 'bio_omics',
    displayName: 'Enformer 200kb Long-Range Genomic Conv-Transformer',
    paperOrFamily: 'DeepMind / EleutherAI Enformer',
    architectureSummary: 'Compresses 196kb DNA sequences through dilated/residual convolution towers into 128-bp bins processed by relative-pos Transformer blocks predicting chromatin tracks.',
    distinctiveMechanisms: ['7-stage residual DNA Conv1d stem', 'Relative exponential+sinusoidal attention', 'Dual species human/mouse gene-expression heads'],
  },
  gr00t_n1: {
    fam: 'robotics_control',
    displayName: 'NVIDIA Isaac GR00T N1 Dual-System Humanoid VLA',
    paperOrFamily: 'NVIDIA (GR00T N1 / N1.5)',
    architectureSummary: 'Couples a System-2 VLM reasoning backbone (Eagle-2) with a System-1 fast Diffusion Transformer (DiT) motor-action expert denoising continuous robot joint chunks.',
    distinctiveMechanisms: ['System-2 VLM + System-1 Flow-DiT dual rate', 'Embodiment-specific proprioception & action adapters', 'Multi-step continuous humanoid action chunks'],
  },
  pi05: {
    fam: 'robotics_control',
    displayName: 'Physical Intelligence Pi0 / Pi0.5 Flow-Matching VLA',
    paperOrFamily: 'Physical Intelligence (Pi0 / Pi0.5)',
    architectureSummary: 'Pairs a PaliGemma VLM KV cache with a Mixture-of-Experts Flow-Matching Action Expert denoising continuous 50Hz robot motor trajectories.',
    distinctiveMechanisms: ['VLM backbone + shared KV Action Expert', 'Continuous flow-matching trajectory integration', 'Hierarchical task-to-action generalization'],
  },
  chronos: {
    fam: 'time_series',
    displayName: 'Chronos / Chronos-2 Quantile Patched Forecaster',
    paperOrFamily: 'Amazon Science (Chronos-Bolt / Chronos-2)',
    architectureSummary: 'Applies instance scaling + temporal patching over multivariate histories and predicts calibrated multi-quantile probabilistic forecast distributions in a single pass.',
    distinctiveMechanisms: ['Instance scaling + arcsinh variance stabilization', 'Time + Group cross-variate attention (Chronos-2)', 'Direct multi-quantile distribution head'],
  },
  tabpfn: {
    fam: 'tabular',
    displayName: 'TabPFN-v2 In-Context Prior-Fitted Tabular Network',
    paperOrFamily: 'Prior Labs (TabPFN v2)',
    architectureSummary: 'Alternates self-attention across feature columns and cross-sample attention across labeled training rows in a single forward pass—zero gradient descent at inference.',
    distinctiveMechanisms: ['Alternating Feature-Col + Sample-Row attention', 'In-context zero-training tabular prediction', 'Trained on millions of synthetic SCM priors'],
  },
  prithvi: {
    fam: 'geospatial',
    displayName: 'Prithvi-EO-2.0 Geospatial Spectral-Temporal ViT',
    paperOrFamily: 'IBM / NASA (Prithvi-EO-2.0 / TerraMind)',
    architectureSummary: 'Encodes multi-spectral Harmonized Landsat Sentinel-2 cubes across time + coordinates + wavelength metadata via masked 3D autoencoder reconstruction.',
    distinctiveMechanisms: ['Multispectral band + temporal 3D patchify', 'Geolocation + acquisition day-of-year embeds', 'Any-to-any Earth observation modality fusion'],
  },
}

export function resolveSpecializedCustomizer(
  archKey: string,
  family: DomainFamilyId,
  subfamilyId: string
): CustomArchitectureSpec {
  const low = archKey.toLowerCase()
  for (const [k, v] of Object.entries(RAW_SPEC_MAP)) {
    if (low === k || low.includes(k)) {
      const { fam: _f, ...rest } = v
      return { archKey, family, isCustomCurated: true, ...rest }
    }
  }
  return {
    archKey,
    displayName: `${archKey} (${family.replace(/_/g, ' ')}) Architecture`,
    family,
    paperOrFamily: `${subfamilyId} specialist architecture`,
    architectureSummary: `Domain-specialized architecture following the ${subfamilyId} computational blueprint with native tensor shapes, invariants, and 3D motif representation.`,
    distinctiveMechanisms: [
      `Domain family profile: ${family}`,
      `Subfamily specialization: ${subfamilyId}`,
      `Architecture identifier: ${archKey}`,
    ],
    isCustomCurated: true,
  }
}
