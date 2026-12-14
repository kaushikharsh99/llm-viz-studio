<h1 align="center">LLMViz Studio</h1>

<p align="center">
  <strong>Interactive 2D Architecture Diagrams, WebGL2 3D Tensor Atlas &amp; Live Forward-Pass Explanations for Modern AI Models</strong>
</p>

<p align="center">
  <a href="https://llm-viz-studio.vercel.app/"><img src="https://img.shields.io/badge/Live%20App-llm--viz--studio.vercel.app-0f766e?style=flat-square" alt="Live App" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-334155?style=flat-square" alt="License: Apache 2.0" /></a>
  <img src="https://img.shields.io/badge/Domain%20Families-18-164e63?style=flat-square" alt="18 Domain Families" />
  <img src="https://img.shields.io/badge/Subfamilies-268-312e81?style=flat-square" alt="268 Subfamilies" />
  <img src="https://img.shields.io/badge/Runtime-100%25%20Client--Side-1e293b?style=flat-square" alt="100% Client-Side" />
</p>

<p align="center">
  <a href="https://llm-viz-studio.vercel.app/">Try Live Studio</a> ·
  <a href="#screenshots--demo">Screenshots &amp; Demo</a> ·
  <a href="#key-features">Key Features</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

---

**LLMViz Studio** turns any public Hugging Face repository (or local `.safetensors` / `config.json` / `model_index.json` files) into publication-grade 2D vector diagrams, interactive Three.js WebGL2 3D tensor worlds, and animated step-by-step forward-pass explanations.

It runs **100% client-side in your browser** using bounded HTTP `Range` requests to read SafeTensors header metadata — **no model weight downloads, no GPUs, no API keys, and no backend server required.**

---

## Screenshots & Demo

### Live Explanation Mode (3D Walkthrough & Forward-Pass Animations)

<p align="center">
  <video src="docs/media/demo.mp4" controls autoplay loop muted playsinline width="100%"></video>
</p>

<p align="center">
  <a href="docs/media/demo.mp4"><strong>Watch 1600×900 30 fps HD Demo Video (<code>docs/media/demo.mp4</code>)</strong></a> · Watch Live Explanation: synchronized <code>Qwen/Qwen3-0.6B</code> 3D forward-pass animation &amp; animated Step Cards
</p>

| 2D Architecture Diagram (`Qwen/Qwen4-35B-A3B` MoE) | Interactive 3D Tensor Atlas (`Qwen/Qwen4-35B-A3B` MoE) |
| :---: | :---: |
| <img src="docs/media/showcase-2d.png" alt="Unified 2D Architecture Diagram (Qwen4-35B-A3B MoE)" width="100%" /> | <img src="docs/media/showcase-3d.png" alt="Interactive WebGL2 3D Tensor Atlas (Qwen4-35B-A3B MoE)" width="100%" /> |
| *Clean flat-vector 2D architecture diagram (`Qwen/Qwen4-35B-A3B` MoE)* | *WebGL2 GLSL3 3D Tensor Atlas with layer/expert blocks &amp; SafeTensors verification (`Qwen/Qwen4-35B-A3B`)* |

---

## Key Features

### 1. Broad Architecture Coverage (`18` Domain Families · `268` Subfamilies)
Supports both custom handcrafted model templates and composable domain topologies across Hugging Face `Transformers`, `Diffusers` (`model_index.json`), `timm`, `sentence-transformers`, `peft`, and standalone SafeTensors checkpoints:
- **Text & Sequence Models:** Dense & MoE LLMs (`Llama`, `Qwen 2/2.5/3/3.5/4`, `DeepSeek-V2/V3/R1` MLA, `Gemma 2/3` sandwich norms, `OLMo 2/3`, `SmolLM3` RoPE/NoPE, `Mixtral`, `Phi-3/4`, `Falcon`, `GPT-2/OPT/BLOOM`), State-Space & Linear RNNs (`Mamba / Mamba-2`, `Jamba`, `RWKV`, `xLSTM`), Encoder-Only (`BERT`, `RoBERTa`, `DeBERTa`, `ModernBERT`, `NomicBERT`), and Encoder-Decoder (`T5`, `BART`, `Chronos`).
- **Vision, Diffusion & Video:** Pure Vision encoders (`ViT`, `CLIP`, `SigLIP / SigLIP2`, `DINOv2`, `Swin`, `ConvNeXt`), object detectors & segmenters (`DETR`, `RT-DETR`, `SAM 1-3`, `Mask2Former`), Latent Diffusion & Rectified Flow (`SDXL U-Net`, `FLUX / SD3 / Z-Image MMDiT`, `PixArt`, `ControlNet`), and Video generators (`Wan`, `LTX`, `CogVideoX`, `VideoMAE`).
- **Multimodal & Audio:** VLMs (`Qwen2.5-VL`, `Qwen3-VL`, `Qwen3.5`, `Qwen4`, `Llama-3.2-Vision`, `Mistral3 / Pixtral`, `Gemma 3`, `LLaVA`, `InternVL`, `Florence-2`, `Phi-3.5-Vision`) plus Audio/Speech (`Whisper`, `Wav2Vec2`, `HuBERT`, `Conformer`, neural codecs & TTS).
- **Specialized ML Domains:** `Spatial 3D`, `Time Series`, `Graph (GNN)`, `Tabular`, `Recommendation`, `Science & Physics`, `Bio & Omics`, `Robotics & VLA`, `World Models`, `Geospatial`, `Medical`, `Biosignal`, and `Classical ML`.

### 2. Unified Non-Gradient 2D Architecture Diagrams
- Clean, readable flat vector SVGs inspired by Sebastian Raschka's architecture schematics (`1 · Overview`, `2 · Modules`, `3 · Deep`).
- Synchronized outer containers, left curly-brace repeat blocks (`N ×`), right orthogonal residual rails (`⊕`), left conditioning pills, branching dual streams, non-overlapping magnified sub-module insets, and high-DPI SVG/PNG export.

### 3. Interactive 3D Tensor Atlas (WebGL2 `GLSL3`)
- Custom `GLSL3` shader rendering zoom-adaptive `1` / `16` / `256` cell grids, bevels, attention mask hatching (causal, sliding window, bidirectional, prefix-bidirectional), `Compact / Standard / Spread` spacing, section camera shortcuts (`Fit model`), Orbit/Pan/Zoom, and hover dependency tracing.

### 4. Watch Live Explanation (3D Walkthrough + Synchronized Step Cards)
- Unified interactive walkthrough modal pairing real-time 3D tensor animation (`Scene3DCanvas`) with domain-specific 2D Step Cards (`TourStepVisual` & `ComponentStepVisuals`), playback controls (`0.5x`, `1x`, `2x`, `Space`, `Left`/`Right`, `Esc`), and an instant full-size windowed loading skeleton.

### 5. Zero-Fabrication Verification & Community Feedback
- **Bounded HTTP Range Verification:** Reads only SafeTensors header bytes (`model.safetensors.index.json` / `model.safetensors`), aborting un-ranged `200` weight streams and surfacing explicit provenance badges (`SafeTensors Verified`, `Partial Shards`, `Mismatch Warning`, `Config Estimate`).
- **Side-by-Side Model Comparison & Search:** Search live on Hugging Face, compare compatible architectures side-by-side, inspect individual submodules in Focus Mode, and toggle system-aware Light/Dark mode.
- **Built-in Request & Error Reporting:** Auto-discovered models display an unobtrusive notice with **Request Custom 3D / Live Explanation**, while custom-authored models provide a **Report Error** button to pre-fill an issue or copy diagnostics cleanly.

---

## Quick Start

### Browser App (Frontend Only — Recommended)

Requirements: **Node.js 20+** and **npm**.

```bash
git clone https://github.com/kaushikharsh99/llm-viz-studio.git
cd llm-viz-studio

npm --prefix frontend install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173).

### Production Build & Bundle Check

```bash
npm run build
```

Type-checks with `tsc -b` and outputs the static SPA bundle in `frontend/dist/`.

### Optional FastAPI Parity Backend

If you want local Python parity endpoints (`/api/v1/models/*` and CairoSVG exports alongside the frontend):

```bash
./start.sh
```

Or run the backend manually (`Python 3.11+`):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e "./backend[dev]"
PYTHONPATH=backend uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Docker Compose stack (`frontend :8080` + `backend :8000`):

```bash
docker compose up --build
```

---

## Testing & Verification

| Command | What It Checks |
| --- | --- |
| `npm run check` | Fast pre-PR gate: hygiene check, `tsc -b`, Vitest suite, production bundle budget (`<= 750 kB`/chunk), Python compile/Ruff lint, offline Pytest |
| `npm run check:all` | Everything in `npm run check` **plus** all `268/268` subfamily gate tests & Chromium Headless WebGL2 E2E smoke test |
| `npm test` | Frontend Vitest unit & integration suite (`vitest run`) |
| `npm run test:backend` | Offline FastAPI & parity Pytest suite (`pytest backend/tests -q -k "not live"`) |
| `python3 scripts/test_detailed_subfamilies.py --all` | Validates all `268/268` subfamilies across classification, IR, 2D SVG, 3D Atlas & walkthrough steps |
| `npm run test:e2e` | Chromium headless WebGL2 smoke suite (`scripts/e2e_webgl_smoke.py`) |

---

## Documentation

| Document | Description |
| --- | --- |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Contributor setup, conventions (Zero-Fabrication & Zero-Emoji), and PR workflow |
| [AGENTS.md](AGENTS.md) | Developer/agent quick map, decision table, invariants, and doc-sync rules |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Config parsing (`ArchSpec`), bounded Range verification, `ArchitectureIR` & backend parity |
| [docs/SUPPORTED_ARCHITECTURES.md](docs/SUPPORTED_ARCHITECTURES.md) | Detailed support matrix for native LLMs, Vision encoders, VLMs, tensor rules & parity |
| [docs/DIAGRAMS_2D.md](docs/DIAGRAMS_2D.md) | 2D semantic trees, composable Raschka-style rendering, box sizing, corridors & SVG export |
| [docs/DIAGRAMS_3D_AND_TOUR.md](docs/DIAGRAMS_3D_AND_TOUR.md) | Modular 3D Atlas plugins, WebGL2 `GLSL3` shaders, Orbit/Pan/Zoom & Live Explanation |
| [docs/VISION_AND_VLM.md](docs/VISION_AND_VLM.md) | Vision stems, multimodal projectors/mergers, fusion strategies & multi-stage controls |
| [docs/DETAILED_SUBFAMILY_CHECKLIST.md](docs/DETAILED_SUBFAMILY_CHECKLIST.md) | Complete `268/268` interactive checklist across all 18 AI domain families |
| [docs/ARCHITECTURE_TAXONOMY_AND_PRIORITY_ROADMAP.md](docs/ARCHITECTURE_TAXONOMY_AND_PRIORITY_ROADMAP.md) | Unified Transformers `5.27.1` / Diffusers `0.43.0` + 18-family priority taxonomy |
| [docs/MODEL_SUPPORT_CHECKLIST.md](docs/MODEL_SUPPORT_CHECKLIST.md) | Top 100 Hugging Face models support audit and roadmap tracker |

---

## Contributing

Contributions are welcome! Whether you want to improve an architectural formula, add a Hugging Face `model_type` alias, sharpen a 2D/3D diagram, or fix a bug:

1. Check open [Issues](https://github.com/kaushikharsh99/llm-viz-studio/issues) or use **Report Error** / **Request Custom 3D / Live Explanation** directly in the web app.
2. Read [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md).
3. Branch off `main`, make focused changes, ensure `npm run check` passes cleanly, and open a Pull Request.

---

## License

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution details.
