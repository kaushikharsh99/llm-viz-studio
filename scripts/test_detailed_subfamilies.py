#!/usr/bin/env python3
"""Strict automated quality-gate test across detailed subfamilies tracked in docs/DETAILED_SUBFAMILY_CHECKLIST.md.

Verifies every `[x]` subfamily across BOTH:
1. Python backend domain classification (`backend/app/engine/domains.py`)
2. Live TypeScript engine execution (2D SVG, 3D Tensor Atlas flows & blocks, FlowTimeline >= 10 steps,
   multi-sentence Watch Live Explanation narration & legends, and Walkthrough steps).

Usage:
  python3 scripts/test_detailed_subfamilies.py            # Verify all `[x]` checked subfamilies (plus catalog sanity)
  python3 scripts/test_detailed_subfamilies.py --all        # Run strict check across all 268 catalog entries (reports gaps)
"""

from __future__ import annotations

import argparse
import glob
import json
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.engine.domains import classify_domain_architecture  # noqa: E402

NATIVE_FIXTURES: dict[str, dict] = {
    "text.causal_dense_llm": {"model_type": "llama", "hidden_size": 4096, "intermediate_size": 11008, "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 32000},
    "text.causal_parallel_block": {"model_type": "gpt_neox", "hidden_size": 6144, "num_hidden_layers": 44, "num_attention_heads": 64, "vocab_size": 50432, "use_parallel_residual": True},
    "text.causal_moe": {"model_type": "qwen3_moe", "hidden_size": 2048, "intermediate_size": 6144, "moe_intermediate_size": 768, "num_hidden_layers": 48, "num_attention_heads": 32, "num_key_value_heads": 4, "num_experts": 128, "num_experts_per_tok": 8, "vocab_size": 151936},
    "text.causal_mla": {"model_type": "deepseek_v3", "hidden_size": 7168, "intermediate_size": 18432, "num_hidden_layers": 61, "num_attention_heads": 128, "kv_lora_rank": 512, "q_lora_rank": 1536, "qk_rope_head_dim": 64, "qk_nope_head_dim": 128, "v_head_dim": 128, "n_routed_experts": 256, "num_experts_per_tok": 8, "vocab_size": 129280},
    "text.encoder_only_postln": {"model_type": "bert", "hidden_size": 768, "intermediate_size": 3072, "num_hidden_layers": 12, "num_attention_heads": 12, "vocab_size": 30522},
    "text.encoder_only_rope": {"model_type": "modernbert", "hidden_size": 768, "intermediate_size": 1152, "num_hidden_layers": 22, "num_attention_heads": 12, "vocab_size": 50368},
    "text.encoder_decoder": {"model_type": "t5", "d_model": 512, "d_ff": 2048, "num_layers": 6, "num_decoder_layers": 6, "num_heads": 8, "vocab_size": 32128, "is_encoder_decoder": True},
    "text.sparse_indexer_llm": {"model_type": "deepseek_v32", "hidden_size": 7168, "intermediate_size": 18432, "num_hidden_layers": 61, "num_attention_heads": 128, "index_topk": 2048, "vocab_size": 129280},
    "text.hybrid_linear_attention": {"model_type": "qwen3_5_text", "hidden_size": 4096, "intermediate_size": 11008, "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8, "linear_num_key_heads": 16, "linear_num_value_heads": 32, "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"], "vocab_size": 151936},
    "vision.isotropic_vit": {"model_type": "vit", "hidden_size": 768, "intermediate_size": 3072, "num_hidden_layers": 12, "num_attention_heads": 12, "image_size": 224, "patch_size": 16, "num_channels": 3},
    "vision.siglip_naflex_pooler": {"model_type": "siglip2", "hidden_size": 1152, "intermediate_size": 4304, "num_hidden_layers": 27, "num_attention_heads": 16, "patch_size": 16, "image_size": 224, "vision_use_head": True},
    "vision.hierarchical_transformer": {"model_type": "swin", "embed_dim": 96, "depths": [2, 2, 6, 2], "num_heads": [3, 6, 12, 24], "image_size": 224, "patch_size": 4, "window_size": 7},
    "vision.windowed_plus_global_vit": {"model_type": "mllama_vision_model", "hidden_size": 1280, "intermediate_size": 5120, "num_hidden_layers": 32, "num_attention_heads": 16, "image_size": 560, "patch_size": 14, "vision_global_layers": [3, 7, 15, 23, 31]},
    "multimodal.token_fusion_mlp": {"model_type": "llava", "vision_config": {"model_type": "clip_vision_model", "hidden_size": 1024, "intermediate_size": 4096, "num_hidden_layers": 24, "num_attention_heads": 16, "image_size": 336, "patch_size": 14}, "text_config": {"model_type": "llama", "hidden_size": 4096, "intermediate_size": 11008, "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 32064}},
    "multimodal.spatial_merger_vlm": {"model_type": "qwen2_5_vl", "vision_config": {"model_type": "qwen2_5_vl", "hidden_size": 1280, "intermediate_size": 3420, "depth": 32, "num_heads": 16, "patch_size": 14, "spatial_merge_size": 2, "out_hidden_size": 3584}, "text_config": {"model_type": "qwen2_5_vl_text", "hidden_size": 3584, "intermediate_size": 18944, "num_hidden_layers": 28, "num_attention_heads": 28, "num_key_value_heads": 4, "vocab_size": 152064}},
    "multimodal.cross_attention_vlm": {"model_type": "mllama", "vision_config": {"model_type": "mllama_vision_model", "hidden_size": 1280, "intermediate_size": 5120, "num_hidden_layers": 32, "num_attention_heads": 16, "image_size": 560, "patch_size": 14}, "text_config": {"model_type": "mllama_text_model", "hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 40, "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 128256, "cross_attention_layers": [3, 8, 13, 18, 23, 28, 33, 38]}},
    "multimodal.vision_encoder_decoder": {"model_type": "florence2", "vision_config": {"model_type": "florence2_vision", "hidden_size": 1024, "intermediate_size": 4096, "num_hidden_layers": 12, "num_attention_heads": 16, "image_size": 768, "patch_size": 16}, "text_config": {"model_type": "bart", "d_model": 1024, "d_ff": 4096, "encoder_layers": 12, "decoder_layers": 12, "encoder_attention_heads": 16, "decoder_attention_heads": 16, "vocab_size": 51289, "is_encoder_decoder": True}},
    "time_series.encoder_forecaster": {"model_type": "moirai", "d_model": 768, "num_layers": 12, "num_heads": 12},
}


def load_checklist() -> tuple[list[str], list[str], int]:
    path = ROOT / "docs" / "DETAILED_SUBFAMILY_CHECKLIST.md"
    txt = path.read_text(encoding="utf-8")
    row_re = re.compile(r"^\|\s*`\[([ x])\]`\s*\|\s*`P\d`\s*\|\s*`([a-z0-9_]+\.[a-z0-9_]+)`\s*\|", re.MULTILINE)
    checked: list[str] = []
    pending: list[str] = []
    for st, sid in row_re.findall(txt):
        if st == "x":
            checked.append(sid)
        else:
            pending.append(sid)
    return checked, pending, len(checked) + len(pending)


def load_catalog() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for f in sorted(glob.glob(str(ROOT / "frontend" / "src" / "engine" / "domains" / "subfamilies" / "*.json"))):
        for entry in json.loads(pathlib.Path(f).read_text(encoding="utf-8")):
            out[entry["id"]] = entry
    return out


def synth_config(entry: dict) -> dict:
    sid = entry["id"]
    if sid in NATIVE_FIXTURES:
        return NATIVE_FIXTURES[sid]
    cfg: dict = {"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12}
    if entry.get("diffusersClasses"):
        cfg["_class_name"] = entry["diffusersClasses"][0]
    elif entry.get("modelTypes"):
        cfg["model_type"] = entry["modelTypes"][0]
    elif entry.get("architectures"):
        cfg["architectures"] = [entry["architectures"][0]]
        cfg["model_type"] = sid.split(".")[1]
    else:
        cfg["model_type"] = sid.split(".")[1]
    for k in entry.get("configKeys") or []:
        cfg[k] = ["sliding_attention", "full_attention"] if k == "layer_types" else 8
    return cfg


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify detailed LLM-grade quality across checked subfamilies.")
    parser.add_argument("--all", action="store_true", help="Check all 268 subfamilies regardless of [x] status.")
    args = parser.parse_args()

    checked, pending, total_rows = load_checklist()
    catalog = load_catalog()
    if len(catalog) != 268 or total_rows != 268:
        print(f"FAIL: catalog={len(catalog)}, checklist_rows={total_rows} (expected 268)")
        return 1

    target_ids = sorted(catalog.keys()) if args.all else checked
    if not target_ids:
        print("OK: 0 subfamilies checked so far; catalog/checklist aligned (268 rows).")
        return 0

    # 1. Python classifier parity check
    py_failures: list[str] = []
    cases_payload = []
    for sid in target_ids:
        entry = catalog.get(sid)
        if not entry:
            py_failures.append(f"{sid}: missing from JSON catalog")
            continue
        cfg = synth_config(entry)
        py_cls, _, _ = classify_domain_architecture(raw_cfg=cfg, model_id=f"test/{sid}")
        if py_cls.subfamilyId != sid:
            py_failures.append(f"{sid}: Python classified as {py_cls.subfamilyId}")
        cases_payload.append({
            "id": sid,
            "native": bool(entry.get("usesNativeTransformerRenderer")),
            "stageCount": len(entry.get("stages") or []),
            "cfg": cfg,
        })

    if py_failures:
        print("PYTHON CLASSIFICATION FAILURES:")
        for msg in py_failures:
            print(" ", msg)
        return 1

    # 2. TypeScript full pipeline verification via esbuild + node
    ts_driver = f"""
import fs from 'node:fs'
import {{ parseConfig }} from '{(ROOT / "frontend/src/engine/spec").as_posix()}'
import {{ buildArchitectureIR }} from '{(ROOT / "frontend/src/engine/ir/architectureIR").as_posix()}'
import {{ buildSemanticTree }} from '{(ROOT / "frontend/src/engine/semantic/tree").as_posix()}'
import {{ computeDiagramLayout }} from '{(ROOT / "frontend/src/engine/semantic/layout").as_posix()}'
import {{ renderSemanticDiagram }} from '{(ROOT / "frontend/src/engine/semantic/render").as_posix()}'
import {{ buildModelAtlas }} from '{(ROOT / "frontend/src/visualization/diagram/atlas/buildAtlas").as_posix()}'
import {{ buildFlowTimeline, tokenizeEffectivePrompt, buildVisionPatches }} from '{(ROOT / "frontend/src/engine/semantic/flowSimulation").as_posix()}'
import {{ getWalkthroughSteps }} from '{(ROOT / "frontend/src/engine/semantic/walkthroughSteps").as_posix()}'
import {{ narrateStage }} from '{(ROOT / "frontend/src/visualization/diagram/scene3dNarration").as_posix()}'

const cases = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'))
const state = {{ preset: 3, expandedIds: new Set(), collapsedIds: new Set(), selectedLayer: 0, selectedVisionLayer: 0, selectedNodeId: null, focusedNodeId: null }}
const errors = []
for (const c of cases) {{
  try {{
    const spec = parseConfig(c.cfg, `test/${{c.id}}`)
    if (spec.domainClassification?.subfamilyId !== c.id) {{
      errors.push(`${{c.id}}: TS classified as ${{spec.domainClassification?.subfamilyId}}`)
      continue
    }}
    const ir = buildArchitectureIR(spec)
    if (!ir) {{ errors.push(`${{c.id}}: null ArchitectureIR`); continue }}
    const tree = buildSemanticTree(spec, [], 0, 0)
    const layout = computeDiagramLayout(tree, spec, state)
    const svg = renderSemanticDiagram(layout, spec, state)
    if (!svg.includes('<svg') || layout.allNodes.size === 0) {{
      errors.push(`${{c.id}}: invalid 2D SVG`)
      continue
    }}
    const tokens = spec.modality !== 'vision' ? tokenizeEffectivePrompt('Sample test prompt', spec) : []
    const grid = spec.vision ? buildVisionPatches(spec) : null
    const atlas = buildModelAtlas(spec, {{ preset: 3, selectedLayer: 0, selectedVisionLayer: 0, tokens, grid }})
    if (atlas.blocks.length < 6 || atlas.sections.length === 0) {{
      errors.push(`${{c.id}}: sparse 3D Atlas (blocks=${{atlas.blocks.length}})`)
      continue
    }}
    const flow = buildFlowTimeline(spec, tree, layout, {{ prompt: 'Sample test prompt', preset: 3, selectedLayer: 0, selectedVisionLayer: 0 }})
    if (flow.length < 10) {{
      errors.push(`${{c.id}}: too few Watch Live steps (${{flow.length}} < 10)`)
      continue
    }}
    const missingFlows = flow.filter(st => !atlas.flows.has(st.id)).map(st => st.id)
    if (missingFlows.length > 0) {{
      errors.push(`${{c.id}}: missing 3D Atlas flows: ${{missingFlows.join(',')}}`)
      continue
    }}
    const texts = tokens.map(t => t.text)
    const sparseNarr = flow.filter(st => {{
      const n = narrateStage(st, {{ spec, tokens: texts, grid, layer: 0, visionLayer: 0 }})
      return !n.headline || (n.legend.length === 0 && n.body.length <= 1)
    }})
    if (sparseNarr.length > 0) {{
      errors.push(`${{c.id}}: sparse Watch Live Explanation on ${{sparseNarr.map(x => x.id).join(',')}}`)
      continue
    }}
    const walk = getWalkthroughSteps(spec, tree, layout, 3, 0, 0)
    if (walk.length < (c.native ? 4 : 10) || walk.some(w => !w.title || !w.summary || !w.formula)) {{
      errors.push(`${{c.id}}: incomplete walkthrough steps (count=${{walk.length}})`)
      continue
    }}
  }} catch (e) {{
    errors.push(`${{c.id}}: exception ${{e?.message ?? e}}`)
  }}
}}
console.log(`VERIFIED SUBFAMILIES: passed=${{cases.length - errors.length}}/${{cases.length}}, failures=${{errors.length}}`)
if (errors.length > 0) {{
  for (const err of errors.slice(0, 40)) console.log('  -', err)
  process.exit(1)
}}
"""

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        payload_path = tmp_dir / "cases.json"
        ts_path = tmp_dir / "verify.ts"
        mjs_path = tmp_dir / "verify.mjs"
        payload_path.write_text(json.dumps(cases_payload), encoding="utf-8")
        ts_path.write_text(ts_driver, encoding="utf-8")
        esbuild = ROOT / "frontend" / "node_modules" / ".bin" / "esbuild"
        bundle_res = subprocess.run(
            [str(esbuild), str(ts_path), "--bundle", "--platform=node", "--format=esm", f"--outfile={mjs_path}"],
            cwd=str(ROOT / "frontend"),
            capture_output=True,
            text=True,
        )
        if bundle_res.returncode != 0:
            print(bundle_res.stdout)
            print(bundle_res.stderr)
            return bundle_res.returncode

        node_res = subprocess.run(["node", str(mjs_path), str(payload_path)], capture_output=True, text=True)
        print(node_res.stdout.strip())
        if node_res.stderr.strip():
            print(node_res.stderr.strip())
        if node_res.returncode != 0:
            return node_res.returncode

    print(f"CHECKLIST PROGRESS: checked={len(checked)}/{total_rows}, pending={len(pending)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
