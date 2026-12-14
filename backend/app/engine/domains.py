"""Canonical 18 Level-One Domain Families & P0 classification pipeline for Python parity."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

_REPO_CATALOG = (
    Path(__file__).resolve().parents[3]
    / "frontend"
    / "src"
    / "engine"
    / "domains"
    / "catalog.json"
)

_FALLBACK_FAMILIES: list[dict[str, Any]] = [
    {"id": "text", "label": "Text & Sequence Language Models", "shortLabel": "Text / LLM"},
    {"id": "vision", "label": "Computer Vision & Image Generation", "shortLabel": "Vision"},
    {"id": "video", "label": "Video & Spatiotemporal Models", "shortLabel": "Video"},
    {"id": "audio", "label": "Audio, Speech & Music", "shortLabel": "Audio / Speech"},
    {"id": "multimodal", "label": "Multimodal & Vision-Language Systems", "shortLabel": "Multimodal / VLM"},
    {"id": "spatial_3d", "label": "Spatial 3D, Geometry & Reconstruction", "shortLabel": "Spatial 3D"},
    {"id": "time_series", "label": "Time Series & Temporal Forecasting", "shortLabel": "Time Series"},
    {"id": "graph", "label": "Graph & Geometric Relational Learning", "shortLabel": "Graph / GNN"},
    {"id": "tabular", "label": "Tabular & Structured Data", "shortLabel": "Tabular"},
    {"id": "recommendation", "label": "Recommendation, Retrieval & Ranking", "shortLabel": "Recommendation"},
    {"id": "science_physics", "label": "Scientific ML & Physics Operators", "shortLabel": "Science / Physics"},
    {"id": "bio_omics", "label": "Biology, Proteins, Genomics & Omics", "shortLabel": "Bio / Omics"},
    {"id": "robotics_control", "label": "Robotics, Control & Embodied Policies", "shortLabel": "Robotics / RL"},
    {"id": "world_models", "label": "World Models & Latent Environment Simulators", "shortLabel": "World Models"},
    {"id": "geospatial", "label": "Geospatial & Earth Observation", "shortLabel": "Geospatial / EO"},
    {"id": "medical", "label": "Medical Imaging & Clinical Systems", "shortLabel": "Medical / Clinical"},
    {"id": "biosignal", "label": "Physiological Biosignals (ECG / EEG / EMG)", "shortLabel": "Biosignal"},
    {"id": "classical_ml", "label": "Classical & Non-Neural Statistical ML", "shortLabel": "Classical ML"},
]

_SUBCONFIG_SUFFIX_RE = re.compile(
    r"(?:_text_model|_vision_model|_vision_tower|_text_encoder|_vision_encoder|_audio_encoder|_encoder|_decoder|_backbone)$"
)

_COMPOSITE_WRAPPER_TYPES = {
    "encoder-decoder",
    "encoder_decoder",
    "vision-encoder-decoder",
    "vision_encoder_decoder",
    "speech-encoder-decoder",
    "speech_encoder_decoder",
    "vision-text-dual-encoder",
    "vision_text_dual_encoder",
    "rag",
    "bert-generation",
}


def load_domain_catalog() -> dict[str, Any]:
    if _REPO_CATALOG.exists():
        catalog = json.loads(_REPO_CATALOG.read_text(encoding="utf-8"))
        sub_dir = _REPO_CATALOG.parent / "subfamilies"
        subs: list[dict[str, Any]] = list(catalog.get("subfamilies") or [])
        if sub_dir.exists():
            for path in sorted(sub_dir.glob("*.json")):
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    subs.extend(loaded)
        catalog["subfamilies"] = subs
        return catalog
    return {"version": 1, "families": _FALLBACK_FAMILIES, "subfamilies": []}


CATALOG = load_domain_catalog()
DOMAIN_FAMILY_MAP: dict[str, dict[str, Any]] = {
    f["id"]: f for f in CATALOG.get("families", _FALLBACK_FAMILIES)
}

_MODULAR_REPO_MAP: dict[str, tuple[str, str]] = {}
_MODELS_FAM_DIR = _REPO_CATALOG.parent.parent / "models" / "families"
if _MODELS_FAM_DIR.exists():
    for _fp in sorted(_MODELS_FAM_DIR.glob("*.json")):
        try:
            _mf = json.loads(_fp.read_text(encoding="utf-8"))
            for _arch in _mf.get("architectures") or []:
                _sid = _arch.get("subfamilyId") or ""
                _ak = _arch.get("archKey") or ""
                for _r in _arch.get("repos") or []:
                    _MODULAR_REPO_MAP[str(_r).lower()] = (_sid, _ak)
        except Exception:
            pass


class QuantizationInfo(BaseModel):
    method: str
    bits: int | None = None
    groupSize: int | None = None


class PerLayerSchedule(BaseModel):
    layerTypes: list[str] | None = None
    mlpLayerTypes: list[str] | None = None
    headsPerLayer: list[int] | None = None
    kvHeadsPerLayer: list[int] | None = None
    mtpLayerTypes: list[str] | None = None
    hasHeterogeneousSchedule: bool = False


class DomainClassification(BaseModel):
    domainFamily: str
    domainLabel: str
    subfamilyId: str
    subfamilyLabel: str
    archPluginId: str | None = None
    inspectionMode: str = "semantic_full"
    supportStage: str = "semantic_full"
    confidence: str = "explicit"
    evidence: list[str] = Field(default_factory=list)
    generativeParadigms: list[str] = Field(default_factory=list)
    trainingObjectives: list[str] = Field(default_factory=list)
    taskHeads: list[str] = Field(default_factory=list)
    libraryName: str | None = None
    quantization: QuantizationInfo | None = None
    requiresTrustRemoteCode: bool = False
    isCompositeWrapper: bool = False
    collapsedSubConfigs: list[str] = Field(default_factory=list)
    compatibilityAliases: list[str] | None = None


def collapse_subconfig_model_type(mt: str | None) -> str:
    clean = str(mt or "").strip().lower()
    if not clean:
        return ""
    return _SUBCONFIG_SUFFIX_RE.sub("", clean)


def unwrap_composite_config(raw_cfg: dict[str, Any]) -> tuple[bool, list[str], dict[str, Any], str, list[str]]:
    outer_mt = str(raw_cfg.get("model_type") or "").strip().lower()
    outer_archs = [str(a) for a in (raw_cfg.get("architectures") or [])]
    collapsed: list[str] = []
    is_wrapper = outer_mt in _COMPOSITE_WRAPPER_TYPES or bool(raw_cfg.get("encoder") and raw_cfg.get("decoder"))
    effective = dict(raw_cfg)

    for key in ("encoder", "decoder", "question_encoder", "generator", "text_config", "llm_config", "vision_config", "audio_config"):
        sub = raw_cfg.get(key)
        if isinstance(sub, dict):
            sub_mt = str(sub.get("model_type") or "").strip().lower()
            if sub_mt:
                collapsed.append(sub_mt)

    if is_wrapper:
        dec = raw_cfg.get("decoder") if isinstance(raw_cfg.get("decoder"), dict) else None
        enc = raw_cfg.get("encoder") if isinstance(raw_cfg.get("encoder"), dict) else None
        gen = raw_cfg.get("generator") if isinstance(raw_cfg.get("generator"), dict) else None
        src = dec or gen or enc
        if src:
            effective = {**src, **raw_cfg}
            for fld in ("hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size", "vocab_size"):
                if effective.get(fld) is None:
                    effective[fld] = src.get(fld) if src.get(fld) is not None else (enc.get(fld) if enc else None)

    return is_wrapper, collapsed, effective, outer_mt, outer_archs


def extract_per_layer_schedule(cfg: dict[str, Any]) -> PerLayerSchedule:
    lt = [str(x) for x in cfg["layer_types"]] if isinstance(cfg.get("layer_types"), list) else None
    mlt = [str(x) for x in cfg["mlp_layer_types"]] if isinstance(cfg.get("mlp_layer_types"), list) else None
    hpl = [int(x) for x in cfg["num_attention_heads_per_layer"]] if isinstance(cfg.get("num_attention_heads_per_layer"), list) else None
    khpl = [int(x) for x in cfg["num_key_value_heads_per_layer"]] if isinstance(cfg.get("num_key_value_heads_per_layer"), list) else None
    mtp = [str(x) for x in cfg["mtp_layer_types"]] if isinstance(cfg.get("mtp_layer_types"), list) else None
    has_plc = isinstance(cfg.get("per_layer_config"), dict)
    hetero = has_plc or any(arr is not None and len(set(arr)) > 1 for arr in (lt, mlt, hpl, khpl)) or bool(mtp)
    return PerLayerSchedule(
        layerTypes=lt,
        mlpLayerTypes=mlt,
        headsPerLayer=hpl,
        kvHeadsPerLayer=khpl,
        mtpLayerTypes=mtp,
        hasHeterogeneousSchedule=hetero,
    )


def infer_quantization(cfg: dict[str, Any]) -> QuantizationInfo | None:
    qc = cfg.get("quantization_config")
    if not isinstance(qc, dict):
        return None
    raw_method = str(qc.get("quant_method") or qc.get("quantization_method") or qc.get("format") or "").lower()
    method = raw_method or "quantized"
    if qc.get("load_in_4bit") or qc.get("bnb_4bit_quant_type"):
        method = "bitsandbytes_4bit"
    elif qc.get("load_in_8bit"):
        method = "bitsandbytes_8bit"
    elif "mxfp4" in raw_method:
        method = "mxfp4"
    elif "fp8" in raw_method or qc.get("fmt") == "e4m3":
        method = "fp8"
    elif "awq" in raw_method:
        method = "awq"
    elif "gptq" in raw_method:
        method = "gptq"
    elif "compressed-tensors" in raw_method or "compressed_tensors" in raw_method:
        method = "compressed_tensors"
    bits = qc.get("bits") if isinstance(qc.get("bits"), int) else (4 if qc.get("load_in_4bit") or "4" in raw_method else (8 if qc.get("load_in_8bit") or "8" in raw_method else None))
    group_size = qc.get("group_size") if isinstance(qc.get("group_size"), int) else None
    return QuantizationInfo(method=method, bits=bits, groupSize=group_size)


def infer_task_heads(cfg: dict[str, Any], model_id: str = "") -> list[str]:
    archs = [str(a) for a in (cfg.get("architectures") or [])]
    arch_str = " ".join(archs)
    low_id = model_id.lower()
    heads: list[str] = []
    if re.search(r"ForSequenceClassification", arch_str, re.IGNORECASE):
        heads.append("head.cross_encoder_score" if re.search(r"rerank|cross[-_]?encoder", low_id) else "head.sequence_classification")
    if re.search(r"ForTokenClassification|ForQuestionAnswering", arch_str, re.IGNORECASE):
        heads.append("head.token_classification")
    if re.search(r"ForCTC", arch_str, re.IGNORECASE):
        heads.append("head.asr_ctc")
    if re.search(r"ForXVector|ForAudioFrameClassification|Embedding|SentenceTransformer", arch_str, re.IGNORECASE):
        heads.append("head.embedding_pooling")
    if re.search(r"ForObjectDetection", arch_str, re.IGNORECASE):
        heads.append("head.object_detection")
    if re.search(r"ForInstanceSegmentation|ForMaskGeneration|Sam.*Model", arch_str, re.IGNORECASE):
        heads.append("head.instance_segmentation")
    if re.search(r"ForSemanticSegmentation|ForUniversalSegmentation", arch_str, re.IGNORECASE):
        heads.append("head.semantic_segmentation")
    if re.search(r"ForDepthEstimation", arch_str, re.IGNORECASE):
        heads.append("head.depth_normal")
    if re.search(r"ForProteinFolding|ESMFold", arch_str, re.IGNORECASE):
        heads.append("head.molecular_coordinates")
    if re.search(r"ForForecasting|Chronos", arch_str, re.IGNORECASE):
        heads.append("head.forecast_distribution")
    return list(dict.fromkeys(heads))


def classify_domain_architecture(
    raw_cfg: dict[str, Any] | None = None,
    model_id: str = "",
    *,
    model_index: dict[str, Any] | None = None,
    modules_json: list[dict[str, Any]] | None = None,
    adapter_config: dict[str, Any] | None = None,
    pipeline_tag: str | None = None,
    library_name: str | None = None,
    tensor_names: list[str] | None = None,
) -> tuple[DomainClassification, dict[str, Any] | None, PerLayerSchedule]:
    cfg_in = raw_cfg or {}
    is_wrapper, collapsed, cfg, outer_mt, archs = unwrap_composite_config(cfg_in)
    schedule = extract_per_layer_schedule(cfg)
    quant = infer_quantization(cfg)
    trust_remote = isinstance(cfg_in.get("auto_map"), dict)
    heads = infer_task_heads(cfg, model_id)
    mt = str(cfg.get("model_type") or outer_mt or "").strip().lower()
    collapsed_mt = collapse_subconfig_model_type(mt)
    arch_lower = [a.lower() for a in archs]
    cfg_keys = set(cfg.keys())
    lib = str(library_name or cfg_in.get("library_name") or ("diffusers" if model_index else "")).strip().lower()
    subfamilies: list[dict[str, Any]] = CATALOG.get("subfamilies", [])
    low_id = model_id.lower()
    ptag = str(pipeline_tag or "").strip().lower()
    tnames = [t.lower() for t in (tensor_names or [])[:200]]

    def finalize(
        entry: dict[str, Any] | None,
        family: str,
        confidence: str,
        evidence: list[str],
        *,
        paradigms: list[str] | None = None,
        objectives: list[str] | None = None,
        force_structural: bool = False,
    ) -> tuple[DomainClassification, dict[str, Any] | None, PerLayerSchedule]:
        fam_id = entry["domainFamily"] if entry else family
        fam_meta = DOMAIN_FAMILY_MAP.get(fam_id, DOMAIN_FAMILY_MAP["text"])
        is_struct = force_structural or (entry is None and bool(tnames) and not cfg_in.get("hidden_size"))
        mode = (
            "structural_checkpoint_tree"
            if is_struct
            else ("semantic_full" if entry and entry.get("status") == "supported" else ("semantic_partial" if entry or cfg else "metadata_only"))
        )
        stage = (
            "structural_only"
            if is_struct
            else ("semantic_full" if entry and entry.get("status") == "supported" else ("semantic_partial" if entry else "planned"))
        )
        merged_paradigms = list(dict.fromkeys([*((entry.get("generativeParadigms") or []) if entry else []), *(paradigms or [])]))
        merged_objectives = list(dict.fromkeys([*((entry.get("trainingObjectives") or []) if entry else []), *(objectives or [])]))
        merged_heads = list(dict.fromkeys([*heads, *((entry.get("taskHeads") or []) if entry else [])]))
        cls = DomainClassification(
            domainFamily=fam_meta["id"],
            domainLabel=fam_meta["label"],
            subfamilyId=entry["id"] if entry else f"{fam_meta['id']}.generic_domain",
            subfamilyLabel=entry["title"] if entry else f"{fam_meta['shortLabel']} Architecture",
            archPluginId=mt or (archs[0] if archs else None),
            inspectionMode=mode,
            supportStage=stage,
            confidence=confidence,
            evidence=evidence,
            generativeParadigms=merged_paradigms,
            trainingObjectives=merged_objectives,
            taskHeads=merged_heads,
            libraryName=lib or None,
            quantization=quant,
            requiresTrustRemoteCode=trust_remote,
            isCompositeWrapper=is_wrapper,
            collapsedSubConfigs=collapsed,
            compatibilityAliases=entry.get("compatibilityAliases") if entry else None,
        )
        return cls, entry, schedule

    chronos_entry = next((s for s in subfamilies if s["id"] == "time_series.encoder_forecaster"), None)
    if "chronos_config" in cfg or any("chronos2model" in a or "chronosbolt" in a for a in arch_lower):
        return finalize(chronos_entry, "time_series", "explicit", ["chronos matched time_series"])

    raw_class_name = str(cfg.get("_class_name") or cfg_in.get("_class_name") or "").strip().lower()
    lookup_entry = lambda sid: next((s for s in subfamilies if s["id"] == sid), None)  # noqa: E731
    has_vlm_tower = bool(cfg_in.get("vision_config") or cfg_in.get("visual"))
    is_vlm_pipeline = ptag in ("image-text-to-text", "image-to-text", "visual-question-answering")

    if ptag == "text-to-audio" or re.search(r"\b(tangoflux|riffusion)\b", low_id):
        aud_dif = lookup_entry("audio.diffusion_latent_and_dit")
        if aud_dif:
            return finalize(aud_dif, "audio", "explicit", [f"audio diffusion override ({ptag or low_id})"])
    if (ptag == "text-to-speech" or re.search(r"\b(orpheus|llasa|neutts|outetts|maya1)\b", low_id)) and not has_vlm_tower and not cfg_in.get("talker_config"):
        codec_tts = lookup_entry("audio.ar_codec_tts_music")
        if codec_tts:
            return finalize(codec_tts, "audio", "explicit", [f"TTS codec/LM override ({ptag or low_id})"])
    if (
        ptag in ("text-to-video", "image-to-video", "image-text-to-video")
        or re.search(r"sana[-_]?video|pyramid[-_]?flow|minimax[-_]?h3(?!-image)", low_id)
        or raw_class_name == "minimaxh3modularpipeline"
    ) and not any("motifforcausallm" in a for a in arch_lower):
        vid_entry = lookup_entry("video.diffusion_dit_flow_generation")
        if vid_entry:
            return finalize(vid_entry, "video", "explicit", [f"video pipeline override ({ptag or raw_class_name or low_id})"])
    if ptag == "text-to-3d" or "craftsman" in low_id:
        s3d = lookup_entry("spatial_3d.3d_shape_generation")
        if s3d:
            return finalize(s3d, "spatial_3d", "explicit", ["text-to-3d / CraftsMan override"])
    if any("nomicvisionmodel" in a for a in arch_lower) or (mt == "nomic_bert" and (cfg.get("img_size") or 0) > 0 and not cfg.get("vocab_size")):
        vit_entry = lookup_entry("vision.isotropic_vit")
        if vit_entry:
            return finalize(vit_entry, "vision", "explicit", ["NomicVisionModel routed to vision.isotropic_vit"])
    if (ptag == "text-to-image" or "omnigen" in low_id) and not has_vlm_tower and not raw_class_name and mt == "phi3":
        mmdit = lookup_entry("vision.diffusion_mmdit_flow_matching")
        if mmdit:
            return finalize(mmdit, "vision", "explicit", ["OmniGen T2I phi3 backbone routed to vision.diffusion_mmdit_flow_matching"])

    for entry in subfamilies:
        def _maybe_vlm(ev: str, e: dict[str, Any] = entry):
            if e.get("domainFamily") == "text" and (has_vlm_tower or is_vlm_pipeline):
                vlm_entry = lookup_entry("multimodal.spatial_merger_vlm")
                if vlm_entry:
                    return finalize(vlm_entry, "multimodal", "explicit", [f"{ev}; promoted VLM tower -> {vlm_entry['id']}"])
            return finalize(e, e["domainFamily"], "explicit", [ev])

        mts = [x.lower() for x in entry.get("modelTypes") or []]
        if mt and mt in mts:
            return _maybe_vlm(f"model_type={mt} matched {entry['id']}")
        entry_archs = [x.lower() for x in entry.get("architectures") or []]
        if entry_archs and any(a in entry_archs for a in arch_lower):
            return _maybe_vlm(f"architectures={archs[0]} matched {entry['id']}")
        entry_diff = [x.lower() for x in entry.get("diffusersClasses") or []]
        if raw_class_name and raw_class_name in entry_diff:
            return _maybe_vlm(f"_class_name={raw_class_name} matched {entry['id']}")

    if collapsed_mt and collapsed_mt != mt:
        for entry in subfamilies:
            mts = [x.lower() for x in entry.get("modelTypes") or []]
            if collapsed_mt in mts:
                return finalize(entry, entry["domainFamily"], "explicit", [f"collapsed model_type={collapsed_mt} matched {entry['id']}"])

    if model_id and not mt:
        mod_hit = _MODULAR_REPO_MAP.get(low_id)
        if mod_hit:
            mod_sid, mod_ak = mod_hit
            mod_entry = lookup_entry(mod_sid)
            if mod_entry:
                return finalize(mod_entry, mod_entry["domainFamily"], "manifest", [f"modular manifest ({mod_ak}) matched {mod_entry['id']}"], force_structural=bool(tnames) and not cfg_in.get("hidden_size"))

    if isinstance(model_index, dict):
        cls_name = str(model_index.get("_class_name") or "DiffusionPipeline").lower()
        comp_classes = {
            str(v[1]).lower()
            for v in model_index.values()
            if isinstance(v, list) and len(v) >= 2 and isinstance(v[1], str)
        }
        fam = "audio" if any(k in cls_name for k in ("audio", "music")) else (
            "video" if any(k in cls_name for k in ("wan", "ltx", "cogvideo", "hunyuanvideo", "mochi", "svd", "animatediff", "cosmos", "video")) else (
                "spatial_3d" if any(k in cls_name for k in ("shap", "trellis", "zero123", "3d")) else (
                    "bio_omics" if any(k in cls_name for k in ("proteina", "protein")) else "vision"
                )
            )
        )
        sub_hint = (
            "vision.diffusion_latent_unet" if fam == "vision" and not any(k in cls_name for k in ("flux", "sd3", "sana", "pixart", "hunyuandit", "lumina", "cogview"))
            else "vision.diffusion_linear_attention_dit" if "sana" in cls_name
            else "vision.diffusion_class_dit" if any(k in cls_name for k in ("pixart", "hunyuandit", "lumina", "cogview"))
            else "vision.diffusion_mmdit_flow_matching" if fam == "vision"
            else "video.diffusion_unet_temporal" if any(k in cls_name for k in ("svd", "animatediff"))
            else "video.diffusion_dit_flow_generation" if fam == "video"
            else "audio.diffusion_spectrogram_latent" if fam == "audio"
            else ""
        )
        matched_comp = next(
            (s for s in subfamilies if any(dc.lower() in comp_classes for dc in (s.get("diffusersClasses") or []))),
            None,
        )
        fallback = matched_comp or next((s for s in subfamilies if s["id"] == sub_hint), None) or next((s for s in subfamilies if s["domainFamily"] == fam and s.get("stages")), None)
        return finalize(fallback, (fallback or {}).get("domainFamily", fam), "manifest", [f"diffusers model_index.json ({cls_name})"], paradigms=["generative.diffusion_score"], force_structural=True)

    if isinstance(modules_json, list) and modules_json:
        enc_entry = next((s for s in subfamilies if s["id"] == "text.encoder_only_postln"), None)
        return finalize(enc_entry, "text", "manifest", ["sentence-transformers modules.json"], objectives=["objective.contrastive_alignment"])

    if isinstance(adapter_config, dict):
        base_entry = next((s for s in subfamilies if s["id"] == "text.causal_dense_llm"), None)
        return finalize(base_entry, "text", "manifest", ["peft adapter_config.json"], force_structural=bool(tnames) and not cfg_in.get("hidden_size"))

    def _kw_hits(lkw: str) -> bool:
        if not lkw:
            return False
        if len(lkw) <= 4:
            return bool(re.search(rf"(?:^|[/\-_.0-9]){re.escape(lkw)}(?:$|[/\-_.0-9])", low_id))
        return lkw in low_id

    def match_longest_keyword() -> tuple[dict[str, Any], str] | None:
        best: tuple[dict[str, Any], str] | None = None
        for entry in subfamilies:
            for kw in entry.get("repoKeywords") or []:
                lkw = str(kw).lower()
                if lkw and _kw_hits(lkw):
                    if best is None or len(lkw) > len(best[1]):
                        best = (entry, lkw)
        return best

    if lib:
        if any(tok in lib for tok in ("timm", "diffusers", "transformers")):
            kw_hit = match_longest_keyword()
            if kw_hit and len(kw_hit[1]) >= 4:
                return finalize(kw_hit[0], kw_hit[0]["domainFamily"], "heuristic", [f"repo keyword '{kw_hit[1]}' + library={lib} matched {kw_hit[0]['id']}"], force_structural=bool(tnames) and not cfg_in.get("hidden_size"))
        for entry in subfamilies:
            if any(lib_tok in lib for lib_tok in (entry.get("libraryNames") or [])):
                return finalize(entry, entry["domainFamily"], "manifest", [f"library_name={lib} matched {entry['domainFamily']}"])
        if "timm" in lib or "ultralytics" in lib:
            v_sid = "vision.object_detection_set" if "ultralytics" in lib else "vision.isotropic_vit"
            return finalize(next((s for s in subfamilies if s["id"] == v_sid), None), "vision", "manifest", [f"library_name={lib}"], force_structural=bool(tnames))
        if "open_clip" in lib:
            return finalize(next((s for s in subfamilies if s["id"] == "multimodal.dual_contrastive"), None), "multimodal", "manifest", ["library_name=open_clip"], objectives=["objective.contrastive_alignment"], force_structural=bool(tnames) and not cfg_in.get("hidden_size"))

    for entry in subfamilies:
        if entry["id"] == "multimodal.early_fusion_moe_vlm" and not has_vlm_tower and not is_vlm_pipeline:
            continue
        keys = entry.get("configKeys") or []
        hit = next((k for k in keys if k in cfg_keys), None)
        if hit:
            return finalize(entry, entry["domainFamily"], "config_signature", [f"config key '{hit}' matched {entry['domainFamily']}"])

    if cfg.get("vision_config") and (cfg.get("text_config") or cfg.get("llm_config") or cfg.get("hidden_size")):
        return finalize(next((s for s in subfamilies if s["id"] == "multimodal.token_fusion_mlp"), None), "multimodal", "config_signature", ["vision+text config matched multimodal"])
    if cfg.get("is_encoder_decoder"):
        return finalize(next((s for s in subfamilies if s["id"] == "text.encoder_decoder"), None), "text", "config_signature", ["is_encoder_decoder matched text"])
    if (cfg.get("hidden_size") or cfg.get("d_model") or cfg.get("n_embd")) and (cfg.get("num_hidden_layers") or cfg.get("n_layer") or cfg.get("num_layers")):
        return finalize(next((s for s in subfamilies if s["id"] == "text.causal_dense_llm"), None), "text", "config_signature", ["hidden_size + num_layers matched text"])

    if tnames:
        for entry in subfamilies:
            pats = entry.get("tensorPatterns") or []
            if pats and any(re.search(p, t, re.IGNORECASE) for p in pats for t in tnames):
                return finalize(entry, entry["domainFamily"], "tensor_signature", [f"tensor pattern matched {entry['domainFamily']}"], force_structural=True)

    kw_match = match_longest_keyword()
    if kw_match:
        return finalize(kw_match[0], kw_match[0]["domainFamily"], "heuristic", [f"repo keyword '{kw_match[1]}' matched {kw_match[0]['id']}"], force_structural=bool(tnames))

    PIPELINE_TAG_CANONICAL = {
        "text-generation": "text.causal_dense_llm",
        "text2text-generation": "text.encoder_decoder",
        "translation": "text.encoder_decoder",
        "summarization": "text.encoder_decoder",
        "fill-mask": "text.encoder_only_postln",
        "feature-extraction": "text.encoder_only_rope",
        "sentence-similarity": "text.encoder_only_rope",
        "text-ranking": "text.encoder_only_rope",
        "text-to-image": "vision.diffusion_latent_unet",
        "image-to-image": "vision.diffusion_latent_unet",
        "image-classification": "vision.isotropic_vit",
        "object-detection": "vision.object_detection_set",
        "image-segmentation": "vision.dense_segmentation",
        "depth-estimation": "vision.depth_estimation_and_dpt",
        "image-text-to-text": "multimodal.spatial_merger_vlm",
        "any-to-any": "multimodal.unified_any_to_any",
        "audio-text-to-text": "multimodal.audio_language_model",
        "visual-document-retrieval": "multimodal.late_interaction_retrieval",
        "zero-shot-image-classification": "multimodal.dual_contrastive",
        "text-to-video": "video.diffusion_dit_flow_generation",
        "image-to-video": "video.diffusion_dit_flow_generation",
        "text-to-speech": "audio.flow_diffusion_tts",
        "text-to-audio": "audio.diffusion_latent_and_dit",
        "automatic-speech-recognition": "audio.asr_seq2seq",
        "audio-to-audio": "audio.enhancement_separation",
        "image-to-3d": "spatial_3d.3d_shape_generation",
        "time-series-forecasting": "time_series.seq2seq_forecaster",
        "robotics": "robotics_control.vla_robotics",
    }

    if ptag:
        canonical_sid = PIPELINE_TAG_CANONICAL.get(ptag)
        if canonical_sid:
            c_entry = next((s for s in subfamilies if s["id"] == canonical_sid), None)
            if c_entry:
                return finalize(c_entry, c_entry["domainFamily"], "heuristic", [f"pipeline_tag={ptag} matched {c_entry['id']}"], force_structural=bool(tnames))
        for entry in subfamilies:
            if ptag in (entry.get("pipelineTags") or []):
                return finalize(entry, entry["domainFamily"], "heuristic", [f"pipeline_tag={ptag}"], force_structural=bool(tnames))

    return finalize(None, "text", "heuristic", ["default domain router fallback"], force_structural=bool(tnames))
