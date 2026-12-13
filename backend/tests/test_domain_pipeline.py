"""Verify Python 18-domain automatic pipeline parity with frontend/src/engine/domains/catalog.json."""

from __future__ import annotations

import json
from pathlib import Path

from app.engine.domains import (
    DOMAIN_FAMILY_MAP,
    classify_domain_architecture,
    collapse_subconfig_model_type,
    extract_per_layer_schedule,
    infer_quantization,
    infer_task_heads,
    unwrap_composite_config,
)
from app.engine.spec import parse_config


def test_python_catalog_matches_frontend_18_families() -> None:
    catalog_path = (
        Path(__file__).resolve().parents[2]
        / "frontend"
        / "src"
        / "engine"
        / "domains"
        / "catalog.json"
    )
    data = json.loads(catalog_path.read_text(encoding="utf-8"))
    ts_ids = [f["id"] for f in data["families"]]
    assert len(ts_ids) == 18
    assert set(ts_ids) == set(DOMAIN_FAMILY_MAP.keys())


def test_python_parse_config_routes_all_18_domain_families() -> None:
    cases = {
        "text": ({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"], "hidden_size": 1024, "num_hidden_layers": 28, "num_attention_heads": 16, "num_key_value_heads": 8}, "Qwen/Qwen3-0.6B"),
        "vision": ({"model_type": "vit", "architectures": ["ViTForImageClassification"], "hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12, "image_size": 224, "patch_size": 16}, "google/vit-base-patch16-224"),
        "video": ({"model_type": "videomae", "architectures": ["VideoMAEForVideoClassification"], "hidden_size": 768, "num_hidden_layers": 12, "num_frames": 16}, "MCG-NJU/videomae-base"),
        "audio": ({"model_type": "whisper", "architectures": ["WhisperForConditionalGeneration"], "d_model": 768, "encoder_layers": 12, "decoder_layers": 12, "num_mel_bins": 80}, "openai/whisper-small"),
        "multimodal": ({"model_type": "qwen2_5_vl", "vision_config": {"hidden_size": 1280, "depth": 32, "num_heads": 16, "patch_size": 14}, "text_config": {"hidden_size": 3584, "num_hidden_layers": 28, "num_attention_heads": 28, "vocab_size": 152064}}, "Qwen/Qwen2.5-VL-7B"),
        "spatial_3d": ({"model_type": "dust3r", "hidden_size": 1024, "num_hidden_layers": 12}, "naver/DUSt3R"),
        "time_series": ({"model_type": "t5", "architectures": ["Chronos2Model"], "chronos_config": {"context_length": 8192}, "d_model": 768, "num_layers": 12, "num_heads": 12, "vocab_size": 2}, "autogluon/chronos-2"),
        "graph": ({"model_type": "graphormer", "embedding_dim": 768, "num_hidden_layers": 12}, "clefourrier/graphormer"),
        "tabular": ({"model_type": "tabpfn", "hidden_size": 512, "num_layers": 12, "num_features": 100}, "Prior-Labs/TabPFN-v2"),
        "recommendation": ({"model_type": "sasrec", "hidden_size": 256, "num_hidden_layers": 4, "user_embedding_dim": 256}, "demo/sasrec"),
        "science_physics": ({"model_type": "weathernext2", "hidden_size": 512, "num_layers": 16, "mesh_splits": 6}, "google/weathernext2"),
        "bio_omics": ({"model_type": "esmfold2", "hidden_size": 1024, "pairwise_hidden_size": 128}, "facebook/esmfold"),
        "robotics_control": ({"model_type": "pi05", "hidden_size": 1024, "chunk_size": 50}, "physical-intelligence/pi05"),
        "world_models": ({"model_type": "vjepa2", "hidden_size": 1024, "predictor_embed_dim": 384}, "facebook/vjepa2"),
        "geospatial": ({"model_type": "prithvi", "hidden_size": 768, "num_bands": 6}, "ibm/Prithvi"),
        "medical": ({"model_type": "swinunetr", "hidden_size": 768, "spatial_dims": 3}, "MONAI/swinunetr"),
        "biosignal": ({"model_type": "ecg_fm", "hidden_size": 768, "num_leads": 12}, "wanglab/ecg-fm"),
        "classical_ml": ({"model_type": "xgboost", "n_estimators": 100}, "demo/xgboost"),
    }
    for expected_family, (cfg, model_id) in cases.items():
        spec = parse_config(cfg, model_id)
        assert spec.domain_classification is not None
        assert spec.domain_classification.domainFamily == expected_family


def test_python_p0_classifiers_and_wrappers() -> None:
    assert collapse_subconfig_model_type("llama_text_model") == "llama"
    is_wrap, col, eff, _mt, _archs = unwrap_composite_config({
        "model_type": "vision-encoder-decoder",
        "encoder": {"model_type": "vit"},
        "decoder": {"model_type": "bart", "hidden_size": 768, "num_hidden_layers": 6},
    })
    assert is_wrap and col == ["vit", "bart"] and eff["hidden_size"] == 768
    sched = extract_per_layer_schedule({"num_key_value_heads_per_layer": [4, 8]})
    assert sched.hasHeterogeneousSchedule is True
    q = infer_quantization({"quantization_config": {"quant_method": "fp8", "bits": 8}})
    assert q is not None and q.method == "fp8"
    assert "head.cross_encoder_score" in infer_task_heads({"architectures": ["BertForSequenceClassification"]}, "BAAI/bge-reranker-large")
    cls, _entry, _s = classify_domain_architecture({}, "Wan-AI/Wan2.1", model_index={"_class_name": "WanPipeline"})
    assert cls.domainFamily == "video" and cls.inspectionMode == "structural_checkpoint_tree"


def test_python_batch2_diffusion_vision_video_parity() -> None:
    cases = [
        ("vision.diffusion_mmdit_flow_matching", {"_class_name": "FluxTransformer2DModel", "joint_attention_dim": 4096, "num_layers": 19}),
        ("video.diffusion_dit_flow_generation", {"_class_name": "WanTransformer3DModel", "num_layers": 30}),
        ("vision.promptable_segmentation", {"model_type": "sam2", "vision_config": {"hidden_size": 768, "num_hidden_layers": 12}}),
        ("vision.object_detection_set", {"model_type": "rt_detr_v2", "d_model": 256}),
        ("video.factorized_spatiotemporal_transformer", {"model_type": "timesformer", "hidden_size": 768, "num_hidden_layers": 12}),
        ("video.masked_video_pretraining", {"model_type": "videomae", "hidden_size": 768, "num_hidden_layers": 12}),
        ("video.cnn_3d", {"model_type": "slowfast", "hidden_size": 2048}),
    ]
    for expected_id, cfg in cases:
        spec = parse_config(cfg, f"test/{expected_id}")
        assert spec.domain_classification is not None
        assert spec.domain_classification.subfamilyId == expected_id


def test_python_batch3_sequence_diffusion_timeseries_parity() -> None:
    cases = [
        ("video.streaming_memory", {"model_type": "sam2_video", "hidden_size": 256}),
        ("text.pure_ssm_mamba", {"model_type": "mamba2", "hidden_size": 2048, "num_hidden_layers": 48}),
        ("text.hybrid_ssm_transformer", {"model_type": "nemotron_h", "hidden_size": 4096, "num_hidden_layers": 32}),
        ("text.encoder_decoder_llm_adapted", {"model_type": "t5gemma2", "hidden_size": 2048}),
        ("audio.diffusion_latent_and_dit", {"_class_name": "StableAudioDiTModel", "num_layers": 24}),
        ("vision.diffusion_prior_cascade_unclip", {"_class_name": "PriorTransformer", "num_layers": 20}),
        ("time_series.patch_transformer_forecaster", {"model_type": "patchtst", "d_model": 128}),
        ("time_series.inverted_transformer", {"model_type": "itransformer", "d_model": 512}),
    ]
    for expected_id, cfg in cases:
        spec = parse_config(cfg, f"test/{expected_id}")
        assert spec.domain_classification is not None
        assert spec.domain_classification.subfamilyId == expected_id


def test_python_batch4_graph_tabular_recsys_parity() -> None:
    cases = [
        ("graph.graph_attention", {"model_type": "gatv2", "hidden_size": 256}),
        ("graph.geometric_equivariant_gnn", {"model_type": "egnn", "hidden_size": 256}),
        ("graph.graph_generation", {"model_type": "digress", "hidden_size": 256}),
        ("tabular.feature_token_transformer", {"model_type": "ft_transformer", "hidden_size": 192}),
        ("tabular.sparse_attentive_decision", {"model_type": "tabnet", "hidden_size": 128}),
        ("recommendation.deep_cross_network", {"model_type": "dcn_v2", "num_cross_layers": 4}),
        ("recommendation.graph_recommender", {"model_type": "lightgcn", "hidden_size": 64}),
        ("recommendation.generative_recommendation", {"model_type": "tiger", "hidden_size": 256}),
    ]
    for expected_id, cfg in cases:
        spec = parse_config(cfg, f"test/{expected_id}")
        assert spec.domain_classification is not None
        assert spec.domain_classification.subfamilyId == expected_id


def test_python_batch5_spatial3d_bio_omics_parity() -> None:
    cases = [
        ("spatial_3d.multiview_reconstruction", {"model_type": "vggt"}),
        ("spatial_3d.gaussian_splatting", {"model_type": "gaussian_splatting", "sh_degree": 3}),
        ("spatial_3d.3d_shape_generation", {"model_type": "trellis"}),
        ("bio_omics.protein_language_model", {"model_type": "esm3", "hidden_size": 1536}),
        ("bio_omics.protein_structure_prediction", {"model_type": "esmfold2", "pairwise_hidden_size": 128}),
        ("bio_omics.protein_diffusion_and_design", {"_class_name": "RFD4ProteinaTransformer"}),
        ("bio_omics.dna_genomic_language_model", {"model_type": "evo2", "hidden_size": 4096}),
        ("multimodal.protein_text", {"model_type": "evolla", "hidden_size": 4096}),
    ]
    for expected_id, cfg in cases:
        spec = parse_config(cfg, f"test/{expected_id}")
        assert spec.domain_classification is not None
        assert spec.domain_classification.subfamilyId == expected_id


def test_python_batch6_science_robotics_world_p6text_parity() -> None:
    cases = [
        ("science_physics.fourier_neural_operator", {"model_type": "fno", "modes": 16}),
        ("robotics_control.vla_flow_expert", {"model_type": "pi05", "chunk_size": 50}),
        ("world_models.latent_dynamics", {"model_type": "dreamerv3", "rssm_deter_size": 4096}),
        ("text.discrete_diffusion_lm", {"model_type": "diffusion_gemma", "canvas_length": 512}),
        ("text.causal_ternary_bitnet", {"model_type": "bitnet", "hidden_size": 2560}),
        ("text.causal_differential_attention", {"model_type": "diffllama", "hidden_size": 2048}),
        ("text.looped_recurrent_depth", {"model_type": "dory", "n_recurrent_loops": 8}),
        ("text.hierarchical_reasoning", {"model_type": "hrm_text", "H_cycles": 4}),
    ]
    for expected_id, cfg in cases:
        spec = parse_config(cfg, f"test/{expected_id}")
        assert spec.domain_classification is not None
        assert spec.domain_classification.subfamilyId == expected_id


def test_python_batch7_p6_text_vision_multimodal_audio_parity() -> None:
    cases = [
        ("text.table_encoder", {"model_type": "tapas", "hidden_size": 768}),
        ("text.ttt_test_time_training", {"model_type": "ttt_mlp", "hidden_size": 1024}),
        ("vision.perceiver_latent", {"model_type": "perceiver", "num_latents": 512}),
        ("vision.optical_flow_tracking", {"model_type": "cotracker", "hidden_size": 384}),
        ("multimodal.encoder_free_vlm", {"model_type": "fuyu", "hidden_size": 4096}),
        ("multimodal.late_interaction_retrieval", {"model_type": "colpali", "hidden_size": 2048}),
        ("multimodal.sensor_fusion", {"model_type": "bevfusion", "hidden_size": 512}),
        ("audio.speech_unified_prepost", {"model_type": "speecht5", "d_model": 768}),
    ]
    for expected_id, cfg in cases:
        spec = parse_config(cfg, f"test/{expected_id}")
        assert spec.domain_classification is not None
        assert spec.domain_classification.subfamilyId == expected_id


def test_python_batch8_audio_video_geospatial_medical_parity() -> None:
    cases = [
        ("audio.full_duplex_speech", {"model_type": "moshi_duplex", "hidden_size": 4096}),
        ("audio.enhancement_separation", {"model_type": "htdemucs", "hidden_size": 384}),
        ("video.video_tokenizer_codec", {"model_type": "magvit_v2", "hidden_size": 512}),
        ("geospatial.change_detection", {"model_type": "changeformer", "hidden_size": 256}),
        ("geospatial.geospatial_foundation_model", {"model_type": "clay_v1_5", "hidden_size": 1024}),
        ("medical.whole_slide_pathology", {"model_type": "prov_gigapath", "hidden_size": 768}),
        ("medical.clinical_sequence_model", {"model_type": "behrt", "age_vocab_size": 120}),
    ]
    for expected_id, cfg in cases:
        spec = parse_config(cfg, f"test/{expected_id}")
        assert spec.domain_classification is not None
        assert spec.domain_classification.subfamilyId == expected_id


def test_python_batch9_and_full_268_catalog_audit() -> None:
    from app.engine.domains import CATALOG

    cases = [
        ("medical.survival_risk_model", {"model_type": "deepsurv"}),
        ("biosignal.eeg_encoder", {"model_type": "eeg_conformer", "eeg_channels": 64}),
        ("science_physics.quantum_classical_hybrid", {"model_type": "vqc_quantum", "num_qubits": 8}),
        ("robotics_control.tactile_manipulation", {"model_type": "tactile_vla", "num_tactile_sensors": 2}),
        ("world_models.reward_value_dynamics", {"model_type": "muzero"}),
        ("classical_ml.gaussian_process", {"model_type": "gaussian_process"}),
        ("classical_ml.probabilistic_graphical", {"model_type": "hmm"}),
    ]
    for expected_id, cfg in cases:
        spec = parse_config(cfg, f"test/{expected_id}")
        assert spec.domain_classification is not None
        assert spec.domain_classification.subfamilyId == expected_id

    subfamilies = CATALOG["subfamilies"]
    assert len(subfamilies) == 268
    assert len({s["id"] for s in subfamilies}) == 268
    assert all(s["status"] in ("supported", "optional") for s in subfamilies)
