"""
Weight Loader for GLM-ASR
CUDA C implementation using raw CUDA kernels for GPU programming

Loads pre-trained weights from safetensors format into the model.
"""

from pathlib import Path
from typing import Dict, Optional, Union

import torch


def create_config_from_hf(hf_config):
    """Create GlmAsrConfig from HuggingFace config."""
    from model import GlmAsrConfig

    ac = hf_config.audio_config
    tc = hf_config.text_config

    return GlmAsrConfig(
        audio_hidden_size=ac.hidden_size,
        audio_num_heads=ac.num_attention_heads,
        audio_num_layers=ac.num_hidden_layers,
        audio_intermediate_size=ac.intermediate_size,
        audio_max_position_embeddings=getattr(ac, "max_position_embeddings", 1500),
        text_hidden_size=tc.hidden_size,
        text_num_heads=tc.num_attention_heads,
        text_num_kv_heads=tc.num_key_value_heads,
        text_num_layers=tc.num_hidden_layers,
        text_intermediate_size=tc.intermediate_size,
        text_vocab_size=tc.vocab_size,
        text_max_position_embeddings=tc.max_position_embeddings,
        text_rope_base=getattr(tc, "rope_theta", 10000.0),
        projector_hidden_size=4096,
        projector_pool_factor=4,
        pad_token_id=getattr(tc, "pad_token_id", 0)
        if getattr(tc, "pad_token_id", None) is not None
        else 0,
        bos_token_id=getattr(tc, "bos_token_id", 1)
        if getattr(tc, "bos_token_id", None) is not None
        else 1,
        eos_token_id=getattr(tc, "eos_token_id", 2),
    )


def load_linear_weight(layer, hf_weight, hf_bias=None):
    """Load weight (and optional bias) into a Linear layer."""
    layer.weight = hf_weight.detach().to(torch.float32).clone()
    if hf_bias is not None and layer.has_bias:
        layer.bias_param = hf_bias.detach().to(torch.float32).clone()


def load_conv1d_weight_from_hf(layer, hf_weight, hf_bias=None):
    """Load weight into Conv1d layer from HF format."""
    weight = hf_weight.detach().to(torch.float32)
    out_channels, in_channels, kernel_size = weight.shape
    layer.weight = weight.reshape(out_channels, in_channels * kernel_size).clone()

    if hf_bias is not None and layer.has_bias:
        layer.bias = hf_bias.detach().to(torch.float32).clone()


def load_layernorm_weight_from_hf(layer, hf_weight, hf_bias):
    """Load LayerNorm weights."""
    layer.weight = hf_weight.detach().to(torch.float32).clone()
    layer.bias = hf_bias.detach().to(torch.float32).clone()


def load_rmsnorm_weight_from_hf(layer, hf_weight):
    """Load RMSNorm weight."""
    layer.weight = hf_weight.detach().to(torch.float32).clone()


def load_embedding_weight_from_hf(layer, hf_weight):
    """Load Embedding weight."""
    layer.weight = hf_weight.detach().to(torch.float32).clone()


def load_weights_from_hf_model(model, hf_model) -> None:
    """
    Load weights from HuggingFace GLM-ASR model into CUDA model.
    """
    hf_state = hf_model.state_dict()

    print("Loading audio encoder weights...")

    load_conv1d_weight_from_hf(
        model.audio_encoder.conv1,
        hf_state["audio_tower.conv1.weight"],
        hf_state["audio_tower.conv1.bias"],
    )
    load_conv1d_weight_from_hf(
        model.audio_encoder.conv2,
        hf_state["audio_tower.conv2.weight"],
        hf_state["audio_tower.conv2.bias"],
    )

    if "audio_tower.embed_positions.weight" in hf_state:
        model.audio_encoder.embed_positions = (
            hf_state["audio_tower.embed_positions.weight"]
            .detach()
            .to(torch.float32)
            .clone()
        )

    for i, layer in enumerate(model.audio_encoder.layers):
        prefix = f"audio_tower.layers.{i}"

        load_layernorm_weight_from_hf(
            layer.self_attn_layer_norm,
            hf_state[f"{prefix}.input_layernorm.weight"],
            hf_state[f"{prefix}.input_layernorm.bias"],
        )

        load_linear_weight(
            layer.q_proj,
            hf_state[f"{prefix}.self_attn.q_proj.weight"],
            hf_state.get(f"{prefix}.self_attn.q_proj.bias"),
        )
        load_linear_weight(
            layer.k_proj,
            hf_state[f"{prefix}.self_attn.k_proj.weight"],
            hf_state.get(f"{prefix}.self_attn.k_proj.bias"),
        )
        load_linear_weight(
            layer.v_proj,
            hf_state[f"{prefix}.self_attn.v_proj.weight"],
            hf_state.get(f"{prefix}.self_attn.v_proj.bias"),
        )
        load_linear_weight(
            layer.out_proj,
            hf_state[f"{prefix}.self_attn.o_proj.weight"],
            hf_state.get(f"{prefix}.self_attn.o_proj.bias"),
        )

        load_layernorm_weight_from_hf(
            layer.final_layer_norm,
            hf_state[f"{prefix}.post_attention_layernorm.weight"],
            hf_state[f"{prefix}.post_attention_layernorm.bias"],
        )

        load_linear_weight(
            layer.fc1,
            hf_state[f"{prefix}.mlp.fc1.weight"],
            hf_state[f"{prefix}.mlp.fc1.bias"],
        )
        load_linear_weight(
            layer.fc2,
            hf_state[f"{prefix}.mlp.fc2.weight"],
            hf_state[f"{prefix}.mlp.fc2.bias"],
        )

    load_layernorm_weight_from_hf(
        model.audio_encoder.layer_norm,
        hf_state["audio_tower.norm.weight"],
        hf_state["audio_tower.norm.bias"],
    )

    print("Loading multi-modal projector weights...")

    load_linear_weight(
        model.multi_modal_projector.linear_1,
        hf_state["multi_modal_projector.linear_1.weight"],
        hf_state["multi_modal_projector.linear_1.bias"],
    )
    load_linear_weight(
        model.multi_modal_projector.linear_2,
        hf_state["multi_modal_projector.linear_2.weight"],
        hf_state["multi_modal_projector.linear_2.bias"],
    )

    print("Loading text decoder weights...")

    load_embedding_weight_from_hf(
        model.text_decoder.embed_tokens,
        hf_state["language_model.model.embed_tokens.weight"],
    )

    for i, layer in enumerate(model.text_decoder.layers):
        prefix = f"language_model.model.layers.{i}"

        load_rmsnorm_weight_from_hf(
            layer.input_layernorm,
            hf_state[f"{prefix}.input_layernorm.weight"],
        )

        load_linear_weight(
            layer.q_proj,
            hf_state[f"{prefix}.self_attn.q_proj.weight"],
        )
        load_linear_weight(
            layer.k_proj,
            hf_state[f"{prefix}.self_attn.k_proj.weight"],
        )
        load_linear_weight(
            layer.v_proj,
            hf_state[f"{prefix}.self_attn.v_proj.weight"],
        )
        load_linear_weight(
            layer.o_proj,
            hf_state[f"{prefix}.self_attn.o_proj.weight"],
        )

        load_rmsnorm_weight_from_hf(
            layer.post_attention_layernorm,
            hf_state[f"{prefix}.post_attention_layernorm.weight"],
        )

        load_linear_weight(
            layer.mlp.gate_proj,
            hf_state[f"{prefix}.mlp.gate_proj.weight"],
        )
        load_linear_weight(
            layer.mlp.up_proj,
            hf_state[f"{prefix}.mlp.up_proj.weight"],
        )
        load_linear_weight(
            layer.mlp.down_proj,
            hf_state[f"{prefix}.mlp.down_proj.weight"],
        )

    load_rmsnorm_weight_from_hf(
        model.text_decoder.norm,
        hf_state["language_model.model.norm.weight"],
    )

    load_linear_weight(
        model.lm_head,
        hf_state["language_model.lm_head.weight"],
    )

    print("Weight loading complete!")


def load_model_from_hf(model_name: str = "zai-org/GLM-ASR-Nano-2512"):
    """
    Load GLM-ASR model from HuggingFace and create CUDA version.
    """
    from transformers import AutoProcessor, GlmAsrForConditionalGeneration, AutoConfig
    from model import GlmAsrModel

    print(f"Loading HuggingFace model: {model_name}")

    hf_config = AutoConfig.from_pretrained(model_name)
    cuda_config = create_config_from_hf(hf_config)

    print("Creating CUDA model with config:")
    print(
        f"  Audio: hidden={cuda_config.audio_hidden_size}, heads={cuda_config.audio_num_heads}, layers={cuda_config.audio_num_layers}"
    )
    print(
        f"  Text: hidden={cuda_config.text_hidden_size}, heads={cuda_config.text_num_heads}, kv_heads={cuda_config.text_num_kv_heads}, layers={cuda_config.text_num_layers}"
    )

    cuda_model = GlmAsrModel(cuda_config)

    print("Loading HuggingFace weights...")
    hf_model = GlmAsrForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=torch.float32, device_map="cpu"
    )

    processor = AutoProcessor.from_pretrained(model_name)

    load_weights_from_hf_model(cuda_model, hf_model)

    del hf_model
    import gc

    gc.collect()

    return cuda_model, processor
