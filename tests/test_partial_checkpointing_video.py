"""Partial gradient checkpointing (``--gradient_checkpointing_skip_blocks``) on the video models: Wan 2.1 / 2.2, LTX-2.3 /
2.5, MiniMax H3 and Kandinsky 6, on the CPU with tiny random configs.

Per model: forward + backward with skip 0, a middle value and every block give the same loss and gradients (within fp32
rounding), the number of ``checkpoint`` calls drops by the skipped count, ``checkpointed_block_count`` is right and an
out-of-range value raises. The skipped blocks are the last ones the forward runs (training/partial_checkpointing.py).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.utils.checkpoint

from musubi_tuner.training import partial_checkpointing


class _CheckpointCounter:
    """Stands in for ``checkpoint``: records the function of every call and runs the real one."""

    def __init__(self, original):
        self.original = original
        self.functions = []

    def __call__(self, function, *args, **kwargs):
        self.functions.append(function)
        return self.original(function, *args, **kwargs)


def _randomize(model: torch.nn.Module, seed: int = 0, std: float = 0.1) -> torch.nn.Module:
    # zero-initialised gates and heads would leave most gradients exactly zero
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * std)
    return model


def _run(model, forward, skip, counter_target, counter_name):
    """One forward + backward with ``skip`` skipped blocks: (loss, gradients by name, checkpointed functions)."""
    model.zero_grad(set_to_none=True)
    model.set_gradient_checkpointing_skip_blocks(skip)
    original = getattr(counter_target, counter_name)
    counter = _CheckpointCounter(original)
    setattr(counter_target, counter_name, counter)
    try:
        loss, inputs = forward()
        for tensor in inputs:
            tensor.grad = None  # the inputs are reused between runs
        loss.backward()
    finally:
        setattr(counter_target, counter_name, original)
    grads = {name: parameter.grad.detach().clone() for name, parameter in model.named_parameters() if parameter.grad is not None}
    for index, tensor in enumerate(inputs):
        if tensor.grad is not None:
            grads[f"input{index}"] = tensor.grad.detach().clone()
    return loss.detach(), grads, counter.functions


def _check_equivalence(model, forward, total, middle, counter_target, counter_name):
    reference_loss, reference_grads, reference_calls = _run(model, forward, 0, counter_target, counter_name)
    assert len(reference_calls) == total
    assert reference_grads
    for skip in (middle, total):
        loss, grads, calls = _run(model, forward, skip, counter_target, counter_name)
        torch.testing.assert_close(loss, reference_loss, rtol=1e-5, atol=1e-6)
        assert grads.keys() == reference_grads.keys()
        for name, grad in grads.items():
            torch.testing.assert_close(grad, reference_grads[name], rtol=1e-5, atol=1e-6, msg=f"{name} (skip {skip})")
        assert len(calls) == total - skip
    return reference_calls


def _check_bounds(model, total):
    assert model.checkpointed_block_count == total
    for bad in (-1, total + 1):
        with pytest.raises(ValueError, match="gradient_checkpointing_skip_blocks"):
            model.set_gradient_checkpointing_skip_blocks(bad)


def _apply_args(skip, **extra):
    values = dict(
        gradient_checkpointing=True,
        gradient_checkpointing_skip_blocks=skip,
        blocks_to_swap=0,
        blockwise_checkpointing=False,
    )
    values.update(extra)
    return SimpleNamespace(**values)


# ----------------------------------------------------------------------------------------------------------------- Wan


def _tiny_wan(model_version: str, seed: int = 0, num_layers: int = 4):
    from musubi_tuner.wan.modules.model import WanModel

    torch.manual_seed(seed)
    model = WanModel(
        model_type="t2v",
        model_version=model_version,
        patch_size=(1, 2, 2),
        text_len=8,
        in_dim=4,
        dim=32,
        ffn_dim=48,
        freq_dim=16,
        text_dim=16,
        out_dim=4,
        num_heads=2,
        num_layers=num_layers,
        attn_mode="torch",
    )
    return _randomize(model.float(), seed).train()


def _wan_forward(model):
    generator = torch.Generator().manual_seed(1)
    latents = torch.randn(4, 2, 4, 4, generator=generator, requires_grad=True)
    context = torch.randn(5, 16, generator=generator, requires_grad=True)

    def forward():
        output = model([latents], t=torch.tensor([600.0]), context=[context], seq_len=8)
        return output[0].square().mean(), (latents, context)

    return forward


@pytest.mark.parametrize("model_version", ["2.1", "2.2"])
def test_wan_skipped_blocks_keep_loss_and_gradients(model_version):
    from musubi_tuner.wan.modules import model as wan_model

    model = _tiny_wan(model_version)
    model.enable_gradient_checkpointing()
    calls = _check_equivalence(model, _wan_forward(model), 4, 2, wan_model, "checkpoint")
    assert [function.__self__ for function in calls] == list(model.blocks)
    _check_bounds(model, 4)
    assert partial_checkpointing.apply(model, _apply_args(3)) == 3
    assert [block.checkpoint_skipped for block in model.blocks] == [False, True, True, True]


def test_wan22_both_experts_keep_the_setting():
    """Wan 2.2 trains the high- and low-noise experts in one WanModel: the trainer swaps the other expert's weights in
    with ``load_state_dict(assign=True)`` (wan_train_network.swap_high_low_weights), which keeps the skipped blocks."""
    from musubi_tuner.wan.modules import model as wan_model

    low_noise = _tiny_wan("2.2", seed=0)
    high_noise_state = _tiny_wan("2.2", seed=5).state_dict()
    low_noise.enable_gradient_checkpointing()
    partial_checkpointing.apply(low_noise, _apply_args(2))
    info = low_noise.load_state_dict(high_noise_state, strict=True, assign=True)
    assert not info.missing_keys and not info.unexpected_keys
    assert low_noise.gradient_checkpointing_skip_blocks == 2
    assert [block.checkpoint_skipped for block in low_noise.blocks] == [False, False, True, True]
    # the swapped-in expert trains with the same gradients as with full checkpointing
    _check_equivalence(low_noise, _wan_forward(low_noise), 4, 1, wan_model, "checkpoint")


def test_wan_skip_survives_reenabling_checkpointing():
    from musubi_tuner.wan.modules import model as wan_model

    model = _tiny_wan("2.1")
    model.enable_gradient_checkpointing()
    model.set_gradient_checkpointing_skip_blocks(3)
    model.enable_gradient_checkpointing()
    counter = _CheckpointCounter(wan_model.checkpoint)
    original = wan_model.checkpoint
    wan_model.checkpoint = counter
    try:
        loss, _ = _wan_forward(model)()
        loss.backward()
    finally:
        wan_model.checkpoint = original
    assert len(counter.functions) == 1


# ----------------------------------------------------------------------------------------------------------- MiniMax H3


def _tiny_h3(num_layers: int = 4):
    from musubi_tuner.minimax_h3.model import MiniMaxH3Config, MiniMaxH3Model

    config = MiniMaxH3Config(
        hidden_size=16,
        num_layers=num_layers,
        token_refiner_num_layers=1,
        num_attention_heads=2,
        attention_head_dim=8,
        ffn_hidden_size=24,
        text_dim=12,
        timestep_input_dim=4,
        time_embed_hidden_size=16,
        time_embed_dim=8,
        rope_inv_freq_len=1,
    )
    model = _randomize(MiniMaxH3Model(config, dtype=torch.float32))
    with torch.no_grad():
        model.rope.inv_freq.fill_(1.0)
    return model.train()


def _h3_inputs():
    from musubi_tuner.minimax_h3.packing import H3VideoGeometry, build_h3_layout

    generator = torch.Generator().manual_seed(1)
    return {
        "video_latents": torch.randn(1, 24, 2, 4, 4, generator=generator, requires_grad=True),
        "audio_latents": torch.randn(1, 32, 2, 8, generator=generator, requires_grad=True),
        "text_hidden_states": torch.randn(1, 3, 12, generator=generator, requires_grad=True),
        "text_token_tags": torch.tensor([[1, 0, 1]], dtype=torch.int64),
        "layout": build_h3_layout(task="t2va", text_length=3, target_video=H3VideoGeometry(2, 4, 4), target_audio_frames=8),
        "model_t_video": torch.full((1,), 0.25),
        "model_t_audio": torch.full((1,), 0.75),
    }


def _h3_forward(model):
    inputs = _h3_inputs()

    def forward():
        output = model(**inputs)
        loss = output.video.square().mean() + output.audio.square().mean()
        return loss, (inputs["video_latents"], inputs["audio_latents"], inputs["text_hidden_states"])

    return forward


def test_minimax_h3_skipped_blocks_keep_loss_and_gradients():
    model = _tiny_h3()
    model.enable_gradient_checkpointing()
    calls = _check_equivalence(model, _h3_forward(model), 4, 2, torch.utils.checkpoint, "checkpoint")
    assert calls == list(model.blocks)  # the token refiner's block is never checkpointed
    _check_bounds(model, 4)
    assert partial_checkpointing.apply(model, _apply_args(1)) == 1
    assert model.gradient_checkpointing_skip_blocks == 1


def test_minimax_h3_no_grad_probe_forwards_are_unchanged():
    """The guidance uncond probe and the teacher run the training model under no_grad: same output, no graph."""
    model = _tiny_h3()
    model.enable_gradient_checkpointing()
    inputs = _h3_inputs()
    with torch.no_grad():
        reference = model(**inputs)
        model.set_gradient_checkpointing_skip_blocks(3)
        skipped = model(**inputs)
    assert not skipped.video.requires_grad and not skipped.audio.requires_grad
    torch.testing.assert_close(skipped.video, reference.video, rtol=0, atol=0)
    torch.testing.assert_close(skipped.audio, reference.audio, rtol=0, atol=0)


# ---------------------------------------------------------------------------------------------------------- Kandinsky 6


def _tiny_k6(num_visual_blocks: int = 4):
    from musubi_tuner.kandinsky6 import LITE_CONFIG, DiffusionTransformer3D

    config = dict(LITE_CONFIG)
    config.update(
        model_dim=64,
        model_dim_a=64,
        ff_dim=128,
        ff_dim_a=64,
        time_dim=32,
        time_dim_a=32,
        num_text_blocks=1,
        num_visual_blocks=num_visual_blocks,
        axes_dims=(16, 24, 24),
        axes_dims_a=(16, 24, 24),
        in_text_dim=48,
        in_text_dim2=16,
    )
    torch.manual_seed(0)
    return _randomize(DiffusionTransformer3D(**config)).train()


def _k6_forward(model):
    batch, frames, height, width, audio_len, text_len = 1, 2, 4, 4, 3, 5
    generator = torch.Generator().manual_seed(1)
    inputs = dict(
        x_video=torch.randn(batch, frames, height, width, 33, generator=generator, requires_grad=True),
        x_audio=torch.randn(batch, audio_len, 40, generator=generator, requires_grad=True),
        text_embed=torch.randn(batch, text_len, 48, generator=generator),
        pooled_text_embed=torch.randn(batch, 16, generator=generator),
        time=torch.rand(batch, generator=generator),
        visual_rope=model.visual_rope(
            (frames, height // 2, width // 2),
            [torch.arange(frames), torch.arange(height // 2), torch.arange(width // 2)],
        ),
        audio_rope=model.audio_rope(torch.arange(audio_len)),
        text_rope=[model.video_text_rope(torch.arange(text_len)), model.audio_text_rope(torch.arange(text_len))],
        attention_mask=torch.ones(batch, text_len, dtype=torch.bool),
        visual_token_type_ids=torch.zeros(batch, frames, dtype=torch.long),
    )

    def forward():
        video, audio = model(**inputs)
        return video.square().mean() + audio.square().mean(), (inputs["x_video"], inputs["x_audio"])

    return forward


def test_kandinsky6_skipped_blocks_keep_loss_and_gradients():
    from musubi_tuner.kandinsky6 import dit as k6_dit

    model = _tiny_k6()
    model.enable_gradient_checkpointing()
    # forward order: the video branch's text block, the audio branch's, then the 4 visual blocks
    forward_order = [*model.video_text_transformer_blocks, *model.audio_text_transformer_blocks, *model.visual_transformer_blocks]
    calls = _check_equivalence(model, _k6_forward(model), 6, 3, k6_dit, "checkpoint")
    assert calls == forward_order
    _check_bounds(model, 6)
    forward = _k6_forward(model)
    for skip in (2, 4, 5):
        _loss, _grads, calls = _run(model, forward, skip, k6_dit, "checkpoint")
        assert calls == forward_order[: 6 - skip], skip  # up to 4 only visual blocks, then the audio text block
    assert partial_checkpointing.apply(model, _apply_args(4)) == 4


def test_kandinsky6_released_block_counts():
    from musubi_tuner.kandinsky6 import LITE_CONFIG, PRO_CONFIG

    for config, expected in ((LITE_CONFIG, 36), (PRO_CONFIG, 68)):
        assert 2 * config["num_text_blocks"] + config["num_visual_blocks"] == expected


def test_kandinsky6_full_finetune_applies_the_setting():
    from musubi_tuner import kandinsky6_train as ft
    from musubi_tuner.training.parser_common import read_config_from_file

    required = ["--dit", "dit.safetensors", "--dataset_config", "d.toml", "--output_dir", "out", "--output_name", "o"]

    def parse(*extra):
        parser = ft.create_parser()
        args = read_config_from_file(parser.parse_args([*required, *extra]), parser)
        args.dit_dtype = None
        return args

    trainer = ft.Kandinsky6Trainer()
    model = _tiny_k6(num_visual_blocks=2)
    trainer._build_network(parse("--gradient_checkpointing", "--gradient_checkpointing_skip_blocks", "3"), None, model, None, None)
    assert model.gradient_checkpointing and model.gradient_checkpointing_skip_blocks == 3

    swapped = parse("--gradient_checkpointing", "--gradient_checkpointing_skip_blocks", "1", "--blocks_to_swap", "1")
    with pytest.raises(ValueError, match="blocks_to_swap"):
        trainer._build_network(swapped, None, _tiny_k6(num_visual_blocks=4), None, None)


# ------------------------------------------------------------------------------------------------------------------ LTX

_LTX_CONSTANTS = {
    "dropout": 0.0,
    "attention_bias": True,
    "num_vector_embeds": None,
    "activation_fn": "gelu-approximate",
    "num_embeds_ada_norm": 1000,
    "use_linear_projection": False,
    "only_cross_attention": False,
    "cross_attention_norm": True,
    "double_self_attention": False,
    "upcast_attention": False,
    "standardization_norm": "rms_norm",
    "norm_elementwise_affine": False,
    "qk_norm": "rms_norm",
    "positional_embedding_type": "rope",
    "use_audio_video_cross_attention": True,
    "share_ff": False,
    "av_cross_ada_norm": True,
    "use_middle_indices_grid": True,
}


def _ltx_config(**overrides) -> dict:
    config = dict(
        _LTX_CONSTANTS,
        num_attention_heads=2,
        attention_head_dim=8,
        in_channels=8,
        out_channels=8,
        num_layers=4,
        cross_attention_dim=16,
        caption_channels=16,
        attention_type="pytorch",
        cross_attention_adaln=True,
        caption_proj_before_connector=True,
        apply_gated_attention=True,
        rope_type="split",
        frequencies_precision="float64",
        positional_embedding_max_pos=[20, 2048, 2048],
    )
    config.update(overrides)
    return config


def _tiny_ltx(kind: str):
    from musubi_tuner.ltx_2.model.transformer.model_configurator import LTXModelConfigurator, LTXVideoOnlyModelConfigurator
    from musubi_tuner.networks.lora_ltx2 import LTX2Wrapper

    torch.manual_seed(0)
    if kind == "ltx23_video":
        model = LTXVideoOnlyModelConfigurator.from_config({"transformer": _ltx_config()})
    else:  # LTX-2.5 audio + video
        config = _ltx_config(
            ff_bias=False,
            use_keyframes_abs_pos_embedding=True,
            audio_num_attention_heads=2,
            audio_attention_head_dim=8,
            audio_in_channels=8,
            audio_out_channels=8,
            audio_cross_attention_dim=16,
            av_ca_timestep_scale_multiplier=1000.0,
            audio_positional_embedding_max_pos=[20],
        )
        model = LTXModelConfigurator.from_config({"transformer": config})
    model = _randomize(model.float(), std=0.05).train()
    return model, LTX2Wrapper(model).train()


def _ltx_forward(kind, wrapper):
    generator = torch.Generator().manual_seed(2)
    video = torch.randn(1, 8, 2, 2, 2, generator=generator, requires_grad=True)
    mask = torch.ones(1, 5, dtype=torch.long)
    if kind == "ltx23_video":
        context = torch.randn(1, 5, 16, generator=generator, requires_grad=True)

        def forward():
            output = wrapper(video, timestep=torch.tensor([0.6]), context=context, attention_mask=mask, frame_rate=24)
            return output.float().square().mean(), (video, context)

        return forward

    audio = torch.randn(1, 4, 4, 2, generator=generator, requires_grad=True)
    context = torch.randn(1, 5, 32, generator=generator, requires_grad=True)

    def forward():
        output = wrapper([video, audio], timestep=torch.tensor([0.6]), context=context, attention_mask=mask, frame_rate=24)
        return output[0].float().square().mean() + output[1].float().square().mean(), (video, audio, context)

    return forward


@pytest.mark.parametrize("kind", ["ltx23_video", "ltx25_audio_video"])
def test_ltx_skipped_blocks_keep_loss_and_gradients(kind):
    model, wrapper = _tiny_ltx(kind)
    wrapper.enable_gradient_checkpointing(False, blocks_to_checkpoint=-1)
    _check_equivalence(wrapper, _ltx_forward(kind, wrapper), 4, 2, torch.utils.checkpoint, "checkpoint")
    _check_bounds(wrapper, 4)
    assert partial_checkpointing.apply(wrapper, _apply_args(3)) == 3
    assert [block.checkpoint_skipped for block in model.transformer_blocks] == [False, True, True, True]
    assert all(block.gradient_checkpointing for block in model.transformer_blocks)


def test_ltx_skip_survives_reenabling_checkpointing():
    model, wrapper = _tiny_ltx("ltx23_video")
    wrapper.enable_gradient_checkpointing(False, blocks_to_checkpoint=-1)
    wrapper.set_gradient_checkpointing_skip_blocks(1)
    wrapper.enable_gradient_checkpointing(False, blocks_to_checkpoint=-1)
    assert [block.checkpoint_skipped for block in model.transformer_blocks] == [False, False, False, True]
    counter = _CheckpointCounter(torch.utils.checkpoint.checkpoint)
    original = torch.utils.checkpoint.checkpoint
    torch.utils.checkpoint.checkpoint = counter
    try:
        loss, _ = _ltx_forward("ltx23_video", wrapper)()
        loss.backward()
    finally:
        torch.utils.checkpoint.checkpoint = original
    assert len(counter.functions) == 3


@pytest.mark.parametrize(
    ("enable_kwargs", "message"),
    [
        ({"blocks_to_checkpoint": 2}, "blocks_to_checkpoint 2"),
        ({"blocks_to_checkpoint": 0}, "blocks_to_checkpoint 0"),
        ({"activation_cpu_offloading": True}, "gradient_checkpointing_cpu_offload"),
        ({"weight_cpu_offloading": True}, "blockwise_checkpointing"),
    ],
)
def test_ltx_model_refuses_its_own_partial_layouts_and_offloads(enable_kwargs, message):
    model, wrapper = _tiny_ltx("ltx23_video")
    activation = enable_kwargs.pop("activation_cpu_offloading", False)
    wrapper.enable_gradient_checkpointing(activation, **enable_kwargs)
    with pytest.raises(ValueError, match=message):
        wrapper.set_gradient_checkpointing_skip_blocks(1)
    wrapper.set_gradient_checkpointing_skip_blocks(0)  # 0 is always accepted
    assert not any(block.checkpoint_skipped for block in model.transformer_blocks)


def test_ltx_model_accepts_a_block_range_covering_every_block():
    model, wrapper = _tiny_ltx("ltx23_video")
    wrapper.enable_gradient_checkpointing(False, blocks_to_checkpoint=4)
    wrapper.set_gradient_checkpointing_skip_blocks(2)
    assert model.gradient_checkpointing_skip_blocks == 2


def test_ltx_model_refuses_bounded_activation_offload():
    model, wrapper = _tiny_ltx("ltx23_video")
    wrapper.enable_gradient_checkpointing(False, blocks_to_checkpoint=-1)
    model._ltx2_bounded_activation_offloader = object()
    with pytest.raises(ValueError, match="ltx2_bounded_activation_offload"):
        wrapper.set_gradient_checkpointing_skip_blocks(1)


def _ltx_args(**extra):
    values = dict(
        gradient_checkpointing=True,
        gradient_checkpointing_skip_blocks=4,
        blocks_to_checkpoint=-1,
        blocks_to_swap=0,
        blockwise_checkpointing=False,
        gradient_checkpointing_cpu_offload=False,
        ltx2_partial_gradient_checkpointing=None,
        ltx2_bounded_activation_offload=False,
        ltx2_model_parallel=False,
        ltx2_remote_stage=None,
    )
    values.update(extra)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"blocks_to_checkpoint": 20}, "blocks_to_checkpoint 20"),
        ({"blocks_to_checkpoint": 0}, "blocks_to_checkpoint 0"),
        ({"ltx2_partial_gradient_checkpointing": True}, "ltx2_partial_gradient_checkpointing"),
        ({"gradient_checkpointing_cpu_offload": True}, "gradient_checkpointing_cpu_offload"),
        ({"blockwise_checkpointing": True}, "blockwise_checkpointing"),
        ({"ltx2_bounded_activation_offload": True}, "ltx2_bounded_activation_offload"),
        ({"ltx2_model_parallel": True}, "ltx2_model_parallel"),
        ({"ltx2_remote_stage": "host:1234"}, "ltx2_remote_stage"),
        ({"blocks_to_swap": 4}, "blocks_to_swap"),
    ],
)
def test_ltx_trainer_refuses_contradictory_options_before_loading(extra, message):
    from musubi_tuner.ltx2_train_network import validate_ltx2_gradient_checkpointing_skip_blocks

    with pytest.raises(ValueError, match=message):
        validate_ltx2_gradient_checkpointing_skip_blocks(_ltx_args(**extra))
    # without skipped blocks, or without gradient checkpointing, the same options pass
    validate_ltx2_gradient_checkpointing_skip_blocks(_ltx_args(gradient_checkpointing_skip_blocks=0, **extra))
    validate_ltx2_gradient_checkpointing_skip_blocks(_ltx_args(gradient_checkpointing=False, **extra))


def test_ltx_trainer_accepts_the_default_layout():
    from musubi_tuner.ltx2_train_network import validate_ltx2_gradient_checkpointing_skip_blocks

    validate_ltx2_gradient_checkpointing_skip_blocks(_ltx_args())
    validate_ltx2_gradient_checkpointing_skip_blocks(_ltx_args(blocks_to_checkpoint=None))
