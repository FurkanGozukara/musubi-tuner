"""Partial gradient checkpointing (--gradient_checkpointing_skip_blocks) for Qwen-Image, Qwen-Image 2.1, Z-Image, ERNIE-Image,
Mage-Flow and HiDream-O1 (training/partial_checkpointing.py model contract).

Per model a tiny random FP32 model runs forward + backward with 0, a middle number and all blocks skipped: the loss and every
gradient equal full checkpointing (and no checkpointing), the block-level checkpoint calls of the forward drop by the skipped
count, and the backward recomputes exactly the checkpointed blocks. CUDA-only tests repeat it with activation CPU offload,
where a skipped block after an offloaded one must bring the hidden states back to the GPU.
"""

from __future__ import annotations

import argparse
import functools
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import torch.utils.checkpoint

from musubi_tuner.training import partial_checkpointing

SRC = Path(__file__).resolve().parents[1] / "src" / "musubi_tuner"


def _randomize(model: torch.nn.Module, seed: int) -> torch.nn.Module:
    """Random weights everywhere (several models zero-initialize their output layers or leave pad tokens empty)."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            noise = torch.randn(parameter.shape, generator=generator, dtype=torch.float32)
            if parameter.ndim == 1:
                parameter.copy_(1.0 + 0.1 * noise)
            else:
                parameter.copy_(0.2 * noise)
    return model


class _Counter:
    """Counts the checkpoint calls of the forward and the block executions of forward + backward."""

    def __init__(self):
        self.checkpoint_calls = []
        self.block_runs = 0
        self.backward = False  # checkpoint calls are counted in the forward only (recomputes run nested ones again)

    def wrap_checkpoint(self, original):
        @functools.wraps(original)
        def counting(function, *args, **kwargs):
            if not self.backward:
                self.checkpoint_calls.append(function)
            return original(function, *args, **kwargs)

        return counting

    def wrap_block(self, original):
        @functools.wraps(original)
        def counting(*args, **kwargs):
            self.block_runs += 1
            return original(*args, **kwargs)

        return counting


def _grads(model: torch.nn.Module, *extra: torch.Tensor) -> dict:
    grads = {name: parameter.grad.detach().clone() for name, parameter in model.named_parameters() if parameter.grad is not None}
    for index, tensor in enumerate(extra):
        grads[f"input{index}"] = tensor.grad.detach().clone()
    return grads


def _assert_same(reference: tuple, result: tuple, label: str) -> None:
    loss_ref, grads_ref = reference[:2]
    loss, grads = result[:2]
    torch.testing.assert_close(loss, loss_ref, rtol=1e-6, atol=1e-7, msg=f"{label}: loss")
    assert grads.keys() == grads_ref.keys(), label
    for name in grads_ref:
        torch.testing.assert_close(grads[name], grads_ref[name], rtol=1e-5, atol=1e-6, msg=f"{label}: gradient of {name}")


def _check_model(run, total: int, mid: int, *, block_level=lambda function: True) -> None:
    """``run(skip)`` returns (loss, grads, counter) for one forward + backward; ``skip=None`` runs without checkpointing."""
    plain = run(None)
    full = run(0)
    _assert_same(plain, full, "full checkpointing vs none")
    assert plain[2].checkpoint_calls == []
    assert plain[2].block_runs == total
    for skip in (mid, total):
        result = run(skip)
        _assert_same(full, result, f"skip {skip}")
        counter = result[2]
        calls = [function for function in counter.checkpoint_calls if block_level(function)]
        full_calls = [function for function in full[2].checkpoint_calls if block_level(function)]
        assert len(full_calls) == total
        assert len(calls) == total - skip, f"skip {skip}: {len(calls)} block checkpoint calls"
        # forward runs every block once, the backward recomputes the checkpointed ones
        assert counter.block_runs == total + (total - skip), f"skip {skip}: {counter.block_runs} block runs"


def _check_contract(model, total: int) -> None:
    assert model.checkpointed_block_count == total
    with pytest.raises(ValueError):
        model.set_gradient_checkpointing_skip_blocks(total + 1)
    with pytest.raises(ValueError):
        model.set_gradient_checkpointing_skip_blocks(-1)
    model.set_gradient_checkpointing_skip_blocks(total)
    model.set_gradient_checkpointing_skip_blocks(0)


def _apply_args(skip: int, **overrides) -> argparse.Namespace:
    values = dict(gradient_checkpointing=True, gradient_checkpointing_skip_blocks=skip, blocks_to_swap=0)
    values.update(overrides)
    return argparse.Namespace(**values)


# ---------------------------------------------------------------------------------------------------------- Qwen-Image


def _qwen_image(device="cpu"):
    from musubi_tuner.qwen_image.qwen_image_model import QwenImageTransformer2DModel

    model = QwenImageTransformer2DModel(
        patch_size=2,
        in_channels=16,
        out_channels=4,
        num_layers=4,
        attention_head_dim=8,
        num_attention_heads=2,
        joint_attention_dim=12,
        axes_dims_rope=(2, 2, 4),
        attn_mode="torch",
    )
    return _randomize(model, 11).to(device).train()


def _run_qwen_image(monkeypatch, model, skip, cpu_offload=False):
    from musubi_tuner.qwen_image import qwen_image_model

    counter = _Counter()
    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", counter.wrap_checkpoint(torch.utils.checkpoint.checkpoint))
    monkeypatch.setattr(
        qwen_image_model.QwenImageTransformerBlock,
        "forward",
        counter.wrap_block(qwen_image_model.QwenImageTransformerBlock.forward),
    )
    device = model.img_in.weight.device
    generator = torch.Generator().manual_seed(5)
    hidden = torch.randn(1, 4, 16, generator=generator).to(device).requires_grad_(True)
    text = torch.randn(1, 5, 12, generator=generator).to(device).requires_grad_(True)
    if skip is None:
        model.disable_gradient_checkpointing()
    else:
        model.enable_gradient_checkpointing(cpu_offload)
        partial_checkpointing.apply(model, _apply_args(skip))
    model.zero_grad(set_to_none=True)
    out = model(
        hidden_states=hidden,
        encoder_hidden_states=text,
        encoder_hidden_states_mask=None,
        timestep=torch.tensor([0.4], device=device),
        img_shapes=[[(1, 2, 2)]],
        txt_seq_lens=[5],
    )
    loss = (out.float() * torch.linspace(-1, 1, out.numel(), device=device).view_as(out)).square().mean()
    counter.backward = True
    loss.backward()
    monkeypatch.undo()
    return loss.detach(), _grads(model, hidden, text), counter


def test_qwen_image_partial_checkpointing(monkeypatch):
    model = _qwen_image()
    _check_contract(model, 4)
    _check_model(lambda skip: _run_qwen_image(monkeypatch, model, skip), 4, 2)


def test_qwen_image_partial_checkpointing_with_activation_offload_on_cpu(monkeypatch):
    model = _qwen_image()
    full = _run_qwen_image(monkeypatch, model, 0, cpu_offload=True)
    for skip in (2, 4):
        _assert_same(full, _run_qwen_image(monkeypatch, model, skip, cpu_offload=True), f"offload skip {skip}")


def test_qwen_image_real_block_count():
    from musubi_tuner.qwen_image.qwen_image_model import QwenImageTransformer2DModel

    with torch.device("meta"):
        model = QwenImageTransformer2DModel(num_layers=60)
    assert model.checkpointed_block_count == 60


# ------------------------------------------------------------------------------------------------------ Qwen-Image 2.1

QWEN21_TINY = dict(
    in_channels=4,
    out_channels=4,
    num_layers=4,
    attention_head_dim=8,
    num_attention_heads=2,
    context_in_dim=12,
    axes_dims_rope=[2, 2, 4],
)


def _qwen_image_21(device="cpu"):
    from musubi_tuner.qwen_image_21.qwen_image_21_model import QwenImage21Transformer2DModel

    return _randomize(QwenImage21Transformer2DModel(**QWEN21_TINY), 12).to(device).train()


def _run_qwen_image_21(monkeypatch, model, skip, cpu_offload=False):
    from musubi_tuner.qwen_image_21 import qwen_image_21_model

    counter = _Counter()
    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", counter.wrap_checkpoint(torch.utils.checkpoint.checkpoint))
    monkeypatch.setattr(
        qwen_image_21_model.QwenImage21TransformerBlock,
        "forward",
        counter.wrap_block(qwen_image_21_model.QwenImage21TransformerBlock.forward),
    )
    device = model.proj_out.weight.device
    generator = torch.Generator().manual_seed(6)
    hidden = torch.randn(2, 4, 4, generator=generator).to(device).requires_grad_(True)
    text = torch.randn(2, 5, 12, generator=generator).to(device).requires_grad_(True)
    if skip is None:
        model.disable_gradient_checkpointing()
    else:
        model.enable_gradient_checkpointing(cpu_offload)
        partial_checkpointing.apply(model, _apply_args(skip))
    model.zero_grad(set_to_none=True)
    out = model(
        hidden_states=hidden,
        encoder_hidden_states=text,
        timestep=torch.tensor([0.2, 0.7], device=device),
        img_shapes=[[(1, 2, 2)]],
        txt_seq_lens=[3, 5],
    )
    loss = (out.float() * torch.linspace(-1, 1, out.numel(), device=device).view_as(out)).square().mean()
    counter.backward = True
    loss.backward()
    monkeypatch.undo()
    return loss.detach(), _grads(model, hidden, text), counter


def test_qwen_image_21_partial_checkpointing(monkeypatch):
    model = _qwen_image_21()
    _check_contract(model, 4)
    _check_model(lambda skip: _run_qwen_image_21(monkeypatch, model, skip), 4, 2)
    with pytest.raises(ValueError, match="Qwen-Image 2.1"):
        model.set_gradient_checkpointing_skip_blocks(5)


def test_qwen_image_21_partial_checkpointing_with_activation_offload_on_cpu(monkeypatch):
    model = _qwen_image_21()
    full = _run_qwen_image_21(monkeypatch, model, 0, cpu_offload=True)
    for skip in (1, 4):
        _assert_same(full, _run_qwen_image_21(monkeypatch, model, skip, cpu_offload=True), f"offload skip {skip}")


# ------------------------------------------------------------------------------------------------------------- Z-Image


def _zimage(device="cpu"):
    from musubi_tuner.zimage.zimage_model import ZImageTransformer2DModel

    model = ZImageTransformer2DModel(
        all_patch_size=(2,),
        all_f_patch_size=(1,),
        in_channels=4,
        dim=32,
        n_layers=4,
        n_refiner_layers=2,
        n_heads=4,
        n_kv_heads=4,
        cap_feat_dim=24,
        axes_dims=[2, 2, 4],
        axes_lens=[32, 32, 32],
        attn_mode="torch",
    )
    return _randomize(model, 13).to(device).train()


def _run_zimage(monkeypatch, model, skip, cpu_offload=False):
    from musubi_tuner.zimage import zimage_model

    counter = _Counter()
    monkeypatch.setattr(zimage_model, "checkpoint", counter.wrap_checkpoint(zimage_model.checkpoint))
    monkeypatch.setattr(
        zimage_model.ZImageTransformerBlock, "_forward", counter.wrap_block(zimage_model.ZImageTransformerBlock._forward)
    )
    device = model.t_embedder.mlp[0].weight.device
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(1, 4, 1, 4, 4, generator=generator).to(device).requires_grad_(True)
    cap = torch.randn(1, 6, 24, generator=generator).to(device).requires_grad_(True)
    if skip is None:
        model.disable_gradient_checkpointing()
    else:
        model.enable_gradient_checkpointing(cpu_offload)
        partial_checkpointing.apply(model, _apply_args(skip))
    model.zero_grad(set_to_none=True)
    out = model(x, torch.tensor([0.3], device=device), cap, None)
    loss = (out.float() * torch.linspace(-1, 1, out.numel(), device=device).view_as(out)).square().mean()
    counter.backward = True
    loss.backward()
    monkeypatch.undo()
    return loss.detach(), _grads(model, x, cap), counter


def _zimage_block_level(function) -> bool:
    from musubi_tuner.zimage.zimage_model import FeedForward, ZImageAttention

    return not isinstance(getattr(function, "__self__", None), (ZImageAttention, FeedForward))


def test_zimage_partial_checkpointing(monkeypatch):
    model = _zimage()
    _check_contract(model, 8)  # 2 noise refiner + 2 context refiner + 4 layers
    run = functools.partial(_run_zimage, monkeypatch, model)
    _check_model(run, 8, 3, block_level=_zimage_block_level)
    # a skipped block leaves its attention and feed-forward unchecked too
    for skip in (3, 6):
        calls = run(skip)[2].checkpoint_calls
        assert len(calls) == 3 * (8 - skip)
    # skipping into the refiners: 5 = 4 layers + the last context refiner block
    model.enable_gradient_checkpointing()
    model.set_gradient_checkpointing_skip_blocks(5)
    flags = [block.gradient_checkpointing for block in model._checkpointed_blocks()]
    assert flags == [True, True, True, False, False, False, False, False]
    assert not model.context_refiner[1].attention.gradient_checkpointing
    assert not model.context_refiner[1].feed_forward.gradient_checkpointing
    # enable_gradient_checkpointing() keeps the skip
    model.enable_gradient_checkpointing()
    assert [block.gradient_checkpointing for block in model._checkpointed_blocks()] == flags
    model.set_gradient_checkpointing_skip_blocks(0)
    assert all(block.gradient_checkpointing for block in model._checkpointed_blocks())


def test_zimage_partial_checkpointing_with_activation_offload_on_cpu(monkeypatch):
    model = _zimage()
    full = _run_zimage(monkeypatch, model, 0, cpu_offload=True)
    for skip in (2, 5, 8):
        _assert_same(full, _run_zimage(monkeypatch, model, skip, cpu_offload=True), f"offload skip {skip}")


def test_zimage_real_block_count():
    from musubi_tuner.zimage import zimage_config
    from musubi_tuner.zimage.zimage_model import ZImageTransformer2DModel

    with torch.device("meta"):
        model = ZImageTransformer2DModel(
            n_layers=zimage_config.DEFAULT_TRANSFORMER_N_LAYERS,
            n_refiner_layers=zimage_config.DEFAULT_TRANSFORMER_N_REFINER_LAYERS,
        )
    assert model.checkpointed_block_count == 34


# --------------------------------------------------------------------------------------------------------- ERNIE-Image


def _ernie(device="cpu"):
    from musubi_tuner.ernie_image.ernie_image_model import ErnieImageTransformer2DModel

    model = ErnieImageTransformer2DModel(
        hidden_size=32,
        num_attention_heads=2,
        num_layers=4,
        ffn_hidden_size=64,
        in_channels=4,
        out_channels=4,
        patch_size=1,
        text_in_dim=12,
        rope_axes_dim=(4, 6, 6),
        attn_mode="torch",
    )
    return _randomize(model, 14).to(device).train()


def _run_ernie(monkeypatch, model, skip):
    from musubi_tuner.ernie_image import ernie_image_model

    counter = _Counter()
    monkeypatch.setattr(ernie_image_model, "checkpoint", counter.wrap_checkpoint(ernie_image_model.checkpoint))
    monkeypatch.setattr(
        ernie_image_model.ErnieImageSharedAdaLNBlock,
        "forward",
        counter.wrap_block(ernie_image_model.ErnieImageSharedAdaLNBlock.forward),
    )
    generator = torch.Generator().manual_seed(8)
    hidden = torch.randn(1, 4, 3, 3, generator=generator).requires_grad_(True)
    text = torch.randn(1, 5, 12, generator=generator).requires_grad_(True)
    if skip is None:
        model.disable_gradient_checkpointing()
    else:
        model.enable_gradient_checkpointing()
        partial_checkpointing.apply(model, _apply_args(skip))
    model.zero_grad(set_to_none=True)
    out = model(hidden, torch.tensor([0.6]), text, torch.tensor([4]))
    loss = (out.float() * torch.linspace(-1, 1, out.numel()).view_as(out)).square().mean()
    counter.backward = True
    loss.backward()
    monkeypatch.undo()
    return loss.detach(), _grads(model, hidden, text), counter


def test_ernie_image_partial_checkpointing(monkeypatch):
    model = _ernie()
    _check_contract(model, 4)
    _check_model(lambda skip: _run_ernie(monkeypatch, model, skip), 4, 2)


def test_ernie_image_real_block_count():
    from musubi_tuner.ernie_image.ernie_image_model import ErnieImageTransformer2DModel

    with torch.device("meta"):
        assert ErnieImageTransformer2DModel().checkpointed_block_count == 36


# ----------------------------------------------------------------------------------------------------------- Mage-Flow


def _mage_config():
    from musubi_tuner.mage_flow.utils import MageFlowConfig

    return MageFlowConfig(
        in_channels=4,
        out_channels=4,
        context_in_dim=7,
        hidden_size=16,
        depth=4,
        num_heads=2,
        axes_dim=(2, 2, 4),
        text_max_length=16,
        checkpoint=False,
    )


def _mage_flow(device="cpu"):
    from musubi_tuner.mage_flow.model import MageFlow

    return _randomize(MageFlow(_mage_config()), 15).to(device).train()


def _run_mage_flow(monkeypatch, model, skip, cpu_offload=False):
    from musubi_tuner.mage_flow import model as mage_model
    from musubi_tuner.mage_flow.utils import pack_training_batch

    counter = _Counter()
    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", counter.wrap_checkpoint(torch.utils.checkpoint.checkpoint))
    monkeypatch.setattr(
        mage_model.MageFlowTransformerBlock, "forward", counter.wrap_block(mage_model.MageFlowTransformerBlock.forward)
    )
    device = model.img_in.weight.device
    generator = torch.Generator().manual_seed(9)
    packed = pack_training_batch(
        torch.randn(2, 4, 2, 2, generator=generator).to(device),
        [torch.randn(2, 7, generator=generator).to(device), torch.randn(3, 7, generator=generator).to(device)],
        torch.tensor([0.4, 0.6], device=device),
        image_dim=4,
        text_dim=7,
        text_max_length=16,
    )
    packed.image_tokens.requires_grad_(True)
    packed.text_tokens.requires_grad_(True)
    if skip is None:
        model.disable_gradient_checkpointing()
    else:
        model.enable_gradient_checkpointing(cpu_offload=cpu_offload)
        partial_checkpointing.apply(model, _apply_args(skip))
    model.zero_grad(set_to_none=True)
    out = model(packed)
    loss = (out.float() * torch.linspace(-1, 1, out.numel(), device=device).view_as(out)).square().mean()
    counter.backward = True
    loss.backward()
    monkeypatch.undo()
    return loss.detach(), _grads(model, packed.image_tokens, packed.text_tokens), counter


def test_mage_flow_partial_checkpointing(monkeypatch):
    model = _mage_flow()
    _check_contract(model, 4)
    _check_model(lambda skip: _run_mage_flow(monkeypatch, model, skip), 4, 2)


def test_mage_flow_partial_checkpointing_with_activation_offload_on_cpu(monkeypatch):
    model = _mage_flow()
    full = _run_mage_flow(monkeypatch, model, 0, cpu_offload=True)
    for skip in (3, 4):
        _assert_same(full, _run_mage_flow(monkeypatch, model, skip, cpu_offload=True), f"offload skip {skip}")


def test_mage_flow_real_block_count():
    from musubi_tuner.mage_flow.model import MageFlow
    from musubi_tuner.mage_flow.utils import MageFlowConfig

    with torch.device("meta"):
        assert MageFlow(MageFlowConfig.released()).checkpointed_block_count == 12


# ---------------------------------------------------------------------------------------------------------- HiDream-O1


def _hidream_text_config(layers=4):
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig

    config = Qwen3VLTextConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
        max_position_embeddings=512,
        rope_scaling={"rope_type": "default", "mrope_section": [3, 3, 2], "mrope_interleaved": True, "rope_theta": 5000000},
    )
    config._attn_implementation = "sdpa"
    return config


def _hidream_text_model():
    from musubi_tuner.hidream_o1.qwen3_vl_transformers import Qwen3VLTextModel

    torch.manual_seed(0)
    model = Qwen3VLTextModel(_hidream_text_config()).float()
    return _randomize(model, 16).train()


def _count_hf_checkpointing(model, counter):
    """transformers binds its checkpoint function per module at gradient_checkpointing_enable(): wrap those."""
    for module in model.modules():
        function = module.__dict__.get("_gradient_checkpointing_func")
        if function is not None and not hasattr(function, "__wrapped_by_test__"):
            wrapped = counter.wrap_checkpoint(function)
            wrapped.__wrapped_by_test__ = True
            module._gradient_checkpointing_func = wrapped


def _run_hidream(monkeypatch, model, skip, *, enable_after_skip=False):
    from musubi_tuner.hidream_o1 import qwen3_vl_transformers as qvl

    counter = _Counter()
    monkeypatch.setattr(qvl.Qwen3VLTextDecoderLayer, "forward", counter.wrap_block(qvl.Qwen3VLTextDecoderLayer.forward))
    if skip is None:
        model.gradient_checkpointing_disable()
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        partial_checkpointing.apply(model, _apply_args(skip))
        if enable_after_skip:  # sets every layer's own flag again: the skip must still hold
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        _count_hf_checkpointing(model, counter)
    generator = torch.Generator().manual_seed(10)
    embeds = torch.randn(1, 12, 64, generator=generator).requires_grad_(True)
    position_ids = torch.arange(12).view(1, 1, -1).expand(3, 1, -1)
    model.zero_grad(set_to_none=True)
    out = model(inputs_embeds=embeds, position_ids=position_ids, use_cache=False).last_hidden_state
    loss = (out.float() * torch.linspace(-1, 1, out.numel()).view_as(out)).square().mean()
    counter.backward = True
    loss.backward()
    monkeypatch.undo()
    return loss.detach(), _grads(model, embeds), counter


def _hidream_decoder_loop_call(function) -> bool:
    """The decoder loop checkpoints ``decoder_layer.__call__``; the layer's own __call__ (transformers 5) checkpoints a
    ``functools.partial`` of ``nn.Module.__call__`` one level down."""
    from musubi_tuner.hidream_o1.qwen3_vl_transformers import Qwen3VLTextDecoderLayer

    return isinstance(getattr(function, "__self__", None), Qwen3VLTextDecoderLayer)


def test_hidream_o1_partial_checkpointing(monkeypatch):
    model = _hidream_text_model()
    _check_contract(model, 4)
    run = functools.partial(_run_hidream, monkeypatch, model)
    _check_model(run, 4, 2, block_level=_hidream_decoder_loop_call)
    # both levels (the decoder loop and the layer's own nested checkpoint) drop for a skipped layer
    for skip in (0, 2, 4):
        calls = run(skip)[2].checkpoint_calls
        assert len(calls) == 2 * (4 - skip)
    model.set_gradient_checkpointing_skip_blocks(2)
    assert [layer.gradient_checkpointing for layer in model.layers] == [True, True, False, False]
    model.set_gradient_checkpointing_skip_blocks(0)
    assert all(layer.gradient_checkpointing for layer in model.layers)


def test_hidream_o1_partial_checkpointing_survives_a_later_enable(monkeypatch):
    model = _hidream_text_model()
    full = _run_hidream(monkeypatch, model, 0)
    result = _run_hidream(monkeypatch, model, 3, enable_after_skip=True)
    _assert_same(full, result, "enable after skip")
    assert result[2].block_runs == 4 + 1
    assert len(result[2].checkpoint_calls) == 2 * 1


def _fake_flash_attn(q, k, v, softmax_scale=None, causal=False):
    """Stand-in for flash_attn_func on the CPU: [B, S, H, D] layout, grouped-query heads."""
    heads, kv_heads = q.shape[2], k.shape[2]
    if kv_heads != heads:
        k = k.repeat_interleave(heads // kv_heads, dim=2)
        v = v.repeat_interleave(heads // kv_heads, dim=2)
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float(), is_causal=causal, scale=softmax_scale
    )
    return out.transpose(1, 2).to(q.dtype)


def _run_hidream_flash(monkeypatch, model, skip):
    from musubi_tuner.hidream_o1 import qwen3_vl_transformers as qvl

    counter = _Counter()
    monkeypatch.setattr(qvl, "_flash_attn_func", _fake_flash_attn)
    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", counter.wrap_checkpoint(torch.utils.checkpoint.checkpoint))
    monkeypatch.setattr(qvl.Qwen3VLTextDecoderLayer, "forward", counter.wrap_block(qvl.Qwen3VLTextDecoderLayer.forward))
    if skip is None:
        model.gradient_checkpointing_disable()
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        partial_checkpointing.apply(model, _apply_args(skip))
    generator = torch.Generator().manual_seed(11)
    embeds = torch.randn(1, 12, 64, generator=generator).to(torch.bfloat16).requires_grad_(True)
    position_ids = torch.arange(12).view(1, 1, -1).expand(3, 1, -1)
    token_types = torch.tensor([[0] * 5 + [1] * 7])
    model.zero_grad(set_to_none=True)
    out, _ = qvl.Qwen3VLModel._run_decoder_flash(SimpleNamespace(language_model=model), embeds, position_ids, token_types)
    loss = (out.float() * torch.linspace(-1, 1, out.numel()).view_as(out)).square().mean()
    counter.backward = True
    loss.backward()
    monkeypatch.undo()
    return loss.detach(), _grads(model, embeds), counter


def test_hidream_o1_flash_path_partial_checkpointing(monkeypatch):
    model = _hidream_text_model().to(torch.bfloat16)  # the flash path runs its attention in BF16
    _check_model(lambda skip: _run_hidream_flash(monkeypatch, model, skip), 4, 1)


def test_hidream_o1_conditional_generation_delegates_to_the_decoder():
    from musubi_tuner.hidream_o1.qwen3_vl_transformers import Qwen3VLForConditionalGeneration

    text_model = _hidream_text_model()
    holder = SimpleNamespace(language_model=text_model)
    assert Qwen3VLForConditionalGeneration.checkpointed_block_count.fget(holder) == 4
    Qwen3VLForConditionalGeneration.set_gradient_checkpointing_skip_blocks(holder, 3)
    assert text_model.gradient_checkpointing_skip_blocks == 3
    with pytest.raises(ValueError, match="HiDream-O1"):
        Qwen3VLForConditionalGeneration.set_gradient_checkpointing_skip_blocks(holder, 5)


def test_hidream_o1_real_block_count():
    from musubi_tuner.hidream_o1.qwen3_vl_transformers import Qwen3VLTextModel

    config = _hidream_text_config(layers=36)
    with torch.device("meta"):
        assert Qwen3VLTextModel(config).checkpointed_block_count == 36


# --------------------------------------------------- fused weights split on load + fused backward pass (fine-tuning)


def _train_with_in_place_updates(model, forward) -> None:
    """One backward with a parameter update inside it, as the fine-tuning scripts' fused Adafactor hooks do."""
    handles = []
    for parameter in model.parameters():

        def hook(tensor):
            with torch.no_grad():
                tensor.add_(tensor.grad, alpha=-1e-4)
            tensor.grad = None

        handles.append(parameter.register_post_accumulate_grad_hook(hook))
    try:
        forward().square().mean().backward()
    finally:
        for handle in handles:
            handle.remove()


def _assert_split_parts_are_own_tensors(parts) -> None:
    pointers = [part.untyped_storage().data_ptr() for part in parts]
    assert len(set(pointers)) == len(pointers)
    assert all(part._base is None for part in parts)


@pytest.mark.parametrize("skip", [0, 1, 3])
def test_qwen_image_21_fused_gate_up_checkpoint_trains_with_in_place_updates(tmp_path, skip):
    """ComfyUI's Qwen-Image 2.1 files fuse img_mlp.gate_up; split into two views of one tensor, the fused backward pass's
    update of one half bumped the shared version counter and failed the other's backward in an unchecked block
    (RuntimeError: ... modified by an inplace operation ... output 0 of AsStrided)."""
    import json

    from safetensors.torch import save_file

    from musubi_tuner.qwen_image_21.qwen_image_21_model import QwenImage21Transformer2DModel, load_model

    tiny = dict(QWEN21_TINY, num_layers=3)
    torch.manual_seed(0)
    state = QwenImage21Transformer2DModel(**tiny).state_dict()
    fused = {}
    for key, value in state.items():
        if key.endswith(".img_mlp.gate_layer.weight"):
            fused[key.replace("gate_layer", "gate_up")] = torch.cat([value, state[key.replace("gate_layer", "proj")]])
        elif not key.endswith(".img_mlp.proj.weight"):
            fused[key] = value.contiguous()
    path = tmp_path / "fused.safetensors"
    save_file(fused, str(path), metadata={"qwen_image_21_config": json.dumps(tiny)})
    model = load_model(str(path), device="cpu", loading_device="cpu", dtype=torch.float32)
    mlp = model.transformer_blocks[0].img_mlp
    _assert_split_parts_are_own_tensors([mlp.gate_layer.weight, mlp.proj.weight])

    model.train().requires_grad_(True)
    model.enable_gradient_checkpointing()
    partial_checkpointing.apply(model, _apply_args(skip))
    _train_with_in_place_updates(
        model,
        lambda: model(
            hidden_states=torch.randn(1, 4, 4),
            encoder_hidden_states=torch.randn(1, 5, 12),
            timestep=torch.tensor([0.4]),
            img_shapes=[[(1, 2, 2)]],
            txt_seq_lens=[5],
        ),
    )


@pytest.mark.parametrize("skip", [0, 4, 8])
def test_zimage_fused_qkv_checkpoint_trains_with_in_place_updates(tmp_path, monkeypatch, skip):
    """ComfyUI's Z-Image files fuse attention.qkv, split into q / k / v on load: they must not share a version counter."""
    from safetensors.torch import save_file

    from musubi_tuner.zimage import zimage_model

    template = _zimage()
    comfy_names = {
        "all_final_layer.2-1.linear": "final_layer.linear",
        "all_final_layer.2-1.adaLN_modulation": "final_layer.adaLN_modulation",
        "all_x_embedder.2-1.bias": "x_embedder.bias",
        "all_x_embedder.2-1.weight": "x_embedder.weight",
        ".attention.to_out.0.bias": ".attention.out.bias",
        ".attention.norm_k.weight": ".attention.k_norm.weight",
        ".attention.norm_q.weight": ".attention.q_norm.weight",
        ".attention.to_out.0.weight": ".attention.out.weight",
    }
    state = template.state_dict()
    comfy = {}
    for key, value in state.items():
        if ".attention.to_k." in key or ".attention.to_v." in key:
            continue
        if ".attention.to_q." in key:
            parts = [state[key.replace("to_q", name)] for name in ("to_q", "to_k", "to_v")]
            comfy[key.replace("to_q", "qkv")] = torch.cat(parts)
            continue
        for musubi_name, comfy_name in comfy_names.items():
            key = key.replace(musubi_name, comfy_name)
        comfy[key] = value.contiguous()
    path = tmp_path / "zimage_comfy.safetensors"
    save_file(comfy, str(path))

    def tiny_model(attn_mode, split_attn, dtype, use_16bit_for_attention=False):
        with torch.device("meta"):
            return _zimage("meta")

    monkeypatch.setattr(zimage_model, "create_model", tiny_model)
    model = zimage_model.load_zimage_model("cpu", str(path), "torch", False, "cpu", torch.float32)
    attention = model.layers[0].attention
    _assert_split_parts_are_own_tensors([attention.to_q.weight, attention.to_k.weight, attention.to_v.weight])
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, state[name], msg=name)

    model.train().requires_grad_(True)
    model.enable_gradient_checkpointing()
    partial_checkpointing.apply(model, _apply_args(skip))
    _train_with_in_place_updates(
        model, lambda: model(torch.randn(1, 4, 1, 4, 4), torch.tensor([0.3]), torch.randn(1, 6, 24), None)
    )


# ------------------------------------------------------------------------------------------------- shared integration


def test_apply_refuses_block_swap_and_an_unsupported_count():
    model = _ernie()
    model.enable_gradient_checkpointing()
    with pytest.raises(ValueError, match="blocks_to_swap"):
        partial_checkpointing.apply(model, _apply_args(2, blocks_to_swap=2))
    with pytest.raises(ValueError, match="ERNIE-Image"):
        partial_checkpointing.apply(model, _apply_args(5))


@pytest.mark.parametrize("script", ["qwen_image_train.py", "qwen_image_21_train.py", "zimage_train.py", "hidream_o1_train.py"])
def test_full_finetune_scripts_apply_the_skip_after_enabling_checkpointing(script):
    text = (SRC / script).read_text(encoding="utf-8")
    assert re.search(
        r"transformer\.enable_gradient_checkpointing\(args\.gradient_checkpointing_cpu_offload\)\s*\n"
        r"\s*partial_checkpointing\.apply\(transformer, args\)",
        text,
    ), script
    assert "from musubi_tuner.training import partial_checkpointing" in text


# ------------------------------------------------------------------------------------- CUDA: activation CPU offload

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="activation offload moves tensors off a CUDA device")


@cuda
@pytest.mark.parametrize(
    "build, run, skips",
    [
        (_qwen_image, _run_qwen_image, (2, 4)),
        (_qwen_image_21, _run_qwen_image_21, (1, 4)),
        (_zimage, _run_zimage, (2, 5, 7, 8)),
        (_mage_flow, _run_mage_flow, (2, 4)),
    ],
    ids=["qwen_image", "qwen_image_21", "zimage", "mage_flow"],
)
def test_partial_checkpointing_with_activation_offload_on_cuda(monkeypatch, build, run, skips):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = build("cuda")
    reference = run(monkeypatch, model, 0, cpu_offload=False)
    offloaded = run(monkeypatch, model, 0, cpu_offload=True)
    _assert_same(reference, offloaded, "offload vs none")
    for skip in skips:
        _assert_same(reference, run(monkeypatch, model, skip, cpu_offload=True), f"offload skip {skip}")
