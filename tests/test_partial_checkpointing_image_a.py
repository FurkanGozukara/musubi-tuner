"""Partial gradient checkpointing (--gradient_checkpointing_skip_blocks, training/partial_checkpointing.py) on Anima,
MOSS-Image, FIBO 2.0, FLUX.2, FLUX.3 [klein], Krea 2 and Ideogram 4.

Per model on a tiny random fp32 model on the CPU: skipping the last N blocks (in forward order) gives the loss and the
parameter gradients of full checkpointing, the number of checkpoint calls drops by N, ``checkpointed_block_count`` follows
the model's block lists, and a value above it is refused. The CUDA cases (activation CPU offloading, where the last
checkpointed block returns its output on the CPU and the first skipped block must bring it back) run where a GPU exists.
"""

from __future__ import annotations

import types
from dataclasses import dataclass
from typing import Callable, Optional

import pytest
import torch

from musubi_tuner.anima import anima_model
from musubi_tuner.anima.anima_model import Anima, AnimaParams
from musubi_tuner.fibo2 import fibo2_model
from musubi_tuner.fibo2.fibo2_model import Fibo2, Fibo2Params
from musubi_tuner.flux_2 import flux2_models
from musubi_tuner.flux_2.flux2_models import Flux2, Flux2Params
from musubi_tuner.flux_3 import flux3_model
from musubi_tuner.flux_3.flux3_model import Flux3, Flux3Params
from musubi_tuner.ideogram4.ideogram4_model import LLM_TOKEN_INDICATOR, OUTPUT_IMAGE_INDICATOR, Ideogram4Config, Ideogram4Transformer
from musubi_tuner.krea2 import krea2_sampling
from musubi_tuner.krea2.krea2_mmdit import SingleMMDiTConfig, SingleStreamDiT
from musubi_tuner.moss_image import moss_model
from musubi_tuner.moss_image.moss_model import MossImage, MossImageParams
from musubi_tuner.training import partial_checkpointing

CHECKPOINT_MODULES = (anima_model, moss_model, fibo2_model, flux2_models, flux3_model)


def _randomize(model: torch.nn.Module, std: float = 0.15) -> torch.nn.Module:
    with torch.no_grad():  # default inits (zero gates, zero output layers) could hide wiring mistakes
        for name, p in model.named_parameters():
            if p.ndim == 1 and "norm" in name:
                p.normal_(1.0, 0.1)
            else:
                p.normal_(0.0, std if p.ndim == 1 else 1.0 / p.shape[-1] ** 0.5)
    return model


def _gen(seed: int = 1) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# ------------------------------------------------------------------------------------------------------------- models
def _anima(num_blocks: int = 4) -> Anima:
    torch.manual_seed(0)
    params = AnimaParams(
        model_channels=64,
        num_blocks=num_blocks,
        num_heads=2,
        crossattn_emb_channels=32,
        adaln_lora_dim=16,
        adapter_dim=32,
        adapter_layers=2,
        adapter_heads=2,
        adapter_vocab_size=50,
    )
    return _randomize(Anima(params))


def _anima_run(model: Anima, device="cpu"):
    g = _gen()
    x = torch.randn(2, 16, 4, 6, generator=g).to(device)
    ctx = torch.randn(2, 7, 32, generator=g).to(device)
    return model(x, torch.tensor([0.3, 0.8], device=device), ctx)


def _moss() -> MossImage:
    torch.manual_seed(0)
    return _randomize(MossImage(MossImageParams(dim=64, ffn_dim=96, num_heads=2, num_layers=4, text_dim=48, freq_dim=16, latent_channels=8)))


def _moss_run(model: MossImage, device="cpu"):
    g = _gen()
    x = torch.randn(2, 8, 3, 4, generator=g).to(device)
    ctx = torch.randn(2, 7, 48, generator=g).to(device)
    mask = torch.ones(2, 7, dtype=torch.bool, device=device)
    mask[1, 4:] = False  # a padded batch
    return model(x, torch.tensor([300.0, 900.0], device=device), ctx, mask)


FIBO_TINY = dict(dim=256, n_heads=2, n_layers=6, injection_layers=(1, 3, 5), cap_feat_dim=16, ffn_dim=64)


def _fibo2() -> Fibo2:
    torch.manual_seed(0)
    return _randomize(Fibo2(Fibo2Params(**FIBO_TINY)))


def _fibo2_run(model: Fibo2, device="cpu"):
    g = _gen()
    x = torch.randn(2, 128, 2, 3, generator=g).to(device)
    ctx = torch.randn(2, 5, (1 + len(FIBO_TINY["injection_layers"])) * FIBO_TINY["cap_feat_dim"], generator=g).to(device)
    refs = [torch.randn(2, 128, 2, 2, generator=g).to(device)]
    return model(x, torch.tensor([300.0, 900.0], device=device), ctx, None, refs)


def _flux2() -> Flux2:
    torch.manual_seed(0)
    params = Flux2Params(
        in_channels=8, context_in_dim=16, hidden_size=64, num_heads=2, depth=2, depth_single_blocks=3, axes_dim=[8, 8, 8, 8]
    )
    return _randomize(Flux2(params, attn_mode="torch"))


def _flux2_run(model: Flux2, device="cpu"):
    g = _gen()
    x = torch.randn(2, 6, 8, generator=g).to(device)
    ctx = torch.randn(2, 5, 16, generator=g).to(device)
    x_ids = flux3_model.image_ids(2, 2, 3, 0, device)
    ctx_ids = flux3_model.text_ids(2, 5, device)
    t = torch.tensor([0.3, 0.8], device=device)
    return model(x, x_ids, t, ctx, ctx_ids, torch.tensor([4.0, 4.0], device=device))


def _flux3() -> Flux3:
    torch.manual_seed(0)
    params = Flux3Params(
        in_channels=8, context_in_dim=16, hidden_size=64, num_heads=2, depth=2, depth_single_blocks=3, axes_dim=[8, 8, 8, 8]
    )
    return _randomize(Flux3(params))


def _flux3_run(model: Flux3, device="cpu", references: bool = True):
    g = _gen()
    ctx = torch.randn(2, 5, 16, generator=g).to(device)
    image = torch.randn(2, 6, 8, generator=g).to(device)
    ids = flux3_model.image_ids(2, 2, 3, 0, device)
    t = torch.tensor([0.3, 0.8], device=device)
    if not references:
        return model(ctx, image, ids, t)
    ref = torch.randn(2, 4, 8, generator=g).to(device)
    return model(ctx, image, ids, t, image_cond=ref, image_cond_ids=flux3_model.image_ids(2, 2, 2, -1, device))


def _krea2() -> SingleStreamDiT:
    torch.manual_seed(0)
    config = SingleMMDiTConfig(
        features=32, tdim=32, txtdim=32, heads=2, multiplier=1, layers=4, patch=2, channels=4, txtlayers=1, txtheads=2, txtkvheads=2
    )
    return _randomize(SingleStreamDiT(config, attn_mode="torch"))


def _krea2_run(model: SingleStreamDiT, device="cpu"):
    g = _gen()
    noise = torch.randn(2, 4, 4, 6, generator=g).to(device)
    context = torch.randn(2, 3, 1, 32, generator=g).to(device)
    txtmask = torch.ones(2, 3, dtype=torch.bool, device=device)
    txtmask[1, 2:] = False
    img, pos, mask = krea2_sampling.prepare(noise, 3, 2, txtmask)
    return model(img=img, context=context, t=torch.tensor([0.3, 0.8], device=device), pos=pos, mask=mask)


def _ideogram4() -> Ideogram4Transformer:
    torch.manual_seed(0)
    config = Ideogram4Config(
        emb_dim=32, num_layers=4, num_heads=4, intermediate_size=64, adanln_dim=16, in_channels=4, llm_features_dim=8, mrope_section=(2, 1, 1)
    )
    return _randomize(Ideogram4Transformer(config, attn_mode="torch"))


def _ideogram4_run(model: Ideogram4Transformer, device="cpu"):
    g = _gen()
    indicator = torch.tensor([[OUTPUT_IMAGE_INDICATOR] * 4 + [LLM_TOKEN_INDICATOR] * 3], device=device).expand(2, -1)
    return model(
        llm_features=torch.randn(2, 7, 8, generator=g).to(device),
        x=torch.randn(2, 7, 4, generator=g).to(device),
        t=torch.tensor([0.3, 0.8], device=device),
        position_ids=torch.arange(7, device=device).view(1, 7, 1).expand(2, -1, 3),
        attention_mask=torch.tensor([[1, 1, 1], [1, 1, 0]], device=device, dtype=torch.bool),
        indicator=indicator,
    )


@dataclass
class Case:
    build: Callable[[], torch.nn.Module]
    run: Callable[..., torch.Tensor]
    total: int  # checkpointed blocks in forward order


CASES = {
    "anima": Case(_anima, _anima_run, 4),
    "moss_image": Case(_moss, _moss_run, 2 + 4),  # text refiner + joint blocks
    "fibo2": Case(_fibo2, _fibo2_run, 2 + 2 + 6),  # noise refiner + Perceiver + main blocks
    "flux2": Case(_flux2, _flux2_run, 2 + 3),  # double + single stream
    "flux3": Case(_flux3, _flux3_run, 2 * 3 + 3),  # (image, reference, text) per depth + joint blocks
    "krea2": Case(_krea2, _krea2_run, 4),
    "ideogram4": Case(_ideogram4, _ideogram4_run, 4),
}


# ------------------------------------------------------------------------------------------------------------ helpers
class CheckpointCounter:
    """Counts torch.utils.checkpoint.checkpoint calls, whether a model imported the function or calls it through the
    module (Krea 2, Ideogram 4)."""

    def __init__(self, monkeypatch):
        self.calls = 0
        real = torch.utils.checkpoint.checkpoint

        def counting(fn, *args, **kwargs):
            self.calls += 1
            return real(fn, *args, **kwargs)

        monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", counting)
        for module in CHECKPOINT_MODULES:
            monkeypatch.setattr(module, "checkpoint", counting)


def _step(model: torch.nn.Module, run, device="cpu", **kwargs) -> tuple[float, dict]:
    model.zero_grad(set_to_none=True)
    out = run(model, device, **kwargs) if kwargs else run(model, device)
    loss = out.float().square().mean()
    loss.backward()
    grads = {name: p.grad.detach().cpu().clone() for name, p in model.named_parameters() if p.grad is not None}
    return loss.item(), grads


def _assert_same(reference: tuple[float, dict], other: tuple[float, dict], label: str):
    ref_loss, ref_grads = reference
    loss, grads = other
    assert loss == pytest.approx(ref_loss, rel=1e-6, abs=1e-7), label
    assert grads.keys() == ref_grads.keys(), label
    for name in ref_grads:
        torch.testing.assert_close(grads[name], ref_grads[name], rtol=1e-5, atol=1e-6, msg=f"{label}: {name}")


def _skip_values(total: int) -> list[int]:
    return sorted({0, 1, total // 2, total - 1, total})


# -------------------------------------------------------------------------------------------------------------- tests
@pytest.mark.parametrize("name", list(CASES))
def test_skipped_blocks_give_the_full_checkpointing_gradients_with_fewer_checkpoints(name, monkeypatch):
    case = CASES[name]
    counter = CheckpointCounter(monkeypatch)
    model = case.build().train()
    model.enable_gradient_checkpointing()
    assert model.checkpointed_block_count == case.total

    model.set_gradient_checkpointing_skip_blocks(0)
    counter.calls = 0
    reference = _step(model, case.run)
    full_calls = counter.calls
    assert full_calls >= case.total

    for skip in _skip_values(case.total)[1:]:
        model.set_gradient_checkpointing_skip_blocks(skip)
        counter.calls = 0
        result = _step(model, case.run)
        assert counter.calls == full_calls - skip, (name, skip)
        _assert_same(reference, result, f"{name} skip {skip}")

    # plain training without checkpointing: the same gradients (the reference itself is right)
    model.disable_gradient_checkpointing()
    counter.calls = 0
    plain = _step(model, case.run)
    _assert_same(reference, plain, f"{name} without checkpointing")


@pytest.mark.parametrize("name", list(CASES))
def test_the_skip_survives_enabling_checkpointing_again_and_zero_restores_every_block(name, monkeypatch):
    case = CASES[name]
    counter = CheckpointCounter(monkeypatch)
    model = case.build().train()
    model.enable_gradient_checkpointing()
    _step(model, case.run)
    full_calls = counter.calls

    skip = case.total // 2
    model.set_gradient_checkpointing_skip_blocks(skip)
    model.enable_gradient_checkpointing()  # a trainer that enables it again keeps the setting
    counter.calls = 0
    _step(model, case.run)
    assert counter.calls == full_calls - skip

    model.set_gradient_checkpointing_skip_blocks(0)
    counter.calls = 0
    _step(model, case.run)
    assert counter.calls == full_calls


@pytest.mark.parametrize("name", list(CASES))
def test_values_outside_the_block_count_are_refused(name):
    case = CASES[name]
    model = case.build()
    model.set_gradient_checkpointing_skip_blocks(case.total)
    with pytest.raises(ValueError, match=f"0 to {case.total}"):
        model.set_gradient_checkpointing_skip_blocks(case.total + 1)
    with pytest.raises(ValueError):
        model.set_gradient_checkpointing_skip_blocks(-1)


@pytest.mark.parametrize("name", list(CASES))
def test_the_shared_apply_sets_the_models_skip(name, monkeypatch):
    case = CASES[name]
    counter = CheckpointCounter(monkeypatch)
    model = case.build().train()
    model.enable_gradient_checkpointing()
    _step(model, case.run)
    full_calls = counter.calls

    args = types.SimpleNamespace(gradient_checkpointing=True, gradient_checkpointing_skip_blocks=case.total, blocks_to_swap=0)
    assert partial_checkpointing.apply(model, args) == case.total
    counter.calls = 0
    _step(model, case.run)
    assert counter.calls == full_calls - case.total

    args.gradient_checkpointing_skip_blocks = case.total + 1
    with pytest.raises(ValueError):
        partial_checkpointing.apply(model, args)
    args.gradient_checkpointing_skip_blocks, args.blocks_to_swap = 1, 2
    with pytest.raises(ValueError, match="blocks_to_swap"):
        partial_checkpointing.apply(model, args)


def test_anima_counts_the_blocks_it_was_built_with():
    """Anima-2.9B has 40 blocks, Anima-Preview 28: the bound follows the loaded model, never a constant."""
    for num_blocks in (3, 5):
        model = _anima(num_blocks)
        assert model.checkpointed_block_count == num_blocks
        model.set_gradient_checkpointing_skip_blocks(num_blocks)
        with pytest.raises(ValueError):
            model.set_gradient_checkpointing_skip_blocks(num_blocks + 1)


def test_skips_run_backwards_through_the_forward_order():
    """Several block lists: the skipped blocks are the last ones the forward runs."""
    flux2 = _flux2()
    flux2.set_gradient_checkpointing_skip_blocks(4)  # 3 single + the last double block
    assert [b.checkpoint_skipped for b in flux2.double_blocks] == [False, True]
    assert all(b.checkpoint_skipped for b in flux2.single_blocks)

    moss = _moss()
    moss.set_gradient_checkpointing_skip_blocks(4)  # joint blocks only, the text refiner stays checkpointed
    assert all(b.checkpoint_skipped for b in moss.layers)
    assert not any(b.checkpoint_skipped for b in moss.text_embedder.blocks)
    moss.set_gradient_checkpointing_skip_blocks(5)
    assert [b.checkpoint_skipped for b in moss.text_embedder.blocks] == [False, True]

    fibo = _fibo2()
    fibo.set_gradient_checkpointing_skip_blocks(7)  # 6 main blocks + the Perceiver's last layer
    assert all(b.checkpoint_skipped for b in fibo.layers)
    assert [b.checkpoint_skipped for b in fibo.perceiver.layers] == [False, True]
    assert not any(b.checkpoint_skipped for b in fibo.noise_refiner)

    flux3 = _flux3()
    flux3.set_gradient_checkpointing_skip_blocks(5)  # 3 joint blocks + depth 1's reference and text blocks
    assert all(b.checkpoint_skipped for b in flux3.single_blocks)
    assert flux3.txt_mode_blocks[1].checkpoint_skipped and flux3.content_mode_blocks["image_cond"][1].checkpoint_skipped
    assert not flux3.content_mode_blocks["image"][1].checkpoint_skipped
    assert not flux3.txt_mode_blocks[0].checkpoint_skipped


def test_flux3_text_to_image_skips_reference_blocks_without_running_them(monkeypatch):
    """A text-to-image run never runs the reference stream: skipping one of its blocks leaves the checkpoint count."""
    counter = CheckpointCounter(monkeypatch)
    model = _flux3().train()
    model.enable_gradient_checkpointing()
    reference = _step(model, _flux3_run, references=False)
    full_calls = counter.calls
    for skip, dropped in ((3, 3), (4, 4), (5, 4), (9, 7)):  # 5 and 9 include reference blocks (not run)
        model.set_gradient_checkpointing_skip_blocks(skip)
        counter.calls = 0
        result = _step(model, _flux3_run, references=False)
        assert counter.calls == full_calls - dropped, skip
        _assert_same(reference, result, f"flux3 t2i skip {skip}")


def test_a_compiled_block_gets_the_flag_on_its_original_module():
    """compile_transformer replaces blocks with torch.compile wrappers after the skip is set; a setter that runs on
    wrapped blocks marks the module whose forward reads the flag."""
    model = _anima(3)
    model.blocks[2] = torch.compile(model.blocks[2], backend="eager")
    model.set_gradient_checkpointing_skip_blocks(1)
    assert model.blocks[2]._orig_mod.checkpoint_skipped
    assert not model.blocks[1].checkpoint_skipped


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device"))]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", list(CASES))
def test_activation_cpu_offloading_with_skipped_blocks(name, device):
    """With --gradient_checkpointing_cpu_offload every checkpointed block returns its output on the CPU; the first skipped
    block brings it back to the GPU and the gradients stay those of plain checkpointing."""
    case = CASES[name]
    model = case.build().to(device).train()
    model.enable_gradient_checkpointing()
    reference = _step(model, case.run, device)
    for skip in sorted({1, case.total // 2, case.total - 1}):
        model.enable_gradient_checkpointing(True)
        model.set_gradient_checkpointing_skip_blocks(skip)
        model.zero_grad(set_to_none=True)
        out = case.run(model, device)
        assert out.device.type == device
        result = _step(model, case.run, device)
        _assert_same(reference, result, f"{name} offload skip {skip}")
