"""Shared pieces of partial gradient checkpointing (training/partial_checkpointing.py)."""

import argparse

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from musubi_tuner.training import partial_checkpointing as pc


class _Block(nn.Module):
    """Two Linears whose weights are views of one fused tensor, as a loader that chunks ``gate_up`` makes them."""

    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(4, 4, bias=False)
        self.up = nn.Linear(4, 4, bias=False)
        gate, up = torch.randn(8, 4).chunk(2)
        self.load_state_dict({"gate.weight": gate, "up.weight": up}, assign=True)  # as the loaders do

    def forward(self, x):
        return self.up(torch.relu(self.gate(x)))


class _Model(nn.Module):
    def __init__(self, blocks=2):
        super().__init__()
        self.blocks = nn.ModuleList(_Block() for _ in range(blocks))
        self.skip = 0

    @property
    def checkpointed_block_count(self):
        return len(self.blocks)

    def set_gradient_checkpointing_skip_blocks(self, n):
        self.skip = pc.validate_skip(n, len(self.blocks), "toy")

    def forward(self, x):
        for index, block in enumerate(self.blocks):
            if pc.block_is_checkpointed(index, len(self.blocks), self.skip):
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return x


def _fused_updates(model):
    """Per-parameter in-place updates during the backward pass (fused Adafactor / Automagic style)."""
    def step(parameter):
        with torch.no_grad():
            parameter.add_(parameter.grad, alpha=-0.01)
        parameter.grad = None

    for parameter in model.parameters():
        parameter.register_post_accumulate_grad_hook(step)


def _args(skip, **extra):
    return argparse.Namespace(gradient_checkpointing=True, gradient_checkpointing_skip_blocks=skip, blocks_to_swap=0, **extra)


def test_views_of_a_fused_weight_break_the_fused_backward_of_a_skipped_block():
    torch.manual_seed(0)
    model = _Model()
    model.set_gradient_checkpointing_skip_blocks(2)
    _fused_updates(model)
    with pytest.raises(RuntimeError, match="inplace operation"):
        model(torch.randn(3, 4)).square().mean().backward()


def test_separating_the_views_fixes_it_and_keeps_the_values():
    torch.manual_seed(0)
    model = _Model()
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    model.set_gradient_checkpointing_skip_blocks(2)
    model.blocks[0].tied = model.blocks[0].gate  # a module that holds the same Parameter twice stays tied
    assert pc.separate_shared_parameters(model, device_types=("cpu",)) == 4
    assert model.blocks[0].tied.weight is model.blocks[0].gate.weight
    for name, p in model.named_parameters():
        assert torch.equal(p, before[name]) and p.requires_grad
        assert p.untyped_storage().nbytes() == p.numel() * p.element_size()
    _fused_updates(model)
    model(torch.randn(3, 4)).square().mean().backward()
    assert pc.separate_shared_parameters(model, device_types=("cpu",)) == 0


def test_apply_separates_only_device_parameters_it_is_told_about():
    model = _Model()
    # CPU parameters are left alone by default (CPU weights may be memory-mapped; moving to the GPU separates them anyway)
    assert pc.apply(model, _args(1)) == 1
    assert model.skip == 1
    assert model.blocks[0].gate.weight.untyped_storage().nbytes() == 2 * model.blocks[0].gate.weight.numel() * 4


def test_apply_refuses_block_swap_and_unknown_models():
    with pytest.raises(ValueError, match="blocks_to_swap"):
        pc.apply(_Model(), argparse.Namespace(gradient_checkpointing=True, gradient_checkpointing_skip_blocks=1, blocks_to_swap=4))
    with pytest.raises(ValueError, match="not supported"):
        pc.apply(nn.Linear(2, 2), _args(1))
    with pytest.raises(ValueError, match="0 to 2"):
        pc.apply(_Model(), _args(3))


def test_apply_without_checkpointing_or_skip_does_nothing():
    model = _Model()
    assert pc.apply(model, argparse.Namespace(gradient_checkpointing=False, gradient_checkpointing_skip_blocks=2, blocks_to_swap=0)) == 0
    assert model.skip == 0
    assert pc.apply(model, _args(0)) == 0


@pytest.mark.parametrize("value", [-1, 1.5, "x"])
def test_bad_values_are_refused(value):
    with pytest.raises(ValueError):
        pc.requested_skip_blocks(argparse.Namespace(gradient_checkpointing_skip_blocks=value))


def test_the_option_parses_as_an_int():
    parser = argparse.ArgumentParser()
    pc.add_args(parser)
    pc.add_args(parser)  # idempotent
    assert parser.parse_args(["--gradient_checkpointing_skip_blocks", "7"]).gradient_checkpointing_skip_blocks == 7
    assert parser.parse_args([]).gradient_checkpointing_skip_blocks == 0


def test_frozen_views_are_left_alone():
    model = _Model()
    model.requires_grad_(False)  # LoRA training: the base weights never change in place
    weight = model.blocks[0].gate.weight
    assert pc.separate_shared_parameters(model, device_types=("cpu",)) == 0
    assert model.blocks[0].gate.weight is weight
