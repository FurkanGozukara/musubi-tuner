"""--timestep_sampling sigma: min / max timestep and --logit_mean act the right way round (kohya-ss/musubi-tuner #1167).

The training scheduler table is reversed (index i holds timestep 1000 - i). Until 2026-11-26 the range was used as indices,
so --min_timestep 875 --max_timestep 1000 trained timesteps 1..125 and a positive --logit_mean biased towards low noise.
"""

import argparse

import pytest
import torch

from musubi_tuner.modules.scheduling_flow_match_discrete import FlowMatchDiscreteScheduler
from musubi_tuner.training import timestep_sampling
from musubi_tuner.training.timesteps import sigma_mode_indices
from musubi_tuner.training.trainer_base import NetworkTrainer as BaseNetworkTrainer


def _args(**overrides):
    values = dict(
        timestep_sampling="sigma",
        weighting_scheme="none",
        logit_mean=0.0,
        logit_std=1.0,
        mode_scale=1.29,
        min_timestep=None,
        max_timestep=None,
        discrete_flow_shift=5.0,
        sigmoid_scale=1.0,
        num_timestep_buckets=None,
        preserve_distribution_shape=False,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def _sample(fn, args, n=20000, ndim=4):
    torch.manual_seed(0)
    scheduler = FlowMatchDiscreteScheduler(shift=args.discrete_flow_shift, reverse=True, solver="euler")
    shape = (n, 1, 2, 2) if ndim == 4 else (n, 1, 1, 2, 2)
    latents = torch.zeros(shape)
    noise = torch.ones(shape)
    noisy, timesteps = fn(None, args, noise, latents, None, scheduler, torch.device("cpu"), torch.float32)
    return noisy, timesteps


IMPLEMENTATIONS = [
    pytest.param(timestep_sampling.get_noisy_model_input_and_timesteps, id="extended_loop"),
    pytest.param(BaseNetworkTrainer.get_noisy_model_input_and_timesteps, id="trainer_base"),
]


@pytest.mark.parametrize("fn", IMPLEMENTATIONS)
@pytest.mark.parametrize("t_min,t_max", [(875, 1000), (0, 500), (0, 1000), (200, 300)])
def test_range_is_the_requested_one(fn, t_min, t_max):
    _, timesteps = _sample(fn, _args(min_timestep=t_min, max_timestep=t_max))
    assert float(timesteps.min()) >= max(t_min, 1) - 1e-4
    assert float(timesteps.max()) <= t_max + 1e-4
    # the samples cover the range, not a corner of it
    assert float(timesteps.min()) <= t_min + 0.02 * (t_max - t_min) + 1
    assert float(timesteps.max()) >= t_max - 0.02 * (t_max - t_min) - 1


@pytest.mark.parametrize("fn", IMPLEMENTATIONS)
def test_noisy_input_matches_the_timestep(fn):
    noisy, timesteps = _sample(fn, _args(min_timestep=875, max_timestep=1000), n=2000)
    # latents 0, noise 1: the noisy input is sigma itself, and sigma = timestep / 1000 in the unshifted table
    sigma = noisy.flatten(1)[:, 0]
    assert torch.allclose(sigma, timesteps.float() / 1000.0, atol=1e-5)
    assert float(sigma.min()) >= 0.874


@pytest.mark.parametrize("fn", IMPLEMENTATIONS)
def test_positive_logit_mean_means_more_noise(fn):
    _, timesteps = _sample(fn, _args(weighting_scheme="logit_normal", logit_mean=1.0, logit_std=0.6), n=50000)
    mean_sigma = float((timesteps.float() / 1000.0).mean())
    # E[sigmoid(N(1, 0.6))] is about 0.716; the mirrored version gave 0.284
    assert 0.70 < mean_sigma < 0.73


@pytest.mark.parametrize("fn", IMPLEMENTATIONS)
def test_full_range_is_unchanged_in_distribution(fn):
    _, timesteps = _sample(fn, _args(), n=50000, ndim=5)
    assert float(timesteps.min()) >= 1.0 and float(timesteps.max()) <= 1000.0
    assert abs(float(timesteps.float().mean()) - 500.5) < 6.0


def test_helper_on_an_ascending_table_keeps_direct_indexing():
    table = torch.arange(1000, dtype=torch.float32)
    u = torch.tensor([0.0, 0.5, 0.999])
    assert sigma_mode_indices(u, 100, 200, table).tolist() == [100, 150, 199]


def test_helper_on_the_reversed_table():
    table = FlowMatchDiscreteScheduler(shift=1.0, reverse=True, solver="euler").timesteps
    u = torch.tensor([0.0, 0.5, 0.9999])
    picked = table[sigma_mode_indices(u, 875, 1000, table)]
    assert picked.tolist()[0] == pytest.approx(875.0, abs=1.0)
    assert 875.0 <= picked.tolist()[1] <= 1000.0
    assert picked.tolist()[2] == pytest.approx(1000.0, abs=1.0)
