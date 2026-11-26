"""Timestep sampling density and loss weighting utilities (SD3-style)."""

import logging
import math

import torch


logger = logging.getLogger(__name__)


def compute_ideogram4_shift_timestep(
    uniform_samples: torch.Tensor,
    token_grid_height: int,
    token_grid_width: int,
    *,
    image_patch_size: int = 16,
    base_mean: float = 0.0,
    std: float = 1.5,
) -> torch.Tensor:
    """Map uniform samples to Ideogram 4's resolution-aware logit-normal t."""
    eps = 1e-7
    u = torch.clamp(uniform_samples.to(torch.float64), eps, 1.0 - eps)
    image_pixels = token_grid_height * image_patch_size * token_grid_width * image_patch_size
    mean = base_mean + 0.5 * math.log(image_pixels / (512 * 512))
    z = torch.special.ndtri(u)
    # musubi convention: t=1 is pure noise, t=0 is clean. Higher resolution -> larger
    # ``mean`` -> ``t`` skewed toward 1 (more noise). The trainer feeds the model
    # ``model_t = 1 - t``, so this reproduces the inference schedule's
    # ``model_t = 1 - sigmoid(mean + std * z)`` instead of mirroring it.
    t = torch.special.expit(mean + std * z)
    t_min = 1.0 / (1 + math.exp(0.5 * 18.0))
    t_max = 1.0 / (1 + math.exp(0.5 * -15.0))
    return t.clamp(1.0 - t_max, 1.0 - t_min).to(dtype=uniform_samples.dtype)


def compute_density_for_timestep_sampling(
    weighting_scheme: str, batch_size: int, logit_mean: float = None, logit_std: float = None, mode_scale: float = None
):
    """Compute the density for sampling the timesteps when doing SD3 training.

    Courtesy: This was contributed by Rafie Walker in https://github.com/huggingface/diffusers/pull/8528.

    SD3 paper reference: https://arxiv.org/abs/2403.03206v1.
    """
    if weighting_scheme == "logit_normal":
        # See 3.1 in the SD3 paper ($rf/lognorm(0.00,1.00)$).
        u = torch.normal(mean=logit_mean, std=logit_std, size=(batch_size,), device="cpu")
        u = torch.nn.functional.sigmoid(u)
    elif weighting_scheme == "mode":
        u = torch.rand(size=(batch_size,), device="cpu")
        u = 1 - u - mode_scale * (torch.cos(math.pi * u / 2) ** 2 - 1 + u)
    else:
        u = torch.rand(size=(batch_size,), device="cpu")
    return u


def sample_truncated_logit_normal_indices(
    batch_size: int,
    num_timesteps: int,
    logit_mean: float,
    logit_std: float,
    cutoff: float,
    uniform_ratio: float,
) -> torch.Tensor:
    """Indices on the descending timestep grid (index 0 = sigma 1) of the MOSS-Image pre-training schedule (kohya
    sd-scripts 188c03c; the technical report's eq. 4): ``S = sigmoid(-Z)``, ``Z ~ N(logit_mean, logit_std)`` (a negative
    mean biases towards more noise), truncated to ``S <= cutoff`` by inverse-CDF sampling, rescaled by ``1 / cutoff`` to
    (0, 1] and snapped to the grid point whose cell holds it (``sigma = ceil(S * T) / T``); with probability
    ``uniform_ratio`` the grid point is drawn uniformly instead. The pre-training used mean -1.09, std 0.95, cutoff 0.95,
    ratio 0.01 on the unshifted grid (shift 1). Returns a CPU LongTensor."""
    if not (0.0 < cutoff <= 1.0):
        raise ValueError(f"--timestep_cutoff must be in (0, 1], got {cutoff}")
    if not (0.0 <= uniform_ratio <= 1.0):
        raise ValueError(f"--timestep_uniform_ratio must be in [0, 1], got {uniform_ratio}")
    mean = torch.full((batch_size,), float(logit_mean), dtype=torch.float64)
    std = float(logit_std)
    # S <= cutoff  <=>  Z >= -logit(cutoff): draw the CDF value uniformly in [P(Z < z_lo), 1) and invert
    if cutoff < 1.0:
        z_lo = -math.log(cutoff / (1.0 - cutoff))
        p_lo = torch.special.ndtr((z_lo - mean) / std)
    else:
        p_lo = torch.zeros_like(mean)
    p = p_lo + torch.rand(batch_size, dtype=torch.float64) * (1.0 - p_lo)
    z = mean + std * torch.special.ndtri(p.clamp(max=1.0 - 1e-12))
    s = torch.sigmoid(-z) / cutoff  # (0, 1]
    indices = (num_timesteps - torch.ceil(s * num_timesteps).long()).clamp(0, num_timesteps - 1)
    if uniform_ratio > 0.0:
        use_uniform = torch.rand(batch_size) < uniform_ratio
        indices = torch.where(use_uniform, torch.randint(0, num_timesteps, (batch_size,)), indices)
    return indices


def truncated_logit_normal_indices(args, batch_size: int, num_timesteps: int) -> torch.Tensor:
    """``--timestep_sampling truncated_logit_normal`` with the run's --logit_mean / --logit_std / --timestep_cutoff /
    --timestep_uniform_ratio (kohya's defaults for the last two)."""
    return sample_truncated_logit_normal_indices(
        batch_size,
        num_timesteps,
        float(getattr(args, "logit_mean", 0.0) if getattr(args, "logit_mean", None) is not None else 0.0),
        float(getattr(args, "logit_std", 1.0) if getattr(args, "logit_std", None) is not None else 1.0),
        float(getattr(args, "timestep_cutoff", 0.95) if getattr(args, "timestep_cutoff", None) is not None else 0.95),
        float(getattr(args, "timestep_uniform_ratio", 0.01) if getattr(args, "timestep_uniform_ratio", None) is not None else 0.01),
    )


def sigma_mode_indices(u: torch.Tensor, t_min, t_max, schedule_timesteps: torch.Tensor) -> torch.Tensor:
    """``--timestep_sampling sigma``: indices into the scheduler's training table for timesteps in ``[t_min, t_max)``.

    ``u`` in [0, 1) is the noise level (SD3 convention: a larger ``u``, or a positive ``--logit_mean``, means more noise).
    The training scheduler is built reversed (``linspace(1, 0)``): index ``i`` holds timestep ``1000 - i``. Using the
    min / max timestep as indices selected the mirrored range (875..1000 trained 1..125) and flipped ``--logit_mean``
    (kohya-ss/musubi-tuner #1167 / #1168)."""
    num = int(schedule_timesteps.shape[0])
    t = u * (t_max - t_min) + t_min
    if num > 1 and float(schedule_timesteps[0]) > float(schedule_timesteps[-1]):
        return (num - t).long().clamp(0, num - 1)
    return t.long().clamp(0, num - 1)


def get_sigmas(noise_scheduler, timesteps, device, n_dim=4, dtype=torch.float32):
    sigmas = noise_scheduler.sigmas.to(device=device, dtype=dtype)
    schedule_timesteps = noise_scheduler.timesteps.to(device)
    timesteps = timesteps.to(device)

    # if sum([(schedule_timesteps == t) for t in timesteps]) < len(timesteps):
    if any([(schedule_timesteps == t).sum() == 0 for t in timesteps]):
        # raise ValueError("Some timesteps are not in the schedule / 一部のtimestepsがスケジュールに含まれていません")
        # round to nearest timestep
        logger.warning("Some timesteps are not in the schedule / 一部のtimestepsがスケジュールに含まれていません")
        step_indices = [torch.argmin(torch.abs(schedule_timesteps - t)).item() for t in timesteps]
    else:
        step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]

    sigma = sigmas[step_indices].flatten()
    while len(sigma.shape) < n_dim:
        sigma = sigma.unsqueeze(-1)
    return sigma


def compute_loss_weighting_for_sd3(weighting_scheme: str, noise_scheduler, timesteps, device, dtype):
    """Computes loss weighting scheme for SD3 training.

    Courtesy: This was contributed by Rafie Walker in https://github.com/huggingface/diffusers/pull/8528.

    SD3 paper reference: https://arxiv.org/abs/2403.03206v1.
    """
    if weighting_scheme == "sigma_sqrt" or weighting_scheme == "cosmap":
        sigmas = get_sigmas(noise_scheduler, timesteps, device, n_dim=5, dtype=dtype)
        if weighting_scheme == "sigma_sqrt":
            weighting = (sigmas**-2.0).float()
        else:
            bot = 1 - 2 * sigmas + 2 * sigmas**2
            weighting = 2 / (math.pi * bot)
    else:
        weighting = None  # torch.ones_like(sigmas)
    return weighting
