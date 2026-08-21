"""
Windowed classifier guidance callback.

Applies the minority-classifier gradient only within [t_start, t_end);
outside the active window, cond_fn is a no-op (returns a zero tensor).
No architectural change to the diffusion sampler is required -- this is
a drop-in replacement for the usual guided-diffusion cond_fn.

Transcribed from the paper's Reproducibility appendix (Listing: "Windowed
cond_fn: applies classifier gradient only within [t_start, t_end)").
"""

import torch
import torch.nn.functional as F


def make_windowed_cond_fn(f_extractor, classifier, y, t_start, t_end, classifier_scale):
    """
    :param f_extractor: the frozen feature-extractor model (e.g. OpenAI's
        256x256_classifier.pt loaded as an EncoderUNetModel), called with
        f_out=True to expose pooled 8x8 features instead of final logits.
    :param classifier: the frozen minority classifier (e.g. mc_lsun.pt).
    :param y: target class tensor (e.g. class 99, the rarest minority bucket).
    :param t_start: window start, raw diffusion timestep (0-1000).
    :param t_end: window end (exclusive), raw diffusion timestep.
    :param classifier_scale: guidance scale s.
    :return: a cond_fn(x, t) callable suitable for guided-diffusion sampling.
    """

    def cond_fn(x, t=None):
        current_t = t[0].item()  # actual denoising timestep
        # Zero gradient outside the active window.
        if not (t_start <= current_t < t_end):
            return torch.zeros_like(x)
        with torch.enable_grad():
            x_in = x.detach().requires_grad_(True)
            latents = f_extractor(x_in, timesteps=t, f_out=True)  # 8x8 pooled features
            logits = classifier(latents, timesteps=t)  # minority classifier
            log_probs = F.log_softmax(logits, dim=-1)
            selected = log_probs[range(log_probs.shape[0]), y.view(-1)]
            # Scale applied only here; the sampler must NOT re-apply classifier_scale.
            return torch.autograd.grad(selected.sum(), x_in)[0] * classifier_scale

    return cond_fn


# For baseline (no-guidance) runs, pass guidance_scale=0 to the sampler
# rather than gating by timestep -- do not use this cond_fn at all for
# the baseline condition.
#
# Window boundaries used in the paper (raw diffusion timesteps, 0-1000):
WINDOWS = {
    "early": (0, 333),
    "mid": (333, 667),
    "late": (667, 1000),
    "full": (0, 1000),
}

# Sliding-window scan (s=3.5 only): constant width 250, step 125.
SLIDING_WINDOWS = {f"slide_{i}": (i * 125, i * 125 + 250) for i in range(7)}
