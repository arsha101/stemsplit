"""Classical (non-AI) separation building blocks.

Each function returns a *soft mask*: an array of values between 0 and 1, one per
time-frequency bin, saying how much of that bin belongs to a source.
"""

from stemsplit.dsp.bands import bandpass_mask, lowpass_mask
from stemsplit.dsp.hpss import hpss_masks, transient_mask
from stemsplit.dsp.masks import softmask
from stemsplit.dsp.repet import repet_sim_mask
from stemsplit.dsp.stereo import centre_mask

__all__ = [
    "bandpass_mask",
    "centre_mask",
    "hpss_masks",
    "lowpass_mask",
    "repet_sim_mask",
    "softmask",
    "transient_mask",
]
