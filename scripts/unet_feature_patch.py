"""
Patch for the OpenAI guided-diffusion EncoderUNetModel (used here as the
frozen feature extractor, 256x256_classifier.pt) to expose the pooled
8x8 intermediate feature map that the minority classifier (mc_lsun.pt)
expects as input.

Transcribed from the paper's Reproducibility appendix (Listing:
"unet.py patch: expose intermediate pooled features during sampling").

Usage: monkey-patch this onto your EncoderUNetModel instance's forward
method, or subclass and override `forward` with this body.
"""


def forward(self, x, timesteps, f_out=False):
    # ... (unchanged original body up to feature-map extraction: embed
    #      timesteps, run the input blocks, pool to 8x8) ...
    # h is the pooled 8x8 feature map at this point in the original forward.
    if f_out:
        return h
    return self.out(h)  # original logic: project pooled features to logits
