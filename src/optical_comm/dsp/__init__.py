"""Receiver DSP shared by every method: filtering, CDC, synchronisation, phase, normalization.

``dsp.chain.common_dsp`` is the common DSP of ``simulate_frame``;
``dsp.chain.recover_symbols`` is its part after dispersion compensation, reused by DBP.
"""
