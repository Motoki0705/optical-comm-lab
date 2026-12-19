"""Forward fiber-propagation surrogates on the common testbed.

Learned and physics-based models that replace the span-by-span split-step
Fourier propagation (SSFM) of the reference link, their fixed teacher data,
evaluation against the precise SSFM and complexity accounting. The contract and
the study ledger are in ``docs/forward/``. The transmitter, amplifiers, ASE,
receiver and DSP are the shared ones of ``optical_comm.simulation`` / ``dsp``.
"""
