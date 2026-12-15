"""NMR domain module: 1D Bruker processing.

Subpackages:
    io          BrukerReader + NMR_FID_TABLE
    processing  digital-filter removal, apodization, zero-fill, FFT,
                phase correction, ppm referencing

Baseline correction and the other generic 1D-trace primitives live in
``constellation.core.signal``. 2D processing is not implemented yet.
"""
