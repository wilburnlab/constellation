"""NMR domain module: 1D Bruker processing.

Subpackages:
    io          BrukerReader + NMR_FID_TABLE
    processing  digital-filter removal, apodization, zero-fill, FFT,
                phase correction, baseline correction, ppm referencing

The generic 1D-trace mathematics (windows, polynomial phase, baselines,
the calibrant locator) lives in ``constellation.core.signal``; the
``processing`` steps put NMR's units and conventions on it. 2D processing
is not implemented yet. See ``constellation/nmr/CLAUDE.md``.
"""
