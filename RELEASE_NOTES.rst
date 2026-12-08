turb2d 1.0
==========

This source distribution includes the previously tested 1.0 solver and the
following additions:

* All four fixed-gradient boundaries supply CIP with consistent normal slopes
  for both velocity components, flow thickness, grain-specific suspended
  solid volume, and TKE content (Kh). Tangential slopes of normal velocity
  are reset on flat zero-inflow segments.
* Where boundary velocity, flow thickness, suspended solid volume, or TKE
  content is copied from an interior anchor, the along-boundary CIP slope
  follows the same extension. Corner normal slopes and the no-inflow rule
  retain priority.
* Jameson-filtered thickness and suspended solid volume are copied to the
  fixed-gradient boundary, including corners, before CIP gradient updates.
* Fixed-gradient boundary links are supplied by the boundary update rather
  than advanced as CIP targets, and remain available to interior stencils.
* CIP stencils with missing upwind neighbors use bounded first-order
  interpolation on the available points. Negative neighbor sentinels are
  never used as array indices in CIP interpolation.
* The optional ``limit_bedload=True`` constructor argument limits bedload
  transfers by the local active-layer grain inventory.
* The GeoTIFF example includes ``depth425.tif`` and a VRT with JGD2011 / UTM
  zone 54N georeferencing.

Use Python 3.11 and a C compiler. Extract the archive and run::

    python -m pip install .
    python examples/run_depth425.py --duration 500 --out depth425_example.nc

The example uses a 1 km grid, five sediment classes, a four-equation model and
the active-layer bedload limiter. The original bathymetry is read through the
bundled VRT, which refers to the GeoTIFF by a relative path.
