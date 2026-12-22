turb2d 1.0.1
============

This patch updates the numerical scheme without changing the constructor
or the output field names. Simulations can differ from version 1.0 even
with identical inputs.

* Horizontal mixing of momentum and depth-integrated turbulent kinetic
  energy uses the square root of the local friction coefficient in
  ``nu_t = kappa_v * h * U * sqrt(Cf) / 6``.
* The implicit pressure equation differentiates the existing bed slope
  once using the grid spacing. The pressure and slope terms balance for
  a resting layer of uniform concentration and level upper interface.
* The wetting calculation uses the available overflow head, bounded by
  the donor thickness. An incoming current can climb a step if it has
  enough reduced-gravity kinetic head. A resting current below a sill
  does not spill.
* Blocked links are excluded from velocity transfer, nodal upwind
  sampling, pressure coupling, filtering and deficit redistribution.
  A blocked link alone does not clear residual suspended load.
* The Jameson filter responds to the local pressure and slope imbalance
  on wet links. Filtering remains active at passable fronts.
* Negative thickness and suspended load are corrected by drawing only
  the deficit from eligible neighbours. Roundoff and unresolved
  deficits are set to zero. This does not guarantee exact global
  conservation.

The regression tests cover rest over curved beds, open and blocked
margins, uphill motion, mixing and competing demands for sediment.
The advancing front retains the additive overflow rule. No prescribed
front Froude number is introduced.

Use CPython 3.11 and a C compiler. See README.rst for installation and
verification instructions.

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
