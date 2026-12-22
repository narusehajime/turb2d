turb2d 1.0.1
============

turb2d simulates sediment-laden turbidity currents on two-dimensional
Landlab raster grids. You can generate an idealized submarine canyon or
load bathymetry from a GeoTIFF, set the initial flow, and write model
results to NetCDF. See `RELEASE_NOTES.rst <RELEASE_NOTES.rst>`_ for changes
in this release.

Version 1.0.1 corrects lateral mixing and the bed-slope contribution
to the pressure solve. It also changes wetting, filtering and the
treatment of small negative values. The Python interface is unchanged.
Record the version when comparing simulations across releases.

Option reference
----------------

* `Option reference <Model_documentation/OPTIONS.md>`_ lists
  the Python API parameters and example command-line options, with their
  meanings, defaults, and units where applicable.

Installation
------------

Download the 1.0.1 source archive from the
`GitHub releases page <https://github.com/narusehajime/turb2d/releases>`_
or check out the corresponding release in Git. Run the installation
commands from the extracted project directory containing
``pyproject.toml``.

Version 1.0.1 requires CPython 3.11. To install from source, you need a C
compiler to build ``turb2d._neighbors_at_link``. The source includes the
generated C file, so a separate Cython installation is unnecessary. pip
installs the dependencies declared in ``pyproject.toml``, including
Landlab 2.8.0 and NumPy 1.24.0.

* Windows: install `Microsoft C++ Build Tools
  <https://learn.microsoft.com/en-us/cpp/overview/acquire-msvc>`_ with the
  **Desktop development with C++** workload and a Windows SDK.
* macOS: install the Xcode Command Line Tools with
  ``xcode-select --install``.
* Linux: install a C compiler and the development headers for the Python
  interpreter you use. On Debian or Ubuntu with distro-provided Python
  3.11, the relevant packages are ``build-essential`` and
  ``python3.11-dev``.

With conda
~~~~~~~~~~

In a shell set up for conda (such as Anaconda Prompt on Windows), create
a dedicated environment. This allows you to keep earlier versions in
their existing environments.

.. code-block:: console

   conda create --name turb2d-v1 python=3.11 pip
   conda activate turb2d-v1
   python -m pip install .
   python -m pip check

Without conda
~~~~~~~~~~~~~

On Windows PowerShell, use the virtual environment's Python explicitly.
This works without changing the PowerShell execution policy.

.. code-block:: powershell

   py -3.11 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install .
   .\.venv\Scripts\python.exe -m pip check

On macOS or Linux, create and activate a virtual environment.

.. code-block:: sh

   python3.11 -m venv .venv
   source .venv/bin/activate
   python -m pip install .
   python -m pip check

In the commands below, use the Python from your new environment. For a
Windows virtual environment without activation, substitute
``.\.venv\Scripts\python.exe`` for ``python``.

Verify the installation
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: console

   python -I -c "import sys, turb2d; from turb2d import _neighbors_at_link; print(sys.executable); print(turb2d.__version__); print(turb2d.__file__); print(_neighbors_at_link.__file__)"

The version should be ``1.0.1``. Both module paths should point into the new
environment's ``site-packages``. The last path is the compiled module
(``.pyd`` on Windows or ``.so`` on macOS and Linux).

Run an example
--------------

From the project directory, run a 50-second simulation with the example
bathymetry.

.. code-block:: console

   python -I examples/run_depth425.py --duration 50 --out depth425_test.nc

The script loads ``examples/depth425_jgd2011.vrt``, which references
``depth425.tif`` in the same directory. It uses a 1 km model grid, five
sediment classes, and the four-equation model with the active-layer
bedload limiter. It saves a single final snapshot. Use
``--duration 500`` for the longer example and choose a new output filename
for each run. Use ``--help`` to see the available options.

For an idealized submarine canyon with two sediment classes, run the
following command. The script writes ``tc0000.nc`` and numbered NetCDF
snapshots in the current directory. Use a separate working directory
and pass the path to the script if you want to keep runs separate.

.. code-block:: console

   python -I run_turb2d_script.py

Visualize results in ParaView
-----------------------------

1. Open ``depth425_test.nc`` with **File > Open**. If ParaView asks
   you to choose a reader, select **NetCDF Reader** (the CF reader).
   In **Properties**, turn off **Spherical Coordinates** so the
   projected coordinates stay in metres. Enable
   ``topographic__elevation``, ``flow__depth``, and, if you want to see
   the top of the current, ``flow__surface_elevation``. Click **Apply**.
2. Select the reader in the **Pipeline Browser** and add **Warp By
   Scalar**. Set **Scalars** to ``topographic__elevation``, turn on
   **Use Normal**, and set **Normal** to ``(0, 0, 1)``. Start with
   **Scale Factor** set to ``1`` for elevations in metres. Click
   **Apply**, choose **Surface** as the representation, and rotate the
   view. Increase **Scale Factor** to exaggerate the vertical relief.
   If the elevation appears only under cell data, apply **Cell Data to
   Point Data** before warping.
3. With the warped surface selected, choose ``flow__depth`` in the
   **Color By** menu and click **Rescale to Data Range** to show the
   thickness of the current over the bed.
4. To see the top of the current, select the reader again (or the
   **Cell Data to Point Data** output if you used it) and create a
   separate **Warp By Scalar** using ``flow__surface_elevation`` and
   the same normal and scale factor. Use the eye icons in the
   **Pipeline Browser** to switch between the two surfaces.
5. To show the flow surface only where the current is present, select
   the surface warped by ``flow__surface_elevation`` and set **Color By**
   to ``flow__depth``. In the **Color Map Editor**, enable **Enable
   opacity mapping for surfaces** (under the advanced settings if
   needed). On the opacity curve, set opacity to ``0`` from zero depth
   through your chosen minimum visible thickness, then raise it to
   ``1`` just above that thickness. This makes the flow-free areas
   transparent. To see the bed underneath, show the bed surface as
   well and set its **Color By** to **Solid Color** to keep it opaque.

The GeoTIFF example saves a single snapshot. For a time series written
to one NetCDF file with ``append=True``, use ParaView's time controls
to step through or play the saved snapshots.

See the `ParaView guide to Warp By Scalar
<https://docs.paraview.org/en/latest/UsersGuide/filteringData.html#warp-by-scalar>`_
for more on the filter and the `ParaView guide to opacity mapping
<https://docs.paraview.org/en/v6.0.0/Tutorials/SelfDirectedTutorial/basicUsage.html>`_
for details on editing the opacity curve.

To inspect the same result in Python, use
``xarray.open_dataset("depth425_test.nc", decode_times=False)``.
With time decoding disabled, the time coordinate gives elapsed model
seconds.

Run a model from Python
-----------------------

Save the following as ``canyon_example.py`` and run
``python -I canyon_example.py``. Distances and grain diameters are in
metres, time steps are in seconds, and sediment concentrations are
volume fractions.

.. code-block:: python

   from turb2d import TurbidityCurrent2D, create_init_flow_region, create_topography

   grid = create_topography(length=5000, width=2000, spacing=50, noise=0)
   grid.status_at_node[grid.boundary_nodes] = grid.BC_NODE_IS_FIXED_GRADIENT
   create_init_flow_region(
       grid,
       initial_flow_concentration=0.01,
       initial_flow_thickness=100,
       initial_region_radius=150,
       initial_region_center=(1000, 4000),
   )
   current = TurbidityCurrent2D(grid, Cf=0.004, alpha=0.1, Ds=80e-6)
   current.save_nc("canyon_0000.nc")

   for step in range(1, 11):
       current.run_one_step(dt=1.0)
       current.save_nc(f"canyon_{step:04d}.nc")

Each ``save_nc`` call replaces an existing file of the same name by
default. To store a time series in one new file, use the same filename
with ``append=True`` from the first snapshot onward, with increasing
times and the same grid and fields.

Initialize a circular release from a GeoTIFF
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The bundled `circular_cloud_init.tif <examples/circular_cloud_init.tif>`_
contains a sediment cloud with a 10 km radius centred at
(650000 m east, 4280000 m north) in JGD2011 / UTM zone 54N (EPSG:6691).
The initial flow is 100 m thick and contains two grain classes (80 and
40 micrometres), each at 0.005 by volume. All three bands are zero
outside the circle.

From the project directory, save this example as
``circular_cloud_example.py`` and run ``python -I circular_cloud_example.py``.
It saves the initial state and a snapshot after 50 seconds.

.. code-block:: python

   from turb2d import (
       TurbidityCurrent2D,
       create_init_flow_region,
       create_topography_from_geotiff,
   )

   grid = create_topography_from_geotiff(
       "examples/depth425_jgd2011.vrt",
       xlim=(610000, 710000),
       ylim=(4240000, 4320000),
       bounds_in_pixels=False,
       spacing=1000,
   )
   grid.status_at_node[grid.boundary_nodes] = grid.BC_NODE_IS_FIXED_GRADIENT
   create_init_flow_region(
       grid,
       geotiff_init="examples/circular_cloud_init.tif",
       band_map={"depth": 1, "concentration": [2, 3]},
   )
   current = TurbidityCurrent2D(grid, Ds=[80e-6, 40e-6])
   current.save_nc("circular_cloud_0000.nc")
   current.run_one_step(dt=50.0)
   current.save_nc("circular_cloud_0050.nc")

Use a north-up DEM in a projected coordinate system with metre units
to apply this workflow to your own GeoTIFFs.

Band numbers start at one. Flow depth is in metres, and concentration
bands must follow the grain-size order in ``Ds``. When both rasters
have CRS metadata, the initial conditions are reprojected to the DEM
CRS. An unlabelled raster is assumed to share the other raster's
coordinate system. Use ``bounds_in_pixels=False`` with ``xlim`` and
``ylim`` to crop in map coordinates. The default uses west/south-based,
half-open pixel-index bounds. Grid nodes are located at pixel centres.

Troubleshooting
---------------

An import error mentioning ``_neighbors_at_link`` can occur even when
``import turb2d`` succeeds. When you run a script from the project root
with plain ``python``, Python can find the local ``turb2d/`` source
directory before the installed package. That source directory typically
has the C source but lacks the compiled extension, which a regular pip
installation puts in ``site-packages``.

1. Run the command under **Verify the installation**. If it reports
   version 1.0.1 and both paths are inside the new environment, run the
   examples with ``python -I``. Isolated mode excludes the script
   directory, ``PYTHONPATH``, and the user site from import resolution.
2. If the verification command reports an older version or an unexpected
   location, check the printed Python path and select the new
   environment. In a notebook, select that environment's kernel,
   restart it, and verify the package path from outside the checkout.
   Install again in a fresh environment if an earlier editable install
   or an old checkout still takes precedence.
3. If installation fails while building the extension, check that
   Python is 3.11 and that the platform's C compiler and headers are
   installed. Fix the first build error reported by
   ``python -m pip install -v .``, then rerun the verification command.
   If the extension reports a DLL or shared-library loading error,
   retry from the activated environment so its libraries are available.

Use a fresh environment and a fresh copy of the 1.0.1 source when upgrading
from an older version. This avoids reusing a binary built for another
Python or dependency version.

License
-------

MIT. See `LICENSE <LICENSE>`_.
