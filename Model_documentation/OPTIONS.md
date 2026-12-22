# turb2d 1.0.1 Option Reference

This reference covers the Python API and the bundled command-line example. The defaults are those used when calling each function or class directly. Example scripts and convenience functions may override model defaults.

`TurbidityCurrent2D` treats an interior node as wet when `h > h_w` and `hC > Ch_w`, where `h` is flow thickness and `C` is the total sediment volume fraction.

## TurbidityCurrent2D — Flow and sediment

| Argument | Default | Meaning |
| --- | --- | --- |
| `grid` | Required | Landlab RasterModelGrid. Set the topography, initial conditions, and boundary conditions on this grid. |
| `model` | `"3eq"` | Use "3eq" for the three-equation model or "4eq" to also evolve turbulent kinetic energy. |
| `g` | `9.81` | Gravitational acceleration (m/s²). |
| `R` | `1.65` | Submerged relative density of the sediment (particle density divided by water density, minus one). |
| `Ds` | `100e-6` | Grain diameter (m). Pass a scalar or a sequence of grain sizes in the same order as the concentration classes. |
| `Cf` | `0.004` | Dimensionless basal drag coefficient. The three-equation model also uses it to calculate basal shear velocity. |
| `alpha_TKE` | `0.1` | Basal shear closure coefficient for the four-equation model. The squared basal shear velocity is alpha_TKE × K, where K is turbulent kinetic energy per unit mass. |
| `nu` | `1.010e-6` | Kinematic viscosity of water (m²/s). |
| `lambda_p` | `0.4` | Bed sediment porosity. Used to convert solid volume per unit area to bulk thickness. |
| `r0` | `1.5` | Ratio of near-bed sediment concentration to layer-averaged concentration. |
| `la` | `0.01` | Thickness of the bed active layer (m). |
| `water_entrainment` | `True` | Enable entrainment of ambient water. |
| `water_detrainment` | `True` | Enable settling-driven detrainment of water from the sediment-bearing layer. |
| `det_factor` | `1.0` | Multiplier for the water detrainment rate. Applies when water_detrainment is enabled. |
| `suspension` | `True` | Enable exchange between suspended sediment and the bed through entrainment and settling. |
| `bedload_transport` | `True` | Enable bedload transport. |
| `limit_bedload` | `False` | Limit bedload transfers to the available stock of each grain class in the active layer. |
| `no_erosion` | `True` | Cancel suspension–bed exchange at nodes where it would result in net erosion across all grain classes. Bedload transport is calculated separately. |
| `sed_entrainment_func` | `"GP1991field"` | Select the bed sediment entrainment formula. See the next table. |
| `hindered_settling` | `False` | Reduce settling as the total near-bed concentration across grain classes increases. |
| `hindered_n` | `4.0` | Hindered-settling exponent. Must be positive and finite. |
| `dorrell_epsilon` | `None` | Entrainment coefficient for "dorrell18". None uses 4.90 for one grain size and 13.2 for mixtures. |
| `van_rijn_exchange_fraction` | `0.10` | Exchange height as a fraction of flow thickness for "van_rijn84". The value must be at least 0.01 and less than 1. |

## sed_entrainment_func — Available formulas

| Value | Default | Meaning |
| --- | --- | --- |
| `GP1991field` | Default | Garcia–Parker (1991) formulation for field conditions. |
| `GP1991exp` | — | Garcia–Parker (1991) formulation for experimental conditions. |
| `deleeuw25` | — | Reference concentration from Eq. (25) of de Leeuw et al. |
| `dorrell18` | — | Entrainment formula of Dorrell et al. (2018). |
| `van_rijn84` | — | Reference concentration of van Rijn (1984), adjusted to the specified exchange height. |

## TurbidityCurrent2D — Numerical settings

| Argument | Default | Meaning |
| --- | --- | --- |
| `h_init` | `0.0` | Background layer thickness added to the initial flow thickness (m). |
| `C_init` | `0.0` | Background volume concentration added to the initial concentration of each grain class. |
| `h_w` | `0.01` | Flow thickness threshold for wetting (m). |
| `Ch_w` | `1e-4` | Threshold for suspended solid volume per unit area used in the wetting criterion (m). |
| `alpha` | `0.1` | Courant coefficient used to set the internal time step. |
| `gamma` | `0.35` | Multiplier for the speed increment due to positive overflow head. Gravity-driven overflow is capped by the donor depth. |
| `kappa` | `0.01` | Base coefficient for the Jameson filter. The solver reduces transfer on wet links near pressure and bed-slope balance and sets it to zero on blocked links. |
| `nu_a` | `0.8` | Artificial viscosity coefficient for compressive regions. |
| `dt_local_limit` | `5.0` | Maximum internal time step (s). |
| `implicit_num` | `100` | Maximum number of iterations in the implicit pressure solve. |
| `implicit_threshold` | `1e-12` | Relative pressure update tolerance for ending the iteration, measured using L2 norms. |
| `sor_omega` | `1.0` | Relaxation factor for the pressure SOR solver. A value of 1.0 gives Gauss–Seidel iteration. |
| `divergence_scheme` | `"node"` | Divergence in the nonadvective update. "node" uses nodal velocities and "link" uses link velocities. |
| `midpoint_interpolation` | `"velocity"` | Fields that use bounded Hermite midpoint interpolation in wet regions. Use "mean" for arithmetic averaging, "velocity" for velocity only, "scalars" for scalars only, or "both" for both. |

## create_init_flow_region — Initial conditions

| Argument | Default | Meaning |
| --- | --- | --- |
| `grid` | Required | Grid to initialize. |
| `initial_flow_concentration` | `0.02` | Sediment volume fraction inside the circular release. For multiple grain classes, give one value per class in Ds order. |
| `initial_flow_thickness` | `200` | Flow thickness inside the circular release (m). |
| `initial_region_radius` | `200` | Radius of the circular release (m). |
| `initial_region_center` | `(1000, 7000)` | Centre of the circle (x, y) in the grid's coordinate system. |
| `geotiff_init` | `None` | Path to a GeoTIFF that supplies the initial conditions in place of the circular release parameters. |
| `band_map` | `None` | Mapping of flow thickness and concentration to bands. None uses {"depth": 1, "concentration": [2]}. Band numbering starts at 1. |
| `fill_value` | `0.0` | Fill value for missing or uncovered locations when reading the initial-condition GeoTIFF. |

## create_topography_from_geotiff — Terrain input

| Argument | Default | Meaning |
| --- | --- | --- |
| `geotiff_filename` | Required | North-up DEM in a projected coordinate system. Elevations are read from the first band. |
| `xlim, ylim` | `None` | Crop limits. None uses the full corresponding axis. |
| `spacing` | `None` | Grid spacing (m). None uses native spacing for square pixels. Specify a value for rectangular pixels. |
| `filter_size` | `(1, 1)` | Median filter window size. Use None to skip filtering. |
| `nodata_to_zero` | `True` | Replace NoData with zero. False keeps the raw values behind the mask. |
| `boundless` | `False` | Allow the read window to extend beyond the DEM. |
| `bounds_in_pixels` | `True` | True interprets the limits as half-open pixel ranges measured from the west and south edges. False uses map coordinates. |

## create_topography — Idealized terrain

| Argument | Default | Meaning |
| --- | --- | --- |
| `length` | `8000` | North–south length of the domain (m). |
| `width` | `2000` | East–west width of the domain (m). |
| `spacing` | `20` | Grid spacing (m). |
| `slope_outside` | `0.1` | Slope outside the canyon. |
| `slope_inside` | `0.05` | Slope along the canyon floor. |
| `slope_basin` | `0.02` | Basin slope. |
| `slope_basin_break` | `2000` | Y coordinate of the slope-to-basin break (m). |
| `canyon_basin_break` | `2200` | Y coordinate of the canyon-to-basin transition (m). |
| `canyon_center` | `1000` | X coordinate of the canyon centre (m). |
| `canyon_half_width` | `100` | Canyon half-width (m). |
| `canyon` | `"parabola"` | Use "parabola" to carve a canyon with a parabolic cross-section. Other values omit canyon carving. |
| `noise` | `0.01` | Amplitude of uniform random perturbations to elevation (m). Set to zero to disable. |

## crop_raster_model_grid — Grid cropping

| Argument | Default | Meaning |
| --- | --- | --- |
| `grid` | Required | Source grid. |
| `xmin, xmax, ymin, ymax` | `None` | Map coordinates of the crop edges. Nodes on the edges are included. None extends to the corresponding grid edge. |
| `copy_link_fields` | `False` | Also copy field values on the corresponding links into the cropped grid. |

## Time integration and output

| Argument | Default | Meaning |
| --- | --- | --- |
| `run_one_step(dt)` | `None` | Model time to advance (s). None takes one automatically selected internal step. A specified interval is split into smaller steps as needed. |
| `save_nc(filename)` | Required | Output path for the NetCDF file. |
| `save_nc(time)` | `None` | Time to record (s). None uses the model's elapsed time. |
| `save_nc(format)` | `"NETCDF3_64BIT"` | NetCDF format for a new file. |
| `save_nc(append)` | `False` | False replaces the file with a single snapshot. True appends snapshots at increasing times using the same grid and variables. |
| `save_grid(filename)` | Required | Output path for the Landlab grid. |
| `save_grid(clobber)` | `True` | Allow an existing grid file to be overwritten. |

## run — Convenience function

| Argument | Default | Meaning |
| --- | --- | --- |
| `geotiff_filename` | `None` | Terrain DEM. None generates an idealized canyon. |
| `xlim, ylim` | `None` | DEM pixel ranges measured from the west and south edges. |
| `filter_size` | `None` | Median filter window size for the DEM. |
| `grid_spacing` | `10` | Grid spacing (m). |
| `initial_flow_concentration` | `[0.005, 0.005]` | Sediment volume fractions in the circular release, in 80 µm and 40 µm grain-size order. |
| `initial_flow_thickness` | `100` | Initial flow thickness (m). |
| `initial_region_radius` | `100` | Radius of the circular release (m). |
| `initial_region_center` | `[1000, 4000]` | Centre of the circular release (m). |
| `dt` | `50` | Model time between outputs (s). |
| `number_of_steps` | `50` | Maximum number of output intervals. The run stops early if suspended sediment falls below 1% of its initial amount. |
| `model` | `"3eq"` | Flow model. "4eq" is also available. |
| `progress` | `True` | Display a progress bar. |
| `sed_entrainment_func` | `"GP1991field"` | Bed sediment entrainment formula. |
| `hindered_settling` | `False` | Enable hindered settling. |
| `hindered_n` | `4.0` | Hindered-settling exponent. |
| `dorrell_epsilon` | `None` | Entrainment coefficient for "dorrell18". |
| `van_rijn_exchange_fraction` | `0.10` | Exchange height as a fraction of flow thickness for "van_rijn84". |

## RunMultiFlows — Batch runs

| Argument | Default | Meaning |
| --- | --- | --- |
| `C_ini` | Required | NumPy array of initial concentrations, one per run. |
| `r_ini` | Required | Initial circular release radius for each run (m). |
| `h_ini` | Required | Initial flow thickness for each run (m). |
| `filename` | Required | Output path for the batch results in NetCDF. |
| `processors` | `1` | Number of processes to use for parallel execution. |
| `endtime` | `1000` | Target end time for each run (s). |

## examples/run_depth425.py — Command-line options

| Argument | Default | Meaning |
| --- | --- | --- |
| `--duration` | `500` | Simulation duration (s). Must be a positive integer. |
| `--out` | `depth425_example.nc` | Output path. Specify a new filename. |
| `--dem` | `depth425_jgd2011.vrt` | Path to the DEM. By default, use the VRT beside the script. |
| `-h, --help` | — | Show command-line help. |
