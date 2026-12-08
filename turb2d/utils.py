"""A module for TurbidityCurrent2D to produce a grid object from a geotiff
file or from scratch.

codeauthor: : Hajime Naruse
"""

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from landlab import RasterModelGrid, FieldError
from scipy.ndimage import median_filter
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.windows import Window, from_bounds


def create_topography(
    length=8000,
    width=2000,
    spacing=20,
    slope_outside=0.1,
    slope_inside=0.05,
    slope_basin=0.02,
    slope_basin_break=2000,
    canyon_basin_break=2200,
    canyon_center=1000,
    canyon_half_width=100,
    canyon="parabola",
    noise=0.01,
):
    """create an artificial topography where a turbidity current flow down
    A slope and a flat basn plain are set in calculation domain, and a
    parabola or v-shaped canyon is created in the slope.

    Parameters
    ------------------
     length: float, optional
        length of calculation domain [m]

     width: float, optional
        width of calculation domain [m]

     spacing: float, optional
        grid spacing [m]

     slope_outside: float, optional
        topographic inclination in the region outside the canyon

     slope_inside: float, optional
        topographic inclination in the region inside the thalweg of
        the canyon

     slope_basin: float, optional
        topographic inclination of the basin plain

     slope_basin_break: float, optional
        location of slope-basin break

     canyon_basin_break: float, optional
        location of canyon-basin break. This value must be
        larger than slope-basin break.

     canyon_center: float, optional
        location of center of the canyon

     canyon_half_width: float, optional
        half width of the canyon

     canyon: String, optional
        Style of the canyon. 'parabola' or 'V' can be chosen.

     random: float, optional
        Range of random noise to be added on generated topography

     Return
     -------------------------
     grid: RasterModelGrid
        a landlab grid object. Topographic elevation is stored as
        grid.at_node['topographic__elevation']


    """
    # making grid
    # size of calculation domain is 4 x 8 km with dx = 20 m
    lgrids = int(length / spacing)
    wgrids = int(width / spacing)
    grid = RasterModelGrid((lgrids, wgrids), xy_spacing=[spacing, spacing])
    grid.add_zeros("flow__depth", at="node")
    grid.add_zeros("topographic__elevation", at="node")
    grid.add_zeros("flow__horizontal_velocity_at_node", at="node")
    grid.add_zeros("flow__vertical_velocity_at_node", at="node")
    grid.add_zeros("flow__horizontal_velocity", at="link")
    grid.add_zeros("flow__vertical_velocity", at="link")
    grid.add_zeros("bed__thickness", at="node")

    # making topography
    # set the slope
    grid.at_node["topographic__elevation"] = (
        grid.node_y - slope_basin_break
    ) * slope_outside

    if canyon == "parabola":
        # set canyon
        d0 = slope_inside * (canyon_basin_break - slope_basin_break)
        d = slope_inside * (grid.node_y - canyon_basin_break) - d0
        a = d0 / canyon_half_width**2
        canyon_elev = a * (grid.node_x - canyon_center) ** 2 + d
        inside = np.where(canyon_elev < grid.at_node["topographic__elevation"])
        grid.at_node["topographic__elevation"][inside] = canyon_elev[inside]

    # set basin
    basin_height = (grid.node_y - slope_basin_break) * slope_basin
    basin_region = grid.at_node["topographic__elevation"] < basin_height
    grid.at_node["topographic__elevation"][basin_region] = basin_height[basin_region]

    # add random value on topographic elevation (+- noise)
    grid.at_node["topographic__elevation"] += (
        2.0 * noise * (np.random.rand(grid.number_of_nodes) - 0.5)
    )

    grid.set_closed_boundaries_at_grid_edges(False, False, False, False)

    return grid


def create_init_flow_region(
    grid,
    initial_flow_concentration=0.02,
    initial_flow_thickness=200,
    initial_region_radius=200,
    initial_region_center=(1000, 7000),
    geotiff_init=None,
    band_map=None,
    fill_value=0.0,
):
    """Initialize a circular flow or load depth and concentration from a GeoTIFF.

    The default raster bands are 1 for depth and 2 for concentration. Pass
    {"depth": 1, "concentration": [2, 3, ...]} to load multiple grain sizes in
    model order. Missing data and uncovered nodes receive fill_value.
    """
    if geotiff_init is None:
        inside = (
            (grid.node_x - initial_region_center[0]) ** 2
            + (grid.node_y - initial_region_center[1]) ** 2
        ) < initial_region_radius**2
        depth = np.where(inside, float(initial_flow_thickness), 0.0)
        concentrations = [
            np.where(inside, value, 0.0)
            for value in np.asarray(initial_flow_concentration).ravel()
        ]
    else:
        if band_map is None:
            band_map = {"depth": 1, "concentration": [2]}
        concentration_bands = list(band_map["concentration"])
        if not concentration_bands:
            raise ValueError("Specify at least one concentration band.")
        bands = [band_map["depth"], *concentration_bands]
        transform = from_origin(
            grid.node_x.min() - grid.dx / 2,
            grid.node_y.max() + grid.dy / 2,
            grid.dx,
            grid.dy,
        )
        with rasterio.open(geotiff_init) as src:
            if any(band not in src.indexes for band in bands):
                raise ValueError(f"Requested bands {bands} but available bands are {src.indexes}.")
            grid_crs = getattr(grid, "_turb2d_raster_crs", None)
            # For rasters without CRS metadata, use the same coordinate system
            # on both sides so GDAL resamples without transforming coordinates.
            src_crs = src.crs or grid_crs or CRS.from_epsg(3857)
            arrays = []
            for band in bands:
                values = np.full(grid.shape, fill_value, dtype=float)
                reproject(
                    rasterio.band(src, band),
                    values,
                    dst_transform=transform,
                    src_crs=src_crs,
                    dst_crs=grid_crs or src_crs,
                    dst_nodata=fill_value,
                    resampling=Resampling.bilinear,
                )
                arrays.append(values[::-1].ravel())
        depth, *concentrations = arrays
        concentrations = [np.maximum(values, 0.0) for values in concentrations]
        depth = np.maximum(depth, 0.0)

    total = np.sum(concentrations, axis=0) if concentrations else np.zeros(grid.number_of_nodes)
    if geotiff_init is not None:
        depth[total <= 0.0] = 0.0

    for name, values in (
        ("flow__depth", depth),
        ("flow__sediment_concentration_total", total),
        ("flow__horizontal_velocity_at_node", 0.0),
        ("flow__vertical_velocity_at_node", 0.0),
    ):
        grid.at_node[name] = np.broadcast_to(values, (grid.number_of_nodes,)).copy()
    for name in ("flow__horizontal_velocity", "flow__vertical_velocity"):
        grid.at_link[name] = np.zeros(grid.number_of_links)
    for name in grid.at_node.keys():
        if name.startswith("flow__sediment_concentration_") and name.rsplit("_", 1)[-1].isdigit():
            grid.at_node[name][:] = 0.0
    for i, values in enumerate(concentrations):
        grid.at_node[f"flow__sediment_concentration_{i}"] = values
        name = f"bed__sediment_volume_per_unit_area_{i}"
        if geotiff_init is None or name not in grid.at_node:
            grid.at_node[name] = np.zeros(grid.number_of_nodes)


def create_topography_from_geotiff(
    geotiff_filename,
    xlim=None,
    ylim=None,
    spacing=None,
    filter_size=(1, 1),
    nodata_to_zero=True,
    boundless=False,
    *,
    bounds_in_pixels=True,
):
    """Load a north-up DEM in projected coordinates into a Landlab raster grid.

    xlim and ylim default to west/south-based half-open pixel ranges.
    Set bounds_in_pixels=False to pass (minimum, maximum) map coordinates.
    Nodes are placed at pixel centers. Specify spacing to resample to square
    cells, and use boundless=True to fill areas outside the raster with zeros.
    """
    with rasterio.open(geotiff_filename) as src:
        transform = src.transform
        crs = src.crs
        if transform.b or transform.d or transform.a <= 0 or transform.e >= 0:
            raise ValueError("The DEM must use north-up pixels without rotation.")
        if crs is not None and crs.is_geographic:
            raise ValueError("Use a DEM in a projected coordinate system.")
        full = Window(0, 0, src.width, src.height)
        if bounds_in_pixels:
            x_slice = slice(*xlim) if xlim is not None else slice(None)
            y_slice = slice(*ylim) if ylim is not None else slice(None)
            if boundless:
                x_start = 0 if x_slice.start is None else x_slice.start
                x_stop = src.width if x_slice.stop is None else x_slice.stop
                y_start = 0 if y_slice.start is None else y_slice.start
                y_stop = src.height if y_slice.stop is None else y_slice.stop
            else:
                x_start, x_stop, _ = x_slice.indices(src.width)
                y_start, y_stop, _ = y_slice.indices(src.height)
            xmin, ymin = transform * (x_start, src.height - y_start)
            xmax, ymax = transform * (x_stop, src.height - y_stop)
        else:
            xmin, xmax = xlim if xlim is not None else (src.bounds.left, src.bounds.right)
            ymin, ymax = ylim if ylim is not None else (src.bounds.bottom, src.bounds.top)
        if xmin >= xmax or ymin >= ymax:
            raise ValueError("Each crop minimum must be smaller than its maximum.")
        window = from_bounds(xmin, ymin, xmax, ymax, transform).round_offsets().round_lengths()
        if not boundless:
            window = window.intersection(full)
        data = src.read(1, window=window, masked=True, boundless=boundless)
        transform = src.window_transform(window)
        if nodata_to_zero:
            data = data.filled(0)
        else:
            data = data.data

    data = np.asarray(data, dtype=float)
    if filter_size is not None:
        data = median_filter(data, size=filter_size)
    dx, dy = transform.a, -transform.e
    if spacing is None:
        if not np.isclose(dx, dy):
            raise ValueError("Specify spacing to resample rectangular DEM pixels.")
        spacing = dx
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("spacing must be positive and finite.")

    rows, cols = data.shape
    west, south = transform * (0, rows)
    if spacing != dx or spacing != dy:
        shape = (round(rows * dy / spacing), round(cols * dx / spacing))
        if min(shape) < 2:
            raise ValueError("The resampled DEM must contain at least two rows and columns.")
        resampled = np.zeros(shape, dtype=float)
        reproject(
            data,
            resampled,
            src_transform=transform,
            dst_transform=from_origin(west, south + shape[0] * spacing, spacing, spacing),
            src_crs=crs or CRS.from_epsg(3857),
            dst_crs=crs or CRS.from_epsg(3857),
            resampling=Resampling.bilinear,
        )
        data = resampled
    if min(data.shape) < 2:
        raise ValueError("The DEM must contain at least two rows and columns.")

    grid = RasterModelGrid(
        data.shape,
        xy_spacing=spacing,
        xy_of_lower_left=(west + spacing / 2, south + spacing / 2),
    )
    grid._turb2d_raster_crs = crs
    grid.add_field("topographic__elevation", data[::-1].ravel(), at="node")
    for name in (
        "flow__depth",
        "bed__thickness",
        "flow__horizontal_velocity_at_node",
        "flow__vertical_velocity_at_node",
    ):
        grid.add_zeros(name, at="node")
    grid.add_zeros("flow__horizontal_velocity", at="link")
    grid.add_zeros("flow__vertical_velocity", at="link")
    return grid


def create_init_flow_region_surge(
    grid,
    initial_flow_concentration=0.02,
    initial_flow_thickness=200,
    initial_region_radius=200,
    initial_region_center=[1000, 7000],
    shallow_region_source=None,
):
    """making initial flow region in a grid, assuming lock-exchange type initiation
    of a turbidity current. Plan-view morphology of a suspended cloud is a circle,

    Parameters
    ----------------------
    grid: RasterModelGrid
       a landlab grid object

    initial_flow_concentration: float, optional
       initial flow concentration

    initial_flow_thickness: float, optional
       initial flow thickness

    initial_region_radius: float, optional
       radius of initial flow region

    initial_region_center: list, optional
       [x, y] coordinates of center of initial flow region
    """
    # check number of grain size classes
    # (np.ndim() also accepts numpy scalars such as np.float64 and int values)
    if np.ndim(initial_flow_concentration) == 0:
        initial_flow_concentration_i = np.array([initial_flow_concentration])
    else:
        initial_flow_concentration_i = np.array(initial_flow_concentration).reshape(
            len(initial_flow_concentration), 1
        )

    # initialize flow parameters
    for i in range(len(initial_flow_concentration_i)):
        try:
            grid.add_zeros("flow__sediment_concentration_{}".format(i), at="node")
        except FieldError:
            grid.at_node["flow__sediment_concentration_{}".format(i)][:] = 0.0
        try:
            grid.add_zeros("bed__sediment_volume_per_unit_area_{}".format(i), at="node")
        except FieldError:
            grid.at_node["bed__sediment_volume_per_unit_area_{}".format(i)][:] = 0.0

    try:
        grid.add_zeros("flow__sediment_concentration_total", at="node")
    except FieldError:
        grid.at_node["flow__sediment_concentration_total"][:] = 0.0
    try:
        grid.add_zeros("flow__depth", at="node")
    except FieldError:
        grid.at_node["flow__depth"][:] = 0.0
    try:
        grid.add_zeros("flow__horizontal_velocity_at_node", at="node")
    except FieldError:
        grid.at_node["flow__horizontal_velocity_at_node"][:] = 0.0
    try:
        grid.add_zeros("flow__vertical_velocity_at_node", at="node")
    except FieldError:
        grid.at_node["flow__vertical_velocity_at_node"][:] = 0.0
    try:
        grid.add_zeros("flow__horizontal_velocity", at="link")
    except FieldError:
        grid.at_link["flow__horizontal_velocity"][:] = 0.0
    try:
        grid.add_zeros("flow__vertical_velocity", at="link")
    except FieldError:
        grid.at_link["flow__vertical_velocity"][:] = 0.0

    # check circular initial flow region (initial_flow_radius = float) or rectangular (initial_flow_radius = [x_half_length, y_half_length])
    if np.ndim(initial_region_radius) == 0:
        initial_flow_region = (
            (grid.node_x - initial_region_center[0]) ** 2
            + (grid.node_y - initial_region_center[1]) ** 2
        ) < initial_region_radius**2
    else:
        initial_flow_region = (
            (grid.node_x - initial_region_center[0]) ** 2
            < initial_region_radius[0] ** 2
        ) & (
            (grid.node_y - initial_region_center[1]) ** 2
            < initial_region_radius[1] ** 2
        )

    if shallow_region_source is not None:
        initial_flow_region = (
            grid.at_node["topographic__elevation"] > shallow_region_source
        ) & (grid.at_node["topographic__elevation"] < 0)

    # set initial flow region
    grid.at_node["flow__depth"][initial_flow_region] = initial_flow_thickness
    if shallow_region_source is not None:
        very_shallow_region = (
            -grid.at_node["topographic__elevation"] < initial_flow_thickness
        ) & (grid.at_node["topographic__elevation"] < 0.0)
        grid.at_node["flow__depth"][very_shallow_region] = -grid.at_node[
            "topographic__elevation"
        ][very_shallow_region]

    grid.at_node["flow__depth"][~initial_flow_region] = 0.0
    for i in range(len(initial_flow_concentration_i)):
        grid.at_node["flow__sediment_concentration_{}".format(i)][
            initial_flow_region
        ] = initial_flow_concentration_i[i]
        grid.at_node["flow__sediment_concentration_{}".format(i)][
            ~initial_flow_region
        ] = 0.0
    grid.at_node["flow__sediment_concentration_total"][initial_flow_region] = np.sum(
        initial_flow_concentration_i
    )


def create_init_flow_region_cont(
    grid,
    node_y_0,
    node_y_1,
    node_x_1,
    flow_sediment_concentration=0.005,
    flow_depth=30.0,
    flow_vertical_velocity=4.0,
    flow_horizontal_velocity=0.0,
):
    """making initial flow region in a grid, assuming continuous type initiation
    of a turbidity current. Plan-view morphology of a suspended cloud is a rectangle,

    Parameters
    ----------------------
    grid: RasterModelGrid
       a landlab grid object

    node_y_0: int
       uppermost grid of initiation area

    node_y_1: int
       lowermost grid of initiation area

    node_x_1: int
       rightmost grid of initiation area

    flow_sediment_concentration: float, optional
       initial flow concentration

    flow_depth: float, optional
       initial flow thickness

    flow_vertical_velocity; float, optional
       initial flow velocity in vertical direction

    flow_horizontal_velocity; float, optional
       initial flow velocity in horizontal direction
    """

    # check number of grain size classes
    # (np.ndim() also accepts numpy scalars such as np.float64 and int values)
    if np.ndim(flow_sediment_concentration) == 0:
        flow_sediment_concentration_i = np.array([flow_sediment_concentration])
    else:
        flow_sediment_concentration_i = np.array(flow_sediment_concentration).reshape(
            len(flow_sediment_concentration), 1
        )

    # initialize flow parameters
    for i in range(len(flow_sediment_concentration_i)):
        try:
            grid.add_zeros("flow__sediment_concentration_{}".format(i), at="node")
        except FieldError:
            grid.at_node["flow__sediment_concentration_{}".format(i)][:] = 0.0
        try:
            grid.add_zeros("bed__sediment_volume_per_unit_area_{}".format(i), at="node")
        except FieldError:
            grid.at_node["bed__sediment_volume_per_unit_area_{}".format(i)][:] = 0.0

    try:
        grid.add_zeros("flow__sediment_concentration_total", at="node")
    except FieldError:
        grid.at_node["flow__sediment_concentration_total"][:] = 0.0
    try:
        grid.add_zeros("flow__depth", at="node")
    except FieldError:
        grid.at_node["flow__depth"][:] = 0.0
    try:
        grid.add_zeros("flow__horizontal_velocity_at_node", at="node")
    except FieldError:
        grid.at_node["flow__horizontal_velocity_at_node"][:] = 0.0
    try:
        grid.add_zeros("flow__vertical_velocity_at_node", at="node")
    except FieldError:
        grid.at_node["flow__vertical_velocity_at_node"][:] = 0.0
    try:
        grid.add_zeros("flow__horizontal_velocity", at="link")
    except FieldError:
        grid.at_link["flow__horizontal_velocity"][:] = 0.0
    try:
        grid.add_zeros("flow__vertical_velocity", at="link")
    except FieldError:
        grid.at_link["flow__vertical_velocity"][:] = 0.0

    # set inlet region
    inlet = np.where(
        (grid.y_of_node > node_y_0)
        & (grid.y_of_node < node_y_1)
        & (grid.x_of_node < node_x_1)
    )
    inlet_link = np.where(
        (grid.midpoint_of_link[:, 1] > node_y_0)
        & (grid.midpoint_of_link[:, 1] < node_y_1)
        & (grid.midpoint_of_link[:, 0] < node_x_1)
    )

    grid.at_node["flow__depth"][inlet] = flow_depth
    grid.at_node["flow__horizontal_velocity_at_node"][inlet] = flow_horizontal_velocity
    grid.at_node["flow__vertical_velocity_at_node"][inlet] = -flow_vertical_velocity
    grid.at_link["flow__horizontal_velocity"][inlet_link] = flow_horizontal_velocity
    grid.at_link["flow__vertical_velocity"][inlet_link] = -flow_vertical_velocity
    for i in range(len(flow_sediment_concentration_i)):
        grid.at_node["flow__sediment_concentration_{}".format(i)][inlet] = (
            flow_sediment_concentration_i[i]
        )
    grid.at_node["flow__sediment_concentration_total"][inlet] = np.sum(
        flow_sediment_concentration_i
    )


def crop_raster_model_grid(
    grid: RasterModelGrid,
    *,
    xmin=None,
    xmax=None,
    ymin=None,
    ymax=None,
    copy_link_fields=False,
) -> RasterModelGrid:
    """
    Return a new RasterModelGrid containing only the rectangular subset
    bounded by (xmin, xmax, ymin, ymax) in the *same* coordinate system
    as the source grid.
    """

    x = grid.node_x.reshape(grid.shape)[0]
    y = grid.node_y.reshape(grid.shape)[:, 0]
    cols = slice(
        0 if xmin is None else x.searchsorted(xmin),
        len(x) if xmax is None else x.searchsorted(xmax, side="right"),
    )
    rows = slice(
        0 if ymin is None else y.searchsorted(ymin),
        len(y) if ymax is None else y.searchsorted(ymax, side="right"),
    )
    shape = (rows.stop - rows.start, cols.stop - cols.start)
    if min(shape) < 2:
        raise ValueError("Crop must contain at least two rows and columns of nodes.")

    sub = RasterModelGrid(
        shape,
        xy_spacing=(grid.dx, grid.dy),
        xy_of_lower_left=(x[cols.start], y[rows.start]),
    )
    sub._turb2d_raster_crs = getattr(grid, "_turb2d_raster_crs", None)
    nodes = grid.nodes[rows, cols].ravel()
    for name in grid.at_node.keys():
        values = grid.at_node[name]
        sub.add_field(name, values[nodes], at="node", units=grid.field_units(name, at="node"))

    if copy_link_fields:
        inside = np.zeros(grid.number_of_nodes, dtype=bool)
        inside[nodes] = True
        keep_links = inside[grid.nodes_at_link].all(axis=1)
    for name in grid.at_link.keys():
        values = grid.at_link[name]
        data = values[keep_links] if copy_link_fields else np.zeros(sub.number_of_links, dtype=values.dtype)
        sub.add_field(name, data, at="link", units=grid.field_units(name, at="link"))
    return sub
