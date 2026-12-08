"""Run a short four-equation turbidity current over the bundled GeoTIFF."""

import argparse
from pathlib import Path

import numpy as np

from turb2d import TurbidityCurrent2D, create_topography_from_geotiff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=int, default=500)
    parser.add_argument("--out", type=Path, default=Path("depth425_example.nc"))
    parser.add_argument("--dem", type=Path,
                        default=Path(__file__).with_name("depth425_jgd2011.vrt"))
    args = parser.parse_args()
    if args.duration <= 0 or args.out.exists():
        parser.error("Use a positive duration and a new output path")

    grid = create_topography_from_geotiff(
        args.dem, xlim=(525000, 823000), ylim=(4180000, 4374000),
        bounds_in_pixels=False, spacing=1000, filter_size=(3, 3),
    )
    grid.status_at_node[grid.boundary_nodes] = grid.BC_NODE_IS_FIXED_GRADIENT
    water_depth = -grid.at_node["topographic__elevation"]
    source = (water_depth > 0) & (water_depth <= 468.89450816245875)
    grid.at_node["flow__depth"][:] = np.where(source, np.minimum(water_depth, 274.55), 0.0)
    phi = np.array([6.5, 5.5, 4.5, 3.5, 2.5])
    concentrations = np.array([0.004307, 0.003517, 0.000561, 0.004881, 0.003830])
    for index, concentration in enumerate(concentrations):
        grid.add_field(f"flow__sediment_concentration_{index}", source * concentration, at="node")
    grid.add_field("flow__sediment_concentration_total", source * concentrations.sum(), at="node")
    current = TurbidityCurrent2D(
        grid, Ds=(0.001 * 2**-phi).tolist(), model="4eq",
        Cf=0.004, alpha=0.2, kappa=0.05, nu_a=0.75, h_w=0.1, Ch_w=1e-5,
        limit_bedload=True,
    )
    for elapsed in range(0, args.duration, 50):
        current.run_one_step(dt=min(50, args.duration - elapsed))
    if not all(np.isfinite(field).all() for field in
               (current.h, current.u, current.v, current.Kh, current.bed_thick_i)):
        raise FloatingPointError("Non-finite simulation output")
    current.save_nc(str(args.out))
    print(f"Saved {args.out} at {current.elapsed_time:g} s")


if __name__ == "__main__":
    main()
