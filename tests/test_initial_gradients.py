import numpy as np
from landlab import RasterModelGrid

from turb2d import TurbidityCurrent2D, create_init_flow_region


def initial_grid():
    grid = RasterModelGrid((8, 11), xy_spacing=(2.0, 3.0))
    x, y = grid.x_of_node, grid.y_of_node
    grid.add_field("topographic__elevation", -0.01 * x, at="node")
    create_init_flow_region(grid, [0, 0], 0, 0)
    h = 3 + 0.01 * x + 0.02 * y
    grid.at_node["flow__depth"][:] = h
    # Prescribe two independently varying areal sediment volumes. Their
    # gradients cannot be obtained by multiplying grad(h) by C_i.
    for i, q in enumerate((0.03 + 0.0002 * x, 0.04 - 0.0003 * y)):
        grid.at_node[f"flow__sediment_concentration_{i}"][:] = q / h
    return grid


def test_gradients_of_supplied_fields_include_edges():
    model = TurbidityCurrent2D(initial_grid(), Ds=[1e-4, 2e-4])
    for gradient, expected in (
        (model.dhdx, 0.01), (model.dhdy, 0.02),
        (model.dChdx_i[0], 0.0002), (model.dChdy_i[0], 0),
        (model.dChdx_i[1], 0), (model.dChdy_i[1], -0.0003),
    ):
        np.testing.assert_allclose(gradient, expected, atol=1e-14)


def test_partial_restart_keeps_each_supplied_derivative():
    grid = initial_grid()
    grid.add_zeros("flow_depth__horizontal_gradient", at="node")
    saved = np.linspace(-0.001, 0.001, grid.number_of_nodes)
    grid.add_field("flow_sediment_volume__vertical_gradient_1", saved.copy(), at="node")
    model = TurbidityCurrent2D(grid, Ds=[1e-4, 2e-4])
    np.testing.assert_array_equal(model.dhdx, 0)
    np.testing.assert_array_equal(model.dChdy_i[1], saved)
    np.testing.assert_allclose(model.dhdy, 0.02)
    np.testing.assert_allclose(model.dChdx_i[0], 0.0002)
    for i in range(2):
        for name, values in (("horizontal", model.dChdx_i), ("vertical", model.dChdy_i)):
            np.testing.assert_array_equal(
                grid.at_node[f"flow_sediment_volume__{name}_gradient_{i}"], values[i]
            )
