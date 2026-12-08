import numpy as np
import pytest

from turb2d import TurbidityCurrent2D
from turb2d.gridutils import _hermite_midpoint, map_links_to_nodes, map_nodes_to_links
from .test_initial_gradients import initial_grid
from .test_sediment_exchange import make_model


def test_midpoint_cubic_and_extremum_bound():
    x = np.array([1., 3.])
    np.testing.assert_allclose(_hermite_midpoint(x**3, 3*x*x, [0], [1], 2.), 8.)
    np.testing.assert_allclose(_hermite_midpoint(x, np.array([100., -100.]), [0], [1], 2.), 3.)


@pytest.mark.parametrize("options", [{}, {"midpoint_interpolation": "both"}])
def test_component_maps_native_directions_and_preserves_concentration(options):
    grid = initial_grid()
    t = TurbidityCurrent2D(grid, Ds=[1e-4, 2e-4], **options)
    assert t.divergence_scheme == "node"
    assert t.midpoint_interpolation == options.get("midpoint_interpolation", "velocity")
    t.run_one_step(0.001)
    x, y = grid.midpoint_of_link.T
    u, v = x**3, y**3
    un, vn = np.zeros_like(t.h), np.zeros_like(t.h)
    map_links_to_nodes(t, u=u, v=v, dudx=3*x**2, dvdy=3*y**2, u_node=un, v_node=vn)
    middle = 3*grid.shape[1]+4
    np.testing.assert_allclose(un[middle], grid.x_of_node[middle]**3)
    np.testing.assert_allclose(vn[middle], grid.y_of_node[middle]**3)

    x, y = grid.x_of_node, grid.y_of_node
    h = 2+x**3+y**3
    q = np.vstack((0.01*h, 0.02*h))
    ghx, ghy = 3*x**2, 3*y**2
    gqx = np.array([.01,.02])[:,None]*ghx
    gqy = np.array([.01,.02])[:,None]*ghy
    hl, ql = t.h_link.copy(), t.Ch_link_i.copy()
    map_nodes_to_links(t, h=h, dhdx=ghx, dhdy=ghy, Ch_i=q, dChdx_i=gqx, dChdy_i=gqy,
                       h_link=hl, Ch_link_i=ql)
    ids = grid.links_at_node[middle]
    xx, yy = grid.midpoint_of_link[ids].T
    if options:
        np.testing.assert_allclose(hl[ids], 2+xx**3+yy**3)
    else:
        ends = grid.nodes_at_link[ids]
        np.testing.assert_allclose(hl[ids], h[ends].mean(axis=1))
    np.testing.assert_allclose(ql[:,ids],np.array([.01,.02])[:,None]*hl[ids])


def test_jameson_dry_faces_and_front():
    t = make_model("GP1991field", False)
    t.run_one_step(0.05)
    ids = t.grid.links_at_node[t.dry_nodes]
    assert t.dry_nodes.size and t.partial_wet_horizontal_links.size
    assert np.all(t.jameson.eps_link[ids[ids>=0]]==0)
    assert np.any(t.jameson.eps_link[t.partial_wet_horizontal_links]>0)


@pytest.mark.parametrize("key", ["divergence_scheme","midpoint_interpolation"])
def test_invalid_options(key):
    with pytest.raises(ValueError,match=key):
        TurbidityCurrent2D(initial_grid(), Ds=[1e-4,2e-4], **{key:"invalid"})
