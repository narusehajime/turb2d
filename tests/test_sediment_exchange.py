"""Regression tests for size-selective bed exchange on a five-size raster."""
import numpy as np
import pytest
from landlab import RasterModelGrid

from turb2d import TurbidityCurrent2D, create_init_flow_region
from turb2d.sediment_func import ES_FUNCTIONS, get_es, get_ws

D = 1e-3 * 2**(-np.array([6.5, 5.5, 4.5, 3.5, 2.5]))
R, G, NU = 1.65, 9.81, 1.01e-6


def make_model(closure, hindered, model="4eq"):
    grid = RasterModelGrid((17, 19), xy_spacing=10.0)
    grid.add_field("topographic__elevation", -0.015 * grid.x_of_node, at="node")
    create_init_flow_region(grid, [0.004] * 5, 3.0, 46., (90., 80.))
    return TurbidityCurrent2D(
        grid, model=model, Ds=D, sed_entrainment_func=closure,
        hindered_settling=hindered, hindered_n=4.0, no_erosion=False,
        bedload_transport=False, water_entrainment=False, water_detrainment=False,
    )


@pytest.mark.parametrize("closure", ES_FUNCTIONS)
@pytest.mark.parametrize("model", ["3eq", "4eq"])
def test_forward_steps(closure, model):
    tc = make_model(closure, True, model)
    for _ in range(4):
        tc.run_one_step(0.25)
    assert np.isfinite(tc.h).all() and np.isfinite(tc.Ch_i).all()
    assert np.isfinite(tc.bed_thick_i).all()
    assert np.max(tc.bed_thick_i) > 0
    assert tc.bed_thick_i.shape[0] == 5


@pytest.mark.parametrize("closure", ES_FUNCTIONS)
@pytest.mark.parametrize("hindered", [False, True])
def test_in_place_bed_exchange(closure, hindered):
    tc = make_model(closure, hindered)
    tc.run_one_step(0.05)
    nodes = tc.wet_nodes
    assert len(nodes) > 0
    tc.dt_local = 0.2
    tc.ustar2_node[nodes] = 0.02**2
    h = np.full_like(tc.h, 3.0)
    speed = np.full_like(tc.h, 1.2)
    ch = np.full_like(tc.Ch_i, 0.03)
    before = ch[:, nodes].copy()
    bed = tc.bed_thick_i.copy()
    bed_before = bed[:, nodes].copy()
    fractions = tc.bed_active_layer[:, nodes].copy()
    expected_es = get_es(tc.R, tc.g, tc.Ds, tc.nu, np.full(len(nodes), 0.02),
                         closure, depth=h[nodes], speed=speed[nodes])
    pickup = tc.ws * fractions * expected_es
    factor = (1.0 - tc.r0 * before.sum(axis=0) / h[nodes])**4 if hindered else 1.
    expected = (before + tc.dt_local * pickup) / (
        1 + tc.dt_local * tc.ws * tc.r0 * factor / (h[nodes] + 1e-7))
    ws_before = tc.ws.copy()
    tc.calc_deposition(h, ch, tc.u_node, tc.v_node, tc.eta.copy(), bed, speed,
                       out_Ch_i=ch, out_bed_thick_i=bed)
    np.testing.assert_allclose(ch[:, nodes], expected, rtol=1e-13)
    np.testing.assert_allclose((bed - tc.bed_thick_i)[:, nodes], before - expected,
                               atol=5e-16)
    np.testing.assert_array_equal(tc.ws, ws_before)
    np.testing.assert_allclose(ch[:, nodes] + bed[:, nodes], before + bed_before)


def test_reference_values_and_thresholds():
    ws = get_ws(R, G, D, NU)
    shear = np.array([0., 0.12])
    depth = np.array([1., 3.])
    speed = np.array([0., 2.])
    dstar = D * (R * G / NU**2)**(1/3)
    critical = R*G*D * (0.30/(1 + 1.2*dstar) + 0.055*(1 - np.exp(-0.02*dstar)))
    excess = np.maximum(shear[1]**2 - critical, 0)
    def evaluate(name, **kwargs):
        result = np.empty((5, 2))
        assert get_es(R, G, D, NU, shear, name, result,
                      depth=depth, speed=speed, **kwargs) is result
        np.testing.assert_array_equal(result[:, 0], 0)
        return result[:, 1]

    np.testing.assert_allclose(evaluate("deleeuw25"),
        4.74e-4 * (shear[1]/ws)**1.77 * (2/np.sqrt(3*G))**1.18)
    np.testing.assert_allclose(evaluate("dorrell18") * ws,
        13.2 * excess**1.5 / (R*G*3))
    single = get_es(R,G,D[0],NU,shear,"dorrell18",depth=depth)[0,1] * ws[0]
    assert single == pytest.approx(4.9 * excess[0]**1.5 / (R*G*3))
    raw = 0.015 * D / 0.03 * (excess/critical)**1.5 / dstar**0.3
    np.testing.assert_allclose(evaluate("van_rijn84", van_rijn_exchange_fraction=0.01), raw)
    np.testing.assert_allclose(evaluate("van_rijn84"), raw * (9/99)**(ws/(0.4*shear[1])))


def test_unphysical_near_bed_fraction_reports_wet_node():
    tc = make_model("dorrell18", True)
    tc.run_one_step(0.05)
    h = np.full_like(tc.h, 2.0)
    ch = np.full_like(tc.Ch_i, 0.4)
    with pytest.raises(ValueError, match=f"at node {tc.wet_nodes[0]} during settling"):
        tc.calc_deposition(h, ch, tc.u_node, tc.v_node, tc.eta.copy(),
                           tc.bed_thick_i.copy(), tc.U_node)
