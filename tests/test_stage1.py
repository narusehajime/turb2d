"""Regression tests for topography, front transfer and positivity."""
import numpy as np
import pytest
from landlab import RasterModelGrid
from turb2d import TurbidityCurrent2D, create_init_flow_region
from turb2d.gridutils import adjust_negative_values

def model(z, h, grid):
    grid.add_field('topographic__elevation', z.copy(), at='node')
    create_init_flow_region(grid, [0.], 0., 0., (0., 0.))
    grid.at_node['flow__depth'][:] = h
    grid.at_node['flow__sediment_concentration_0'][:] = .015*(h > 0.)
    grid.at_node['flow__sediment_concentration_total'][:] = .015*(h > 0.)
    return TurbidityCurrent2D(grid, model='3eq', Ds=[1e-4], h_w=.001, Ch_w=1.e-7,
                              suspension=False, water_entrainment=False, water_detrainment=False,
                              no_erosion=True, bedload_transport=False)

@pytest.mark.parametrize('dx', [2.5, 5., 10.])
def test_quiescent_basin(dx):
    grid = RasterModelGrid((53, 61), xy_spacing=dx)
    z = .5*((grid.x_of_node-30*dx)**2+(grid.y_of_node-26*dx)**2)/42.5**2
    h = np.maximum(.5-z, 0.)
    tc = model(z, h, grid)
    for _ in range(3):
        tc.run_one_step(1.)
        assert np.max(np.hypot(tc.u,tc.v)) < 1.e-12
        np.testing.assert_allclose(tc.h, h, atol=1.e-12, rtol=0)
        np.testing.assert_allclose(tc.Ch, h*.015, atol=1.e-12, rtol=0)
        assert np.all(tc.h[h==0]==0.)

def test_open_and_closed_margin_in_same_release():
    g = RasterModelGrid((33, 33), xy_spacing=5.)
    x,y = g.x_of_node, g.y_of_node
    z = np.where(x>=100., 1., 0.)
    h = np.where((x>=65.) & (x<100.) & (y>=50.) & (y<=110.), .4, 0.)
    tc = model(z, h, g)
    for _ in range(3):
        tc.run_one_step(.5)
        assert not np.any(tc.h[x>=100.])
        assert not np.any(tc.Ch[x>=100.])
        assert np.max(tc.h[x<65.]) > 0
        assert np.all(tc.jameson.eps_link[tc.blocked_links] == 0)

def test_deficits_and_closed_donors():
    # Two conflicting requests share donor 2. Node 5 is outside the active set.
    v = np.array([1., -.4, .1, -.4, 1., 7.])
    ids = np.arange(5)
    plus = np.array([1,2,3,4,5,5])
    minus = np.array([0,0,1,2,3,4])
    same = np.arange(6)
    fixed = adjust_negative_values(v,ids,plus,minus,same,same)
    assert np.all(fixed>=0.)
    np.testing.assert_allclose(fixed.sum(),v.sum(),atol=1e-14)
    np.testing.assert_allclose(fixed[:5],fixed[:5][::-1],atol=1e-14)
    assert fixed[5] == 7.
    v = np.array([.5,-1.e-25,0.,0.,0.,7.])
    adjust_negative_values(v,ids,plus,minus,same,same,out_f=v)
    np.testing.assert_array_equal(v,[.5,0.,0.,0.,0.,7.])
    v = np.array([.5,-1.e-6,0.,0.,0.,7.])
    fixed = adjust_negative_values(v,ids,plus,minus,same,same)
    np.testing.assert_array_equal(fixed,[.5-1.e-6,0.,0.,0.,0.,7.])
    fixed = adjust_negative_values(v,ids,plus,same,same,same)
    np.testing.assert_array_equal(fixed,[.5,0.,0.,0.,0.,7.])
