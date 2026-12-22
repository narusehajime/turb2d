"""Regression checks for the 1.0.1 mixing and momentum-based run-up rules."""
from types import SimpleNamespace

import numpy as np
import pytest

from turb2d import TurbidityCurrent2D
from turb2d.wetdry import _passable_front


def test_mixing_uses_link_friction_velocity():
    tc = SimpleNamespace(karman=0.4, Cf_link=np.array([0.004, 0.01, 0.09]))
    h = np.array([2., 1., 3.])
    u = np.array([0., 3., 4.])
    v = np.array([0., 4., 3.])
    out = np.full_like(h, np.nan)
    TurbidityCurrent2D.calc_nu_t(tc, u, v, h, out=out)
    np.testing.assert_allclose(out, 0.4 * h * np.array([0., 0.5, 1.5]) / 6.)


@pytest.mark.parametrize('axis', [0, 1])
def test_front_overflow_and_inertia(axis):
    idx = np.arange(3)
    back = idx - 1
    incoming = np.array([0., 0.])
    tc = SimpleNamespace(h=np.array([1., 1., 0.]), eta=np.array([0., 0., 1.5]),
                         node_west=back, node_east=idx+1, west_link_at_node=back,
                         east_link_at_node=idx, node_north=idx+1, node_south=back,
                         north_link_at_node=idx, south_link_at_node=back,
                         u=incoming, v=incoming, R=1., g=10., Ch=np.array([.1, .1, 0.]))
    wet = np.array([True, True, False])

    def evaluate():
        return _passable_front(tc, wet, idx[1:2], idx[2:3], idx[1:2],
                               np.ones(1, dtype=int), axis)

    assert evaluate()[6].tolist() == [1]
    incoming[0] = 2.
    np.testing.assert_allclose(evaluate()[5], [np.sqrt(3.)])
    wet[0] = False
    assert evaluate()[6].tolist() == [1]
    tc.eta[-1] = -3.
    np.testing.assert_allclose(evaluate()[4], [1.])
    tc.eta[-1] = 0.6
    tc.h[-1] = 0.1
    np.testing.assert_allclose(evaluate()[4], [.3])
