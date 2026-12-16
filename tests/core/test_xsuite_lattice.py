"""Tests for pySC.core.xsuite_lattice: XSuiteLattice helpers."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.constants import c as clight

from pySC.core.xsuite_lattice import XSuiteLattice


class _FakeLine:
    """Minimal Xsuite line double exposing the twiss API used by XSuiteLattice."""

    def __init__(self, twiss):
        self._twiss = twiss

    def __len__(self):
        return len(self._twiss.s)

    def twiss(self, **kwargs):
        self.last_twiss_kwargs = kwargs
        return self._twiss


@pytest.mark.regression
@pytest.mark.parametrize('use_design', [False, True])
def test_xsuite_track_mean_chunked_detuned_rf(use_design):
    """An absolute-time RF cavity must see continuous turns across chunks."""
    xt = pytest.importorskip('xtrack')
    line = xt.Line(elements=[
        xt.Drift(length=100.0),
        xt.Cavity(voltage=1e5, frequency=clight / 100.0 + 1000.0,
                  absolute_time=1),
    ])
    line.particle_ref = xt.Particles(p0c=3e9, mass0=xt.ELECTRON_MASS_EV)
    line.build_tracker(compile=False)
    lattice = XSuiteLattice.model_construct(lattice_file='unused.json')
    lattice._ring = line
    lattice._design = line.copy()
    lattice._design.build_tracker(compile=False)
    bunch = np.zeros((1, 6))
    coordinates = ['x', 'px', 'y', 'py', 'tau', 'delta']
    expected = lattice.track(bunch, n_turns=15, use_design=use_design,
                             coordinates=coordinates).mean(axis=1)
    assert np.all(np.isfinite(expected))
    assert np.ptp(expected[-1]) > 1e-8

    for chunk_size in (10, 5):
        lattice.turns_per_chunk = chunk_size
        actual, transmission = lattice.track_mean(
            bunch, n_turns=15, use_design=use_design, coordinates=coordinates)
        # Rebuilding particles introduces roundoff in longitudinal coordinates.
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(transmission, np.ones(15))


def test_xsuite_get_twiss_exposes_chromatic_keys():
    """XSuiteLattice.get_twiss maps chromatic Twiss fields into pySC keys."""
    values = np.array([0.0, 1.0, 2.0])
    twiss_result = SimpleNamespace(
        qx=0.31,
        qy=0.32,
        qs=0.01,
        dqx=1.0,
        dqy=2.0,
        name=np.array(["e0", "e1", "e2"]),
        s=values,
        x=values + 0.1,
        px=values + 0.2,
        y=values + 0.3,
        py=values + 0.4,
        delta=values + 0.5,
        zeta=values + 0.6,
        betx=values + 10.0,
        bety=values + 20.0,
        alfx=values + 0.7,
        alfy=values + 0.8,
        mux=values + 0.9,
        muy=values + 1.0,
        dx=values + 1.1,
        dpx=values + 1.2,
        dy=values + 1.3,
        dpy=values + 1.4,
        wx_chrom=values + 1.5,
        bx_chrom=values + 1.6,
        ax_chrom=values + 1.7,
        wy_chrom=values + 1.8,
        by_chrom=values + 1.9,
        ay_chrom=values + 2.0,
        dmux=values + 2.1,
        dmuy=values + 2.2,
        ddx=values + 2.3,
    )
    line = _FakeLine(twiss_result)
    lattice = XSuiteLattice.model_construct(lattice_file="dummy.json", no_6d=False)
    lattice._design = line
    lattice._ring = line
    lattice.num_turns_search_t_rev = 5

    twiss = lattice.get_twiss(use_design=True)

    for key in [
        'wx_chrom', 'bx_chrom', 'ax_chrom',
        'wy_chrom', 'by_chrom', 'ay_chrom',
        'dmux', 'dmuy', 'ddx',
    ]:
        np.testing.assert_array_equal(twiss[key], getattr(twiss_result, key))


def test_xsuite_get_brho_uses_particle_ref_p0c():
    """get_Brho() returns particle_ref.p0c / c."""
    p0c = np.array([6.0e9])
    line = SimpleNamespace(particle_ref=SimpleNamespace(p0c=p0c))
    lattice = XSuiteLattice.model_construct(lattice_file="dummy.json", no_6d=False)
    lattice._design = line
    lattice._ring = line

    assert lattice.get_Brho(use_design=True) == pytest.approx(p0c[0] / clight)
