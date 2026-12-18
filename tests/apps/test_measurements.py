"""Tests for pySC/apps/measurements.py — public API: orbit_correction, measure_bba, measure_ORM, measure_dispersion."""

import pytest
import numpy as np

from pySC.apps.measurements import orbit_correction, measure_bba, measure_ORM, measure_dispersion
from pySC.apps.response_matrix import ResponseMatrix
from pySC.apps.codes import BBACode, ResponseCode, DispersionCode
from pySC.utils.file_tools import h5_to_dict


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_rm(n_bpms=5, n_corr=4):
    """Build a small ResponseMatrix for orbit correction tests."""
    n_out = 2 * n_bpms  # H + V BPM readings
    rng = np.random.default_rng(42)
    matrix = rng.standard_normal((n_out, n_corr))
    input_names = [f"CH{i}" for i in range(n_corr // 2)] + [f"CV{i}" for i in range(n_corr // 2)]
    output_names = [f"BPM{i}_H" for i in range(n_bpms)] + [f"BPM{i}_V" for i in range(n_bpms)]
    input_planes = ["H"] * (n_corr // 2) + ["V"] * (n_corr // 2)
    output_planes = ["H"] * n_bpms + ["V"] * n_bpms
    return ResponseMatrix(
        matrix=matrix,
        input_names=input_names,
        output_names=output_names,
        input_planes=input_planes,
        output_planes=output_planes,
    )


def _bba_config():
    """Minimal BBA config dict for measure_bba."""
    return {
        'QUAD': 'Q1',
        'HCORR': 'CH0',
        'HCORR_delta': 1e-4,
        'QUAD_dk_H': 0.05,
        'VCORR': 'CV0',
        'VCORR_delta': 1e-4,
        'QUAD_dk_V': 0.05,
        'QUAD_is_skew': False,
        'number': 0,
    }


# ---------------------------------------------------------------------------
# orbit_correction tests
# ---------------------------------------------------------------------------

class TestOrbitCorrection:
    @pytest.mark.regression
    def test_applies_orbit_correction_with_rf(self, mock_interface):
        """Solve and apply an orbit error requiring both correctors and RF."""
        iface = mock_interface(n_bpms=2)
        rm = ResponseMatrix(
            matrix=np.array([[1., 0.], [0., 0.], [0., 1.], [0., 0.]]),
            input_names=['CH0', 'CV0'],
            input_planes=['H', 'V'],
            output_planes=['H', 'H', 'V', 'V'],
            rf_response=np.array([0., 1e-5, 0., 0.]),
            rf_weight=1e5,
        )
        iface.set_many({'CH0': 0.01, 'CV0': -0.02})
        initial_frequency = iface.get_rf_main_frequency()
        iface._orbit_x = np.array([0.001, 0.002])
        iface._orbit_y = np.array([-0.003, 0.0])

        trims = orbit_correction(iface, rm, rf=True, apply=True)

        assert trims == pytest.approx({'CH0': -0.001, 'CV0': 0.003, 'rf': -200.0})
        assert iface.get_many(rm.input_names) == pytest.approx({'CH0': 0.009, 'CV0': -0.017})
        assert iface.get_rf_main_frequency() == pytest.approx(initial_frequency - 200.0, abs=1e-6, rel=0)

    def test_computes_trims(self, mock_interface):
        """orbit_correction returns a dict of finite corrector trims."""
        iface = mock_interface(n_bpms=5)
        iface._orbit_x = np.array([0.001, -0.002, 0.003, -0.001, 0.002])
        rm = _make_rm()
        trims = orbit_correction(iface, rm)
        assert isinstance(trims, dict)
        assert len(trims) > 0, "Expected non-empty trims dict"
        assert all(np.isfinite(v) for v in trims.values()), "All trim values should be finite"

    def test_apply_false(self, mock_interface):
        """apply=False does not modify setpoints."""
        iface = mock_interface(n_bpms=5)
        rm = _make_rm()
        # Record all setpoints
        sp_before = dict(iface._setpoints)
        orbit_correction(iface, rm, apply=False)
        assert iface._setpoints == sp_before

    def test_apply_true(self, mock_interface):
        """apply=True updates corrector setpoints."""
        iface = mock_interface(n_bpms=5)
        # Give it a non-zero orbit to correct
        iface._orbit_x = np.array([0.001, -0.002, 0.003, -0.001, 0.002])
        rm = _make_rm()
        orbit_correction(iface, rm, apply=True)
        # At least one corrector should have a setpoint now
        assert len(iface._setpoints) > 0

    def test_with_reference(self, mock_interface):
        """Reference orbit is subtracted before solving."""
        iface = mock_interface(n_bpms=5)
        iface._orbit_x = np.array([0.001, 0.002, 0.003, 0.004, 0.005])
        rm = _make_rm()
        ref = np.concatenate([iface._orbit_x, iface._orbit_y])
        # With reference == orbit, the residual is zero → trims ≈ 0
        trims = orbit_correction(iface, rm, reference=ref)
        for v in trims.values():
            assert abs(v) < 1e-12

    def test_with_rf(self, mock_interface):
        """rf=True returns n_inputs+1 trims including RF frequency."""
        iface = mock_interface(n_bpms=5)
        iface._orbit_x = np.ones(5) * 0.001
        rm = _make_rm()
        # Need rf_response set
        rm.rf_response = np.ones(rm._n_outputs) * 1e-3
        trims = orbit_correction(iface, rm, rf=True)
        assert 'rf' in trims


# ---------------------------------------------------------------------------
# measure_bba tests
# ---------------------------------------------------------------------------

class TestMeasureBBA:
    def test_yields_codes(self, mock_interface, tmp_path):
        """Generator yields (code, measurement) tuples."""
        iface = mock_interface(n_bpms=5)
        config = _bba_config()
        results = list(measure_bba(iface, 'BPM0', config, skip_save=True))
        assert len(results) > 0
        for code, meas in results:
            assert isinstance(code, BBACode)

    def test_config_validation(self, mock_interface):
        """Missing config keys raise AssertionError."""
        iface = mock_interface(n_bpms=5)
        bad_config = {'QUAD': 'Q1'}  # missing required keys
        with pytest.raises(AssertionError):
            list(measure_bba(iface, 'BPM0', bad_config, skip_save=True))

    def test_accepts_magnet_type_config(self, mock_interface):
        """New BBA config format uses magnet_type instead of QUAD_is_skew."""
        iface = mock_interface(n_bpms=5)
        config = _bba_config()
        del config['QUAD_is_skew']
        config['magnet_type'] = 'normal_sextupole'

        results = list(measure_bba(iface, 'BPM0', config, skip_save=True))

        _, measurement = results[-1]
        assert measurement.magnet_type == 'normal_sextupole'
        assert measurement.H_data.magnet_type == 'normal_sextupole'

    def test_deprecated_quad_is_skew_config_sets_magnet_type(self, mock_interface):
        """Old QUAD_is_skew config remains backward compatible."""
        iface = mock_interface(n_bpms=5)
        config = _bba_config()
        config['QUAD_is_skew'] = True

        results = list(measure_bba(iface, 'BPM0', config, skip_save=True))

        _, measurement = results[-1]
        assert measurement.magnet_type == 'skew_quadrupole'
        assert measurement.H_data.magnet_type == 'skew_quadrupole'

    def test_measure_bba_hv_saves_data(self, mock_interface, tmp_path):
        """HV BBA measurement saves one HDF5 file with split corrector data."""
        iface = mock_interface(n_bpms=5)
        config = _bba_config()
        del config['QUAD_is_skew']
        config['magnet_type'] = 'normal_quadrupole'

        results = list(measure_bba(
            iface,
            'BPM0',
            config,
            skip_save=False,
            folder_to_save=tmp_path,
            plane='HV',
            skip_cycle=True,
        ))

        codes = [code for code, _ in results]
        files = list(tmp_path.glob('BBA_BPM0_HV_*.h5'))

        assert BBACode.HYSTERESIS not in codes
        assert BBACode.HYSTERESIS_DONE not in codes
        assert BBACode.HORIZONTAL_VERTICAL_DONE in codes
        assert len(files) == 1

        saved_data = h5_to_dict(files[0])
        assert saved_data['plane'] == 'HV'
        assert tuple(saved_data['corrector']) == (b'CH0', b'CV0')
        np.testing.assert_allclose(saved_data['dk0l'], [1e-4, 1e-4])
        np.testing.assert_allclose(saved_data['initial_k0l'], [0.0, 0.0])


# ---------------------------------------------------------------------------
# measure_ORM tests
# ---------------------------------------------------------------------------

class TestMeasureORM:
    def test_yields_codes(self, mock_interface):
        """Generator yields ResponseCode tuples."""
        iface = mock_interface(n_bpms=5)
        correctors = ['CH0', 'CH1']
        results = list(measure_ORM(iface, correctors, delta=1e-4, skip_save=True))
        assert len(results) > 0
        for code, meas in results:
            assert isinstance(code, ResponseCode)


# ---------------------------------------------------------------------------
# measure_dispersion tests
# ---------------------------------------------------------------------------

class TestMeasureDispersion:
    def test_yields_codes(self, mock_interface):
        """Generator yields DispersionCode tuples."""
        iface = mock_interface(n_bpms=5)
        results = list(measure_dispersion(iface, delta=100.0, skip_save=True))
        assert len(results) > 0
        for code, meas in results:
            assert isinstance(code, DispersionCode)

class TestSolver:
    def test_with_external_solver(self, mock_interface):
        """orbit_correction supports method='solver' with external solver."""
        iface = mock_interface(n_bpms=5)
        iface._orbit_x = np.array([0.001, -0.002, 0.003, -0.001, 0.002])
        rm = _make_rm()

        class Solver:
            def fit(self, X, y):
                coef, *_ = np.linalg.lstsq(X, y, rcond=None)
                self.coef_ = coef

        trims = orbit_correction(iface, rm, method='solver', solver=Solver())

        assert isinstance(trims, dict)
        assert len(trims) > 0
        assert all(np.isfinite(v) for v in trims.values())

    def test_with_solver_and_rf(self, mock_interface):
        """solver works together with rf=True."""
        iface = mock_interface(n_bpms=5)
        iface._orbit_x = np.ones(5) * 0.001
        rm = _make_rm()

        rm.rf_response = np.ones(rm._n_outputs) * 1e-3

        class Solver:
            def fit(self, X, y):
                coef, *_ = np.linalg.lstsq(X, y, rcond=None)
                self.coef_ = coef

        trims = orbit_correction(iface, rm, method='solver', solver=Solver(), rf=True)

        assert 'rf' in trims
