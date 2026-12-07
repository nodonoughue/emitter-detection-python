"""``toa_error_cross_corr`` returns a variance in s^2: the cross-correlation bound
1 / (8 pi^2 B_rms^2 * SNR * B * T).  It previously returned 1 / (8 pi SNR B T B_rms), which has units of seconds.
"""
import numpy as np
import pytest

from ewgeo.tdoa import model as tdoa_model
from ewgeo.utils.snr import compute_snr_per_sensor
from ewgeo.utils.unit_conversions import db_to_lin

FREQ_HZ = 10e9


# ===========================================================================
# 2. TOA variance units
# ===========================================================================

B_HZ, T_S = 10e6, 1e-6
B_RMS_HZ = B_HZ / np.sqrt(3.0)


def test_toa_error_is_the_cross_correlation_bound():
    for snr_db in (0.0, 10.0, 25.0):
        expected = 1.0 / (8.0 * np.pi ** 2 * B_RMS_HZ ** 2 * db_to_lin(snr_db) * B_HZ * T_S)
        assert tdoa_model.toa_error_cross_corr(snr_db, B_HZ, T_S, B_RMS_HZ) == pytest.approx(expected, rel=1e-12)


def test_toa_error_has_units_of_seconds_squared():
    """Scaling every frequency by k and every time by 1/k must scale a variance in s^2 by 1/k^2."""
    k = 7.0
    base = tdoa_model.toa_error_cross_corr(10.0, B_HZ, T_S, B_RMS_HZ)
    scaled = tdoa_model.toa_error_cross_corr(10.0, B_HZ * k, T_S / k, B_RMS_HZ * k)
    assert scaled == pytest.approx(base / k ** 2, rel=1e-12)


def test_toa_error_typical_values_are_nanoseconds_not_microseconds():
    sigma_s = np.sqrt(tdoa_model.toa_error_cross_corr(10.0, B_HZ, T_S, B_RMS_HZ))
    assert 1.5e-9 < sigma_s < 2.5e-9                                   # about 1.95 ns (B_RMS = B/sqrt(3)), not 11.7 us


def test_toa_error_scaling_laws():
    base = tdoa_model.toa_error_cross_corr(10.0, B_HZ, T_S, B_RMS_HZ)
    assert tdoa_model.toa_error_cross_corr(20.0, B_HZ, T_S, B_RMS_HZ) == pytest.approx(base / 10.0, rel=1e-12)   # 1 / SNR
    assert tdoa_model.toa_error_cross_corr(10.0, B_HZ, 2 * T_S, B_RMS_HZ) == pytest.approx(base / 2.0, rel=1e-12)  # 1 / T
    assert tdoa_model.toa_error_cross_corr(10.0, B_HZ, T_S, 2 * B_RMS_HZ) == pytest.approx(base / 4.0, rel=1e-12)  # 1 / B_rms^2


def test_toa_cov_from_snr_uses_the_corrected_variance():
    x = np.array([[0.0, 4000.0], [0.0, 0.0], [9000.0, 9000.0]])
    src = np.array([500.0, 300.0, 2.0])
    cov = tdoa_model.tdoa_cov_from_snr(x, src, 50.0, -100.0, FREQ_HZ, B_HZ, T_S, coord_system='enu')
    snr_db = compute_snr_per_sensor(x, src, 50.0, -100.0, FREQ_HZ, coord_system='enu')
    expected = [tdoa_model.toa_error_cross_corr(s, B_HZ, T_S, B_RMS_HZ) for s in snr_db]
    np.testing.assert_allclose(np.diag(cov.cov), expected, rtol=1e-12)


def test_peak_detection_chips_and_seconds():
    snr_db = np.array([0.0, 10.0, 20.0])
    var_chips = tdoa_model.toa_error_peak_detection(snr_db)
    np.testing.assert_allclose(var_chips, 1.0 / (2.0 * 10 ** (snr_db / 10)), rtol=1e-12)   # chips^2
    chip_s = 1.0 / B_HZ
    np.testing.assert_allclose(tdoa_model.toa_error_peak_detection(snr_db, chip_s), var_chips * chip_s ** 2, rtol=1e-12)
    # 0 dB: sigma = 0.7071 chips
    assert np.sqrt(var_chips[0]) == pytest.approx(np.sqrt(0.5), rel=1e-12)
