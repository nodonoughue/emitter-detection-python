"""``get_path_loss`` with atmospheric absorption broadcasts over any number of links.

It previously built its atmosphere from the unique transmitter/receiver heights and failed unless the number of links
happened to equal the number of unique heights.
"""
import numpy as np
import pytest

from ewgeo.atm import model as atm_model
from ewgeo.atm import reference as atm_ref
from ewgeo.prop.model import get_path_loss
from ewgeo.utils.snr import compute_snr_per_sensor

FREQ_HZ = 10e9
TX_HT_M = 2.0
RX_HT_M = 9144.0


# ===========================================================================
# 3. Atmospheric loss over several links
# ===========================================================================

def _mid_height_atm_loss(range_m, tx_ht, rx_ht, f=FREQ_HZ):
    atmosphere = atm_ref.get_standard_atmosphere(0.5 * (tx_ht + rx_ht))
    return atm_model.calc_atm_loss(f, gas_path_len_m=range_m, atmosphere=atmosphere)


@pytest.mark.parametrize("n", [1, 2, 3, 7, 50])
def test_path_loss_with_atmosphere_broadcasts_over_any_number_of_links(n):
    r = np.linspace(20e3, 125e3, n)
    loss = np.atleast_1d(get_path_loss(r, FREQ_HZ, TX_HT_M, RX_HT_M))
    assert loss.shape == (n,)
    assert np.all(np.isfinite(loss))


def test_array_result_equals_one_scalar_call_per_link():
    r = np.array([20e3, 45e3, 80e3, 125e3])
    together = np.atleast_1d(get_path_loss(r, FREQ_HZ, TX_HT_M, RX_HT_M))
    apart = np.array([float(get_path_loss(ri, FREQ_HZ, TX_HT_M, RX_HT_M)) for ri in r])
    np.testing.assert_allclose(together, apart, rtol=1e-12)


def test_atmospheric_loss_is_the_standard_atmosphere_at_the_mean_link_height():
    r = np.array([30e3, 90e3, 125e3])
    with_atm = np.atleast_1d(get_path_loss(r, FREQ_HZ, TX_HT_M, RX_HT_M, include_atm_loss=True))
    without = np.atleast_1d(get_path_loss(r, FREQ_HZ, TX_HT_M, RX_HT_M, include_atm_loss=False))
    np.testing.assert_allclose(with_atm - without, _mid_height_atm_loss(r, TX_HT_M, RX_HT_M), rtol=1e-12)
    assert np.all(with_atm - without > 0)                                # absorption only ever adds loss


def test_atmospheric_loss_grows_with_range():
    r = np.array([10e3, 50e3, 100e3])
    extra = np.atleast_1d(get_path_loss(r, FREQ_HZ, TX_HT_M, RX_HT_M)) - \
        np.atleast_1d(get_path_loss(r, FREQ_HZ, TX_HT_M, RX_HT_M, include_atm_loss=False))
    assert np.all(np.diff(extra) > 0)


def test_receiver_heights_may_differ_per_link():
    r = np.array([30e3, 60e3, 90e3])
    rx = np.array([3000.0, 9000.0, 12000.0])
    together = np.atleast_1d(get_path_loss(r, FREQ_HZ, TX_HT_M, rx))
    apart = np.array([float(get_path_loss(r[i], FREQ_HZ, TX_HT_M, rx[i])) for i in range(3)])
    np.testing.assert_allclose(together, apart, rtol=1e-12)


def test_an_explicit_atmosphere_is_used_as_given():
    r = np.array([30e3, 60e3, 90e3])
    atmosphere = atm_ref.get_standard_atmosphere(0)
    with_atm = np.atleast_1d(get_path_loss(r, FREQ_HZ, TX_HT_M, RX_HT_M, atmosphere=atmosphere))
    without = np.atleast_1d(get_path_loss(r, FREQ_HZ, TX_HT_M, RX_HT_M, include_atm_loss=False))
    np.testing.assert_allclose(with_atm - without, atm_model.calc_atm_loss(FREQ_HZ, gas_path_len_m=r, atmosphere=atmosphere),
                               rtol=1e-12)


def test_atmosphere_flag_off_is_unchanged():
    r = np.array([30e3, 60e3, 90e3])
    off = np.atleast_1d(get_path_loss(r, FREQ_HZ, TX_HT_M, RX_HT_M, include_atm_loss=False))
    assert off.shape == (3,)


@pytest.mark.parametrize("n", [1, 2, 3, 7])
def test_snr_for_several_sensors_at_one_altitude_uses_the_default_atmosphere(n):
    rng = 125e3 - 15e3 * np.arange(n)
    x = np.stack([-rng, np.zeros(n), np.full(n, RX_HT_M)])
    src = np.array([0.0, 0.0, TX_HT_M])
    snr = compute_snr_per_sensor(x, src, 50.0, -100.0, FREQ_HZ, coord_system='enu')
    assert snr.shape == (n,) and np.all(np.isfinite(snr))
    one_by_one = np.array([compute_snr_per_sensor(x[:, [i]], src, 50.0, -100.0, FREQ_HZ, coord_system='enu')[0]
                           for i in range(n)])
    np.testing.assert_allclose(snr, one_by_one, rtol=1e-12)
    off = compute_snr_per_sensor(x, src, 50.0, -100.0, FREQ_HZ, coord_system='enu', include_atm_loss=False)
    assert np.all(snr < off)                                           # absorption lowers the SNR


def test_snr_is_physically_plausible_for_an_airborne_receiver():
    """50 dBW emitter, -100 dBW noise floor, 125 km to an aircraft at 9 km: tens of dB, not hundreds below zero."""
    x = np.array([[-125e3], [0.0], [RX_HT_M]])
    snr = compute_snr_per_sensor(x, np.array([0.0, 0.0, TX_HT_M]), 50.0, -100.0, FREQ_HZ, coord_system='enu')
    assert -20.0 < snr[0] < 60.0
