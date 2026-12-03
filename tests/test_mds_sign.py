"""SNR is received power minus the noise floor (MDS): SNR = ERP - path_loss - MDS.

A signal received at the MDS has an SNR of 0 dB.  The code previously added ``mds_dbw``, giving an SNR hundreds of
dB too low for a physical (negative dBW) noise floor.
"""
import numpy as np
import pytest

from ewgeo.prop.model import get_free_space_path_loss
from ewgeo.utils.snr import compute_snr_per_sensor

FREQ_HZ = 10e9
TX_HT_M = 2.0
RX_HT_M = 9144.0


# ===========================================================================
# 1. MDS sign
# ===========================================================================

def test_snr_is_zero_db_when_the_signal_arrives_at_the_mds():
    f, r, mds = 1e9, 1000.0, -120.0
    loss = float(get_free_space_path_loss(r, f, include_atm_loss=False))
    erp = mds + loss                                          # received power == MDS
    snr = compute_snr_per_sensor(np.array([[r], [0.0]]), np.array([0.0, 0.0]), erp, mds, f)
    assert snr[0] == pytest.approx(0.0, abs=1e-9)


def test_snr_is_received_power_minus_the_noise_floor():
    f, r = 1e9, 1000.0
    loss = float(get_free_space_path_loss(r, f, include_atm_loss=False))
    snr = compute_snr_per_sensor(np.array([[r], [0.0]]), np.array([0.0, 0.0]), 30.0, -120.0, f)
    assert snr[0] == pytest.approx(30.0 - loss + 120.0, abs=1e-9)      # about +58 dB, not -182 dB
    assert snr[0] > 0


def test_raising_the_noise_floor_lowers_the_snr_one_for_one():
    x, src = np.array([[1000.0], [0.0]]), np.array([0.0, 0.0])
    low = compute_snr_per_sensor(x, src, 30.0, -120.0, 1e9)
    high = compute_snr_per_sensor(x, src, 30.0, -100.0, 1e9)           # a worse (higher) noise floor
    assert (low - high)[0] == pytest.approx(20.0, abs=1e-9)


def test_more_erp_raises_the_snr_and_more_range_lowers_it():
    src = np.array([0.0, 0.0])
    near, far = np.array([[1e3], [0.0]]), np.array([[1e4], [0.0]])
    assert compute_snr_per_sensor(near, src, 30.0, -120.0, 1e9)[0] > compute_snr_per_sensor(far, src, 30.0, -120.0, 1e9)[0]
    assert compute_snr_per_sensor(near, src, 40.0, -120.0, 1e9)[0] > compute_snr_per_sensor(near, src, 30.0, -120.0, 1e9)[0]
