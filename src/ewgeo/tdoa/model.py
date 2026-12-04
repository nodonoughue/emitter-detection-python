import numpy as np
import numpy.typing as npt


from ewgeo.utils import parse_reference_sensor, broadcast_backwards
from ewgeo.utils.constants import speed_of_light
from ewgeo.utils.covariance import CovarianceMatrix
from ewgeo.utils.geo import calc_range, calc_range_diff
from ewgeo.utils.unit_conversions import db_to_lin


def measurement(x_sensor: npt.NDArray[np.float64],
                x_source: npt.NDArray[np.float64],
                ref_idx=None,
                bias: npt.NDArray[np.float64] | None=None)-> npt.NDArray[np.float64]:
    """
    Computes TDOA measurements and converts to range difference of arrival (by compensating for the speed of light).

    Ported from MATLAB Code

    Nicholas O'Donoughue
    11 March 2021

    :param x_sensor: nDim x nTDOA array of TDOA sensor positions
    :param x_source: nDim x n_source array of source positions
    :param ref_idx: Scalar index of reference sensor, or nDim x nPair matrix of sensor pairings for TDOA
    :param bias: (optional) nSensor x 1 vector of range bias terms [default=None]
    :return rdoa: nAoa + nTDOA + nFDOA - 2 x n_source array of range difference of arrival measurements
    """

    # Construct component measurements
    shp = np.shape(x_sensor)
    n_dim1 = shp[0] if len(shp) > 0 else 1
    n_sensor = shp[1] if len(shp) > 1 else 1
    shp = np.shape(x_source)
    n_dim2 = shp[0] if len(shp) > 0 else 1
    n_source = shp[1] if len(shp) > 1 else 1
    if n_dim1 != n_dim2:
        raise TypeError('First dimension of all inputs must match')

    # Make sure that x_source is 2D
    # We could use np.atleast_2d, but that will add the new dimension at the start, not the end
    if len(x_source.shape) == 1:
        x_source = x_source[:, np.newaxis]

    # Parse sensor pairs
    test_idx_vec, ref_idx_vec = parse_reference_sensor(ref_idx, n_sensor)

    # Compute range from each source to each sensor
    r = calc_range(x_sensor, x_source)  # (n_sensor, n_source)

    # Add bias
    if bias is not None:
        arrs, _ = broadcast_backwards([bias, r], start_dim=0, do_broadcast=True)
        bias, r = arrs

        r = r + bias

    # Compute range difference for each pair of sensors
    rdoa = r[test_idx_vec] - r[ref_idx_vec]  # (n_pair, n_source)

    return np.atleast_1d(rdoa.squeeze() if n_source == 1 else rdoa)


def jacobian(x_sensor: npt.ArrayLike,
             x_source: npt.ArrayLike,
             ref_idx=None):
    """
    # Returns the Jacobian matrix for a set of TDOA measurements.

    Ported from MATLAB Code

    Nicholas O'Donoughue
    11 March 2021

    :param x_sensor: nDim x nTDOA array of TDOA sensor positions
    :param x_source: nDim x n_source array of source positions
    :param ref_idx: Scalar index of reference sensor, or nDim x nPair matrix of sensor pairings for TDOA
    :return: n_dim x nMeasurement x n_source matrix of Jacobians, one for each candidate source position
    """

    # Parse inputs
    shp = np.shape(x_sensor)
    n_dim1 = shp[0] if len(shp) > 0 else 1
    n_sensor = shp[1] if len(shp) > 1 else 1
    shp = np.shape(x_source)
    n_dim2 = shp[0] if len(shp) > 0 else 1
    n_source = shp[1] if len(shp) > 1 else 1

    if n_dim1 != n_dim2:
        raise TypeError('Input variables must match along first dimension.')

    n_dim = n_dim1

    test_idx_vec, ref_idx_vec = parse_reference_sensor(ref_idx, n_sensor)

    # Compute the Offset Vectors
    dx = np.reshape(x_source, (n_dim, 1, n_source)) - np.reshape(x_sensor, (n_dim, n_sensor, 1))
    r = np.reshape(np.sqrt(np.sum(np.abs(dx) ** 2, axis=0)), (1, n_sensor, n_source))  # n_sensor x n_source

    # Remove any zero-range samples; replace with epsilon (a very-small value), to avoid a divide
    # by zero error
    mask = np.abs(r < 1e-10)
    r[mask] = 1e-10

    # Compute the Jacobians
    j = (dx[:, test_idx_vec, :] / r[:, test_idx_vec, :]) - (dx[:, ref_idx_vec, :] / r[:, ref_idx_vec, :])

    # Reshape
    num_measurements = test_idx_vec.size
    if n_source > 1:
        out_dims = (n_dim, num_measurements, n_source)
    else:
        out_dims = (n_dim, num_measurements)

    j = np.reshape(j, shape=out_dims)
    # j = np.delete(j, np.unique(ref_idx_vec), axis=1) # remove reference id b/c it is all zeros
    # not needed when parse_ref_sensors is fixed
    return j


def jacobian_uncertainty(x_sensor: npt.ArrayLike,
                         x_source: npt.ArrayLike,
                         ref_idx=None,
                         do_bias: bool=False,
                         do_pos_error: bool=False):
    """
    Returns the Jacobian matrix for a set of TDOA measurements in the presence of sensor
    uncertainty, in the form of measurement bias and/or sensor position errors..

    Ported from MATLAB Code

    Nicholas O'Donoughue
    30 April 2025

    :param x_sensor: nDim x nTDOA array of TDOA sensor positions
    :param x_source: nDim x n_source array of source positions
    :param ref_idx: Scalar index of reference sensor, or nDim x nPair matrix of sensor pairings for TDOA
    :param do_bias: if True, jacobian includes gradient w.r.t. measurement biases
    :param do_pos_error: if True, jacobian includes gradient w.r.t. sensor pos/vel errors
    :return: n_dim x nMeasurement x n_source matrix of Jacobians, one for each candidate source position
    """

    # Parse inputs
    shp = np.shape(x_sensor)
    n_dim1 = shp[0] if len(shp) > 0 else 1
    # n_sensor = shp[1] if len(shp) > 1 else 1
    shp = np.shape(x_source)
    n_dim2 = shp[0] if len(shp) > 0 else 1
    # n_source = shp[1] if len(shp) > 1 else 1

    if n_dim1 != n_dim2:
        raise TypeError('Input variables must match along first dimension.')

    # Make a dict with the args for all three gradient function calls
    jacob_args = {'x_sensor': x_sensor,
                  'x_source': x_source,
                  'ref_idx': ref_idx}

    # Gradient w.r.t source position
    j_source = grad_source(**jacob_args)
    j_list = [j_source]

    # Gradient w.r.t measurement biases
    if do_bias:
        j_bias = grad_bias(**jacob_args)
        j_list.append(j_bias)

    # Gradient w.r.t sensor position
    if do_pos_error:
        j_sensor_pos = grad_sensor_pos(**jacob_args)
        j_list.append(j_sensor_pos)

    # Combine component Jacobians
    j = np.concatenate(j_list, axis=0)

    return j


def log_likelihood(x_sensor: npt.ArrayLike,
                   zeta: npt.ArrayLike,
                   cov: CovarianceMatrix,
                   x_source: npt.ArrayLike,
                   ref_idx=None,
                   do_resample: bool=False,
                   variance_is_toa: bool=True,
                   bias: npt.ArrayLike | None=None):
    """
    Computes the Log Likelihood for TDOA sensor measurement, given the received range difference measurement vector
    zeta, covariance matrix cov, and set of candidate source positions x_source.

    Ported from MATLAB Code.

    Nicholas O'Donoughue
    11 March 2021

    :param x_sensor: nDim x nTDOA array of TDOA sensor positions
    :param zeta: Combined TDOA measurement vector (range difference)
    :param cov: measurement error covariance matrix
    :param x_source: Candidate source positions
    :param ref_idx: Scalar index of reference sensor, or nDim x nPair matrix of sensor pairings for TDOA
    :param do_resample: Boolean flag; if true the covariance matrix will be resampled, using ref_idx
    :param variance_is_toa: Boolean flag; if true then the input covariance matrix is in units of s^2; if false, then
    it is in m^2
    :param bias: sensor measurement biases
    :return ell: Log-likelihood evaluated at each position x_source.
    """

    if variance_is_toa:
        # Convert from TOA/TDOA to ROA/RDOA -- copy to a new object for sanity's sake
        cov = cov.multiply(speed_of_light ** 2, overwrite=False)

    if do_resample:
        cov = cov.resample(ref_idx=ref_idx)

    rho = measurement(x_sensor=x_sensor, x_source=x_source, ref_idx=ref_idx, bias=bias)
    arrs, _ = broadcast_backwards([rho, zeta], start_dim=0, do_broadcast=True)
    rho, zeta = arrs

    err = rho - zeta

    # Compute the scaled log likelihood
    # cov.solve_aca wants the measurement axis at the end; we've got it at the start. move it
    ell = - cov.solve_aca(np.moveaxis(err, source=0, destination=-1))

    return ell


def error(x_sensor: npt.ArrayLike,
          cov: CovarianceMatrix,
          x_source: npt.ArrayLike,
          x_max: npt.ArrayLike,
          num_pts: npt.ArrayLike,
          ref_idx=None,
          do_resample=False,
          variance_is_toa=True):
    """
    Construct a 2-D field from -x_max to +x_max, using numPts in each
    dimension.  For each point, compute the TDOA solution for each sensor
    against the reference (the first sensor), and compare to the TDOA
    solution from the true emitter position.

    Ported from MATLAB Code.

    Nicholas O'Donoughue
    21 January 2021

    :param x_sensor: nDim x N matrix of sensor positions
    :param cov: N x N covariance matrix
    :param x_source: nDim x 1 matrix of true emitter position
    :param x_max: nDim x 1 (or scalar) vector of maximum offset from origin for plotting
    :param num_pts: Number of test points along each dimension
    :param ref_idx: Scalar index of reference sensor, or n_dim x n_pair matrix of sensor pairings
    :param do_resample: Boolean flag; if true the covariance matrix will be resampled, using ref_idx
    :param variance_is_toa: Boolean flag; if true then the input covariance matrix is in units of s^2; if false, then
    it is in m^2
    :return epsilon: 2-D plot of FDOA error
    :return x_vec:
    :return y_vec:
    """

    # Compute the True TDOA measurement
    # Compute true range rate difference measurements default condition is to
    # use the final sensor as the reference for all difference measurements.
    r = measurement(x_sensor, x_source, ref_idx)

    if variance_is_toa:
        # Convert from TOA/TDOA to ROA/RDOA
        cov = cov.multiply(speed_of_light ** 2, overwrite=False)

    if do_resample:
        cov = cov.resample(ref_idx=ref_idx)

    # Set up test points
    xx_vec = x_max.flatten()[:, np.newaxis] * np.reshape(np.linspace(start=-1, stop=1, num=num_pts), (1, num_pts))
    x_vec = xx_vec[0, :]
    y_vec = xx_vec[1, :]
    xx, yy = np.meshgrid(x_vec, y_vec)
    x_plot = np.vstack((xx.flatten(), yy.flatten()))  # 2 x numPts^2

    rr = measurement(x_sensor, x_plot, ref_idx)
    err = r[:, np.newaxis] - rr
    epsilon = cov.solve_aca(err.T)

    return epsilon


def toa_error_peak_detection(snr: npt.ArrayLike,
                             chip_s: npt.ArrayLike | None = None):
    """
    Computes the error in time of arrival estimation for a peak detection 
    algorithm, based on input SNR:  sigma^2 = 1 / (2 * SNR_lin).

    The time delay in this expression is measured in chips, so the variance is returned in chips^2 unless the
    chip duration is supplied (textbook Eq. 11.40).
    
    Ported from MATLAB Code
    
    Nicholas O'Donoughue
    11 March 2021
    
    :param snr: Signal-to-Noise Ratio [dB]
    :param chip_s: Optional chip duration [s] (the inverse of the signal bandwidth).  If given, the variance is
                   converted to s^2.
    :return: expected time of arrival error variance [chips^2], or [s^2] if chip_s is provided
    """

    # Convert SNR to linear units
    snr_lin = db_to_lin(snr)

    # Compute Error
    var_chips = 1/(2*snr_lin)

    if chip_s is None:
        return var_chips

    return var_chips * np.asarray(chip_s) ** 2


def toa_error_cross_corr(snr: npt.ArrayLike,
                         bandwidth: npt.ArrayLike,
                         pulse_len: npt.ArrayLike,
                         bandwidth_rms: npt.ArrayLike | None=None):
    """
    Computes the timing error variance for a Cross-Correlation time of arrival
    estimator, given the input signal's bandwidth, pulse length, and RMS
    bandwidth.  This is the Cramer-Rao bound for the delay of a known waveform in white noise,

        var(tau) = 1 / (8 pi^2 * B_rms^2 * E/N0),   E/N0 = SNR * B * T

    where E/N0 is the signal energy over the noise power spectral density, so the variance has units of s^2.

    Ported from MATLAB Code

    Nicholas O'Donoughue
    11 March 2021

    :param snr: Signal-to-Noise ratio [dB]
    :param bandwidth: Input signal bandwidth [Hz]
    :param pulse_len: Length of the input signal [s]
    :param bandwidth_rms: RMS bandwidth of input signal [Hz]
    :return: Expected time of arrival error variance [s^2]
    """

    # Convert input SNR to linear units
    snr_lin = db_to_lin(snr)

    # Energy-to-noise-density ratio, E/N0 = SNR * B * T (dimensionless)
    energy_to_noise = snr_lin * bandwidth * pulse_len

    # Invert and apply the 8*pi^2*B_rms^2 scale factor (B_rms in Hz, so the result is in s^2)
    return 1/(8*np.pi**2*bandwidth_rms**2*energy_to_noise)


def tdoa_cov_from_snr(x_sensor: npt.ArrayLike,
                      x_source: npt.ArrayLike,
                      erp_dbw: float,
                      mds_dbw: float,
                      freq_hz: float,
                      bandwidth_hz: float,
                      pulse_len_s: float,
                      bandwidth_rms_hz: float | None = None,
                      coord_system: str | None = None,
                      enu_ref_lla: tuple | None = None) -> CovarianceMatrix:
    """
    Compute a diagonal per-sensor TOA covariance matrix from SNR-derived timing errors.

    For each sensor, the SNR is computed from the link budget and converted to a TOA
    variance via toa_error_cross_corr.  The result is an N×N diagonal CovarianceMatrix
    in seconds squared (TOA units).

    :param x_sensor: (n_dim, n_sensor) array of sensor positions [m]
    :param x_source: (n_dim,) source position [m]
    :param erp_dbw: Effective radiated power [dBW]
    :param mds_dbw: Minimum detectable signal / noise floor [dBW]
    :param freq_hz: Carrier frequency [Hz]
    :param bandwidth_hz: Signal bandwidth [Hz]
    :param pulse_len_s: Pulse length [s]
    :param bandwidth_rms_hz: RMS bandwidth [Hz]; defaults to bandwidth_hz / sqrt(3)
    :return: N×N diagonal CovarianceMatrix in TOA units [s²]
    """
    from ewgeo.utils.snr import compute_snr_per_sensor

    if bandwidth_rms_hz is None:
        bandwidth_rms_hz = bandwidth_hz / np.sqrt(3.0)

    snr_db = compute_snr_per_sensor(x_sensor=x_sensor, x_source=x_source,
                                    erp_dbw=erp_dbw, mds_dbw=mds_dbw, freq_hz=freq_hz,
                                    coord_system=coord_system, enu_ref_lla=enu_ref_lla)

    toa_variances = np.array([
        toa_error_cross_corr(snr_db[i], bandwidth_hz, pulse_len_s, bandwidth_rms_hz)
        for i in range(len(snr_db))
    ])

    return CovarianceMatrix(np.diag(toa_variances))


def draw_isochrone(x_ref: npt.NDArray[np.float64],
                   x_test: npt.NDArray[np.float64],
                   range_diff: npt.NDArray[np.float64],
                   num_pts: int,
                   max_ortho: float)-> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Finds the isochrone with the stated range difference from points x1
    and x2.  Generates an arc with 2*numPts-1 points, that spans up to
    maxOrtho distance from the intersection line of x1 and x2

    Ported from MATLAB Code.

    Nicholas O'Donoughue
    11 March 2021

    :param x_ref: Position of first sensor (Ndim x 1) [m]
    :param x_test: Position of second sensor (Ndim x 1) [m]
    :param range_diff: Desired range difference [m] (range to x_test minus range to x_ref)
    :param num_pts: Number of points to compute
    :param max_ortho: Maximum offset from line of sight between x1 and x2 [m]
    :return x_iso: First dimension of isochrone [m]
    :return y_iso: Second dimension of isochrone [m]
    """

    # This function is only defined for 2D inputs
    x_ref = x_ref[:2]
    x_test = x_test[:2]

    # Generate pointing vectors u and v in rotated coordinate space
    #  u = unit vector from x_test to x_ref
    #  v = unit vector orthogonal to u
    rot_mat = np.array(((0, 1), (-1, 0)))
    r = calc_range(x_ref, x_test)
    u = (x_test - x_ref) / r
    v = rot_mat.dot(u)
    x_proj = np.array([u, v])

    # Position of reference points in uv-space
    x_ref_uv = np.zeros(shape=(2, 1))  # test sensor position
    x_test_uv = np.array((r, 0))         # ref sensor position
    
    # Initialize isochrone positions in uv-space
    vv = np.linspace(0, max_ortho, num_pts)
    uu = np.zeros(np.shape(vv))
    uu[0] = (r - range_diff) / 2
    xuv = np.array([uu, vv])

    # Integrate over points, search for isochrone position
    max_iter = 10000
    max_err = r/1000  # isochrone position error should be .1% or less

    for i in np.arange(num_pts):
        if i == 0:
            # Ignore the first index; it's done
            continue

        # Initialize the search for the u position
        xuv[0, i] = xuv[0, i-1]  # Initialize the u-dimension with the estimate for the previous step
        offset = r
        num_iter = 1
        
        while abs(offset) > max_err and num_iter <= max_iter:
            num_iter += 1

            # Compute the current range difference
            this_rng_diff = calc_range_diff(x0=xuv[:, i], x1=x_ref_uv, x2=x_test_uv)

            # Offset is the difference between the current and desired
            # range difference
            offset = range_diff - this_rng_diff

            # Apply the offset directly to the u-dimension and repeat
            xuv[0, i] = xuv[0, i] - offset*.9

    # Isochrone is symmetric about u axis
    # Flip the u axis, flip and negate v
    xuv_mirror = [np.flipud(xuv[0, 1:]), -np.flipud(xuv[1, 1:])]
    xuv = np.concatenate((xuv_mirror, xuv), axis=1)

    # Convert to x/y space and re-center at origin
    iso = x_proj.dot(xuv) + x_ref[:, np.newaxis]
    x_iso = iso[0, :]
    y_iso = iso[1, :]

    return x_iso, y_iso


def grad_source(x_sensor: npt.ArrayLike, x_source: npt.ArrayLike, ref_idx=None):
    """
    Return the gradient of TDOA measurements, with sensor uncertainties, with respect to target position, x.
    Equation 6.27. The sensor uncertainties don't impact the gradient for TDOA, so this reduces to the previously
    defined Jacobian. This function is merely a wrapper for calls to tdoa.model.jacobian, with the optional argument
    'bias' ignored.

    Ported from MATLAB code.

    Nicholas O'Donoughue
    14 April 2025

    :param x_sensor:    TDOA sensor positions
    :param x_source:    Source positions
    :param ref_idx:     Reference index (optional)
    :return jacobian:   Jacobian matrix representing the desired gradient
    """
    # Sensor uncertainties don't impact the gradient with respect to target position; this is the same as the previously
    # defined function tdoa.model.jacobian.
    return jacobian(x_sensor=x_sensor, x_source=x_source, ref_idx=ref_idx)


def grad_bias(x_sensor: npt.ArrayLike, x_source: npt.ArrayLike, ref_idx=None):
    """
    Return the gradient of TDOA measurements, with sensor uncertainties, with respect to the unknown measurement bias
    terms, from equation 6.31.

    Ported from MATLAB code.

    Nicholas O'Donoughue
    14 April 2025

    :param x_sensor:    TDOA sensor positions
    :param x_source:    Source positions
    :param ref_idx:     Reference index (optional)
    :return jacobian:   Jacobian matrix representing the desired gradient
    """
    # Parse the reference index
    shp = np.shape(x_sensor)
    # n_dim1 = shp[0] if len(shp) > 0 else 1
    num_sensors = shp[1] if len(shp) > 1 else 1
    test_idx_vec, ref_idx_vec = parse_reference_sensor(ref_idx, num_sensors)

    # According to eq 6.32, the m-th row is 1 for every column in which the m-th sensor is a test index, and -1 for
    # every column in which the m-th sensor is a reference index.
    num_measurements = np.size(test_idx_vec)
    grad = np.zeros((num_sensors, num_measurements))
    for i, (test, ref) in enumerate(zip(test_idx_vec, ref_idx_vec)):
        grad[test, i] = 1
        grad[ref, i] = -1

    # Repeat for each source position
    shp = np.shape(x_source)
    # n_dim2 = shp[0] if len(shp) > 0 else 1
    num_sources = shp[1] if len(shp) > 1 else 1
    if num_sources > 1:
        grad = np.repeat(grad[:, :, np.newaxis], num_sources, axis=2)

    return grad


def grad_sensor_pos(x_sensor: npt.NDArray[np.float64], x_source: npt.NDArray[np.float64],
                    ref_idx=None)-> npt.NDArray[np.float64]:
    """


    Ported from MATLAB code.

    Nicholas O'Donoughue
    14 April 2025

    :param x_sensor:    TDOA sensor positions
    :param x_source:    Source positions
    :param ref_idx:     Reference index (optional)
    :return jacobian:   Jacobian matrix representing the desired gradient
    """
    # Parse inputs
    shp = np.shape(x_sensor)
    n_dim = shp[0] if len(shp) > 0 else 1
    n_sensor = shp[1] if len(shp) > 1 else 1
    shp = np.shape(x_source)
    # n_dim2 = shp[0] if len(shp) > 0 else 1
    n_source = shp[1] if len(shp) > 1 else 1

    # Compute pointing vectors and projection matrix
    dx = x_sensor[:, :, np.newaxis] - np.reshape(x_source, shape=(n_dim, 1, n_source))
    rn = np.sqrt(np.sum(np.fabs(dx)**2, axis=0))  # (1, n_sensor, n_source)
    dx_norm = dx / rn

    # Parse the reference index
    test_idx_vec, ref_idx_vec = parse_reference_sensor(ref_idx, n_sensor)

    # Build the Gradient
    n_measurement = np.size(test_idx_vec)
    grad_pos = np.zeros((n_dim * n_sensor, n_measurement, n_source))

    for i, (test, ref) in enumerate(zip(test_idx_vec, ref_idx_vec)):
        # Gradient w.r.t. sensor pos, eq 6.38
        start_test = n_dim * test
        end_test = start_test + n_dim  # add +1 because of the way python indexing works
        grad_pos[start_test:end_test, i, :] = dx_norm[:, test, :]

        start_ref = n_dim * ref
        end_ref = start_ref + n_dim
        grad_pos[start_ref:end_ref, i, :] = -dx_norm[:, ref, :]

    squeeze_axes = tuple(i for i in range(2, grad_pos.ndim) if grad_pos.shape[i] == 1)
    return np.squeeze(grad_pos, axis=squeeze_axes) if squeeze_axes else grad_pos


def generate_parameter_indices(x_sensor: npt.ArrayLike, do_bias: bool=True):
    """
    Return index mapping for parameter estimation, using the assumed standard mapping of
        theta = [x_source, sensor_bias, x_sensor]

    Adapted from MATLAB code
    22 April 2025

    Nicholas O'Donoughue

    :param x_sensor: n_dim x n_sensor array of sensor positions
    :param do_bias: Option (default=True) boolean. If false, then sensor measurement biases are ignored.
    :return: dictionary with fields 'target_pos', 'bias', and 'sensor_pos' indicating the indices corresponding
    to each parameter.
    """
    shp = np.shape(x_sensor)
    num_dim = shp[0] if len(shp) > 0 else 1
    num_sensors = shp[1] if len(shp) > 1 else 1

    indices = {'target_pos': np.arange(num_dim),
               'bias': np.arange(num_sensors) + num_dim if do_bias else None,
               'sensor_pos': np.arange(num_dim * num_sensors) + num_dim + (num_sensors if do_bias else 0)}
    return indices
