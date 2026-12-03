import numpy as np
import numpy.typing as npt

import ewgeo.utils as utils
from ewgeo.utils.constants import speed_of_light
from ewgeo.utils.covariance import CovarianceMatrix
from ewgeo.utils.unit_conversions import db_to_lin


def measurement(x_sensor: npt.NDArray[np.float64], x_source: npt.NDArray[np.float64], do_2d_aoa: bool=False,
                bias: npt.NDArray[np.float64] | None=None)-> npt.NDArray[np.float64]:
    """
    Computes angle of arrival measurements.

    Modified from the original version to include a flag for 2D AOA calculations (where both az/el are computed). If
    specified, the assumption is that the measurements are arranged with the n_sensor azimuth measurements first, and
    the n_sensor elevation measurements second.

    Ported from MATLAB Code

    Nicholas O'Donoughue
    5 September 2021

    :param x_sensor: nDim x n_sensor array of sensor positions
    :param x_source: nDim x n_source array of source positions
    :param do_2d_aoa: Optional boolean parameter specifying whether 1D (az-only) or 2D (az/el) AOA is being performed
    :param bias:  Optional n_sensor x 1 vector of AOA biases (nSensor x 2 if do2DAoA is true).  [default = None]
    :return psi: n_sensor x n_source or 2*n_sensor x n_source array of AOA measurements
    """

    # Parse inputs
    shp = np.shape(x_sensor)
    n_dim1 = shp[0] if len(shp) > 0 else 1
    n_sensor = shp[1] if len(shp) > 1 else 1
    shp = np.shape(x_source)
    n_dim2 = shp[0] if len(shp) > 0 else 1
    n_source = shp[1] if len(shp) > 1 else 1

    if n_dim1 != n_dim2:
        raise TypeError('First dimension of all inputs must match')

    # Make sure that x_source and x_sensor are 2D
    # We could use np.atleast_2d, but that will add the new dimension at the start, not the end
    if len(x_source.shape) == 1:
        x_source = x_source[:, np.newaxis]
    if len(x_sensor.shape) == 1:
        x_sensor = x_sensor[:, np.newaxis]

    # Prepare bias arrays
    angle_bias_az = 0.
    angle_bias_el = 0.
    if bias is not None:
        bias = np.asarray(bias)
        if do_2d_aoa:
            if bias.shape[0] != 2 or bias.shape[1] != n_sensor:
                raise TypeError('For 2D AOA, bias must be shape (2, n_sensor)')
            angle_bias_az = bias[0][:, np.newaxis]  # (n_sensor, 1)
            angle_bias_el = bias[1][:, np.newaxis]  # (n_sensor, 1)
        else:
            if bias.shape[0] != n_sensor:
                raise TypeError('For 1D AOA, bias must be shape (n_sensor,) or (n_sensor, 1)')
            angle_bias_az = bias[:, np.newaxis]

    # Compute cartesian offset from each source position to each sensor
    dx = x_source[:, np.newaxis, :] - x_sensor[:, :, np.newaxis]  # (n_dim, n_sensor, n_source)

    # Compute angle in radians
    az = np.arctan2(dx[1], dx[0]) + angle_bias_az  # shape (n_sensor, n_source)

    # Elevation angle, if desired
    if do_2d_aoa and n_dim1 == 3:
        # Compute elevation (radians): shape (n_sensor, n_source)
        ground_rng = np.sqrt(dx[0]**2 + dx[1]**2)
        el = np.arctan2(dx[2], ground_rng) + angle_bias_el
        psi = np.concatenate((az, el), axis=0) # shape (2*n_sensor, n_source)
    else:
        psi = az  # shape (n_sensor, n_source)

    # Ensure it's at least 1D and return
    return np.atleast_1d(psi.squeeze() if n_source == 1 else psi)


def jacobian(x_sensor, x_source, do_2d_aoa=False):
    """
    Returns the Jacobian matrix for triangulation of a source at x_source (nDim x nSource) from sensors at x_sensor
    (nDim x nSensor)

    Modified from the original version to include a flag for 2D AOA calculations (where both az/el are computed). If
    specified, the assumption is that the measurements are arranged with the n_sensor azimuth measurements first, and
    the n_sensor elevation measurements second.

    Ported from MATLAB Code

    Nicholas O'Donoughue
    5 September 2021

    :param x_sensor: n_dim x n_sensor vector of sensor positions
    :param x_source: n_dim x n_source vector of source positions
    :param do_2d_aoa: Optional boolean parameter specifying whether 1D (az-only) or 2D (az/el) AOA is being performed
    :return j: n_dim x nMeasurement x n_source collection of Jacobian matrices, one for each candidate source position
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
    if n_source > 1:
        out_dims = (2, n_sensor, n_source)
    else:
        out_dims = (2, n_sensor)

    # Turn off divide by zero warning
    np.seterr(all='ignore')

    # Compute the Offset Vectors
    dx = (np.reshape(x_source, (n_dim, 1, n_source))
          - np.reshape(x_sensor, (n_dim, n_sensor, 1)))  # n_dim x n_sensor x n_source
    slant_range_sq = np.sum(dx ** 2, axis=0)  # Euclidean norm-squared for each offset vector, n_sensor x n_source
    ground_range_sq = np.sum(dx[0:2, :, :]**2, axis=0)  # Ground grange squared, n_sensor x n_source

    # Grab the x and y components of dx
    dxx = dx[0, :, :]  # 1 x n_sensor x n_source
    dxy = dx[1, :, :]  # 1 x n_sensor x n_source

    # Build Jacobian for azimuth measurements ( 2 x n_sensor x n_source)
    j = np.concatenate((-dxy[np.newaxis, :], dxx[np.newaxis, :]), axis=0)/ground_range_sq[np.newaxis, :]

    # Repeat for elevation angle, if necessary
    if do_2d_aoa and n_dim == 3:
        if n_source > 1:
            out_dims = (n_dim, 2*n_sensor, n_source)
        else:
            out_dims = (n_dim, 2*n_sensor)

        # Add a z dimension to the azimuth Jacobian
        j = np.concatenate((j, np.zeros(shape=(1, n_sensor, n_source))), axis=0)

        # Get the z component of dx
        dxz = dx[2, :, :]  # 1 x n_sensor x n_source

        # Jacobian for elevation angle
        # del_x(phi_n(x)) = -(x-xn)(z-zn)/ ground_range * slant_range^2
        # del_y(phi_n(x)) = -(y-yn)(z-zn)/ ground_range * slant_range^2
        # del_z(phi_n(x)) = ground_range / slant_range^2
        j_el = np.concatenate((-dxx[np.newaxis, :]*dxz[np.newaxis, :]/np.sqrt(ground_range_sq[np.newaxis, :]),
                               -dxy*dxz/np.sqrt(ground_range_sq[np.newaxis, :]),
                               np.sqrt(ground_range_sq[np.newaxis, :])), axis=0)/slant_range_sq[np.newaxis, :]
        # 1 x n_sensor x n_source

        # The elevation measurements are concatenated after the azimuth
        # measurements, so the Jacobian is concatenated in the second (nSensor)
        # dimension
        j_el = np.reshape(j_el, (n_dim, n_sensor, n_source))
        j = np.concatenate((j, j_el), axis=1)

    # Reactive warning
    np.seterr(all='warn')

    j = np.reshape(j, out_dims)

    return j

def jacobian_uncertainty(x_sensor, x_source, do_2d_aoa=False, do_bias=False, do_pos_error=False):
    """
    Returns the Jacobian matrix for a set of AOA measurements in the presence of sensor
    uncertainty, in the form of measurement bias and/or sensor position errors.

    Ported from MATLAB Code

    Nicholas O'Donoughue
    30 April 2025

    :param x_sensor: nDim x n_sensor array of sensor positions
    :param x_source: nDim x n_source array of source positions
    :param do_2d_aoa: Optional boolean parameter specifying whether 1D (az-only) or 2D (az/el) AOA is being performed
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

    # Gradient w.r.t source position
    j_source = grad_source(x_sensor, x_source, do_2d_aoa)
    j_list = [j_source]

    # Gradient w.r.t measurement biases
    if do_bias:
        j_bias = grad_bias(x_sensor, x_source, do_2d_aoa)
        j_list.append(j_bias)

    # Gradient w.r.t sensor position
    if do_pos_error:
        j_sensor_pos = grad_sensor_pos(x_sensor, x_source, do_2d_aoa)
        j_list.append(j_sensor_pos)

    # Combine component Jacobians
    j = np.concatenate(j_list, axis=0)

    return j

def log_likelihood(x_sensor, zeta, cov: CovarianceMatrix, x_source, do_2d_aoa=False, bias: npt.ArrayLike | None=None):
    """
    Computes the Log Likelihood for AOA sensor measurement, given the
    received measurement vector psi, covariance matrix cov,
    and set of candidate source positions x_source.

    Modified from the original version to include a flag for 2D AOA calculations (where both az/el are computed). If
    specified, the assumption is that the measurements are arranged with the n_sensor azimuth measurements first, and
    the n_sensor elevation measurements second.

    Ported from MATLAB Code.

    Nicholas O'Donoughue
    5 September 2021

    :param x_sensor: Sensor positions [m]
    :param zeta: AOA measurement vector
    :param cov: AOA measurement error covariance matrix; object of the CovarianceMatrix class
    :param x_source: Candidate source positions
    :param do_2d_aoa: Optional boolean parameter specifying whether 1D (az-only) or 2D (az/el) AOA is being performed
    :param bias: sensor measurement biases
    :return ell: Log-likelihood evaluated at each position x_source.
    """

    # Parse inputs
    shp = np.shape(x_sensor)
    n_dim1 = shp[0] if len(shp) > 0 else 1
    shp = np.shape(x_source)
    n_dim2 = shp[0] if len(shp) > 0 else 1
    n_source_pos = shp[1] if len(shp) > 1 else 1

    if n_dim1 != n_dim2:
        raise TypeError('Input variables must match along first dimension.')

    if n_source_pos == 1:
        x_source = np.expand_dims(x_source, axis=1)

    # Generate the ideal measurement matrix for this position
    psi = measurement(x_sensor, x_source, do_2d_aoa, bias=bias)
    while psi.ndim < zeta.ndim: psi = np.expand_dims(psi, -1)
    while zeta.ndim < psi.ndim: zeta = np.expand_dims(zeta, -1)

    # Evaluate the measurement error
    err = utils.modulo2pi(zeta - psi)

    # Compute the scaled log likelihood
    ell = - cov.solve_aca(np.moveaxis(err, source=0, destination=-1))

    return ell


def error(x_sensor, cov: CovarianceMatrix, x_source, x_max, num_pts, do_2d_aoa=False):
    """
    Construct a 2-D field from -x_max to +x_max, using numPts in each
    dimension.  For each point, compute the AOA solution for each sensor, and
    compare to the AOA solution from the true emitter position.

    Modified from the original version to include a flag for 2D AOA calculations (where both az/el are computed). If
    specified, the assumption is that the measurements are arranged with the n_sensor azimuth measurements first, and
    the n_sensor elevation measurements second.

    Ported from MATLAB Code.

    Nicholas O'Donoughue
    5 September 2021

    :param x_sensor: nDim x N matrix of sensor positions
    :param cov: AOA measurement error covariance matrix; object of the CovarianceMatrix class
    :param x_source: nDim x 1 matrix of true emitter position
    :param x_max: nDim x 1 (or scalar) vector of maximum offset from origin for plotting
    :param num_pts: Number of test points along each dimension
    :param do_2d_aoa: Optional boolean parameter specifying whether 1D (az-only) or 2D (az/el) AOA is being performed
    :return epsilon: 2-D plot of AOA error
    :return x_vec:
    :return y_vec:
    """

    shp = np.shape(x_sensor)
    n_dim1 = shp[0] if len(shp) > 0 else 1
    # n_sensor = shp[1] if len(shp) > 1 else 1
    shp = np.shape(x_source)
    n_dim2 = shp[0] if len(shp) > 0 else 1
    # n_source = shp[1] if len(shp) > 1 else 1

    if n_dim1 != n_dim2:
        raise TypeError('Input variables must match along first dimension.')

    # Compute the True AOA measurement
    psi = measurement(x_sensor, x_source, do_2d_aoa)

    # Set up test points
    xx_vec = np.expand_dims(x_max, axis=1) * np.reshape(np.linspace(start=-1, stop=1, num=num_pts), (1, num_pts))
    x_vec = xx_vec[0, :]
    y_vec = xx_vec[1, :]
    xx, yy = np.meshgrid(x_vec, y_vec)
    x_plot = np.stack((xx.flatten(), yy.flatten()), axis=1).T  # 2 x numPts^2

    epsilon = np.zeros_like(xx)
    for idx_pt in np.arange(np.size(xx)):
        x_i = x_plot[:, idx_pt]

        # Evaluate the measurement at x_i
        psi_i = measurement(x_sensor, x_i, do_2d_aoa)

        # Compute the measurement error
        err = utils.modulo2pi(psi - psi_i)

        # Evaluate the scaled log likelihood
        # a = solve_triangular(cov_lower, err, lower=True)
        # epsilon[idx_pt] = np.sum(a**2)
        epsilon.flat[idx_pt] = cov.solve_aca(err)

    return epsilon


def draw_lob(x_sensor, psi, el=None, x_source=None, scale=1):
    """
    Draw a line (or lines) of bearing from sensor(s) given azimuth angle(s).

    Supports 2-D and 3-D geometries:
      - 2-D sensors (n_dim=2): output shape (2, 2, n_sensors).
      - 3-D sensors, azimuth only (el=None): horizontal LOB, zero z displacement;
        output shape (3, 2, n_sensors).
      - 3-D sensors with elevation (el provided): full 3-D LOB using
        direction [cos(az)*cos(el), sin(az)*cos(el), sin(el)];
        output shape (3, 2, n_sensors).

    :param x_sensor: (n_dim,) or (n_dim, n_sensors) sensor position(s)
    :param psi:      Azimuth angle(s) in radians
    :param el:       Elevation angle(s) in radians; None for azimuth-only LOB
    :param x_source: Optional source position used to set LOB length (scale applied on top)
    :param scale:    Multiplicative scale on the LOB length [default 1]
    :return lob:     (n_dim_out, 2, n_sensors) array; first column is start (sensor), second is end
    """
    shp = np.shape(x_sensor)
    n_dim = shp[0] if len(shp) > 0 else 2
    num_sensors = shp[1] if len(shp) > 1 else 1
    num_measurements = np.size(psi)

    if num_sensors != num_measurements:
        print('The number of sensor positions and measurements must match.\n')
        num_measurements = np.min([num_sensors, num_measurements])
        x_sensor = x_sensor[:num_measurements]
        psi = psi[:num_measurements]
    else:
        num_measurements = num_sensors

    if x_source is None:
        range_to_source = 1
    else:
        range_to_source = utils.geo.calc_range(x_sensor, x_source)

    r = range_to_source * scale

    if n_dim >= 3 and el is not None:
        # Full 3-D LOB: direction is [cos(az)*cos(el), sin(az)*cos(el), sin(el)]
        cos_el = np.cos(el)
        lob_end = np.vstack([np.reshape(np.cos(psi) * cos_el * r, [1, 1, num_measurements]),
                             np.reshape(np.sin(psi) * cos_el * r, [1, 1, num_measurements]),
                             np.reshape(np.sin(el) * r,           [1, 1, num_measurements])])
    elif n_dim >= 3:
        # 3-D sensor, azimuth-only: LOB is horizontal (zero z displacement)
        lob_end = np.vstack([np.reshape(np.cos(psi) * r, [1, 1, num_measurements]),
                             np.reshape(np.sin(psi) * r, [1, 1, num_measurements]),
                             np.zeros([1, 1, num_measurements])])
    else:
        # 2-D: original behaviour
        lob_end = np.vstack([np.reshape(np.cos(psi) * r, [1, 1, num_measurements]),
                             np.reshape(np.sin(psi) * r, [1, 1, num_measurements])])

    n_dim_out = 3 if n_dim >= 3 else 2
    lob_start = np.zeros([n_dim_out, 1, num_measurements])
    lob_centered = np.hstack([lob_start, lob_end])
    lob = np.reshape(np.asarray(x_sensor)[:n_dim_out], [n_dim_out, 1, num_measurements]) + lob_centered

    return lob


def grad_source(x_sensor, x_source, do_2d_aoa=False):
    """
    Return the gradient of AOA measurements, with sensor uncertainties, with respect to target position, x.
    Equation 6.16. The sensor uncertainties don't impact the gradient for AOA, so this reduces to the previously
    defined Jacobian. This function is merely a wrapper for calls to triang.model.jacobian, with the optional argument
    'bias' ignored.

    Ported from MATLAB code.

    Nicholas O'Donoughue
    14 April 2025

    :param x_sensor:    AOA sensor positions
    :param x_source:    Source positions
    :param do_2d_aoa: Optional boolean parameter specifying whether 1D (az-only) or 2D (az/el) AOA is being performed
    :return jacobian:   Jacobian matrix representing the desired gradient
    """
    # Sensor uncertainties don't impact the gradient with respect to target position; this is the same as the previously
    # defined function triang.model.jacobian.
    return jacobian(x_sensor=x_sensor, x_source=x_source, do_2d_aoa=do_2d_aoa)


def grad_bias(x_sensor, x_source, do_2d_aoa=False):
    """
    Return the gradient of AOA measurements, with sensor uncertainties, with respect to the unknown measurement bias
    terms, from equation 6.24.

    Ported from MATLAB code.

    Nicholas O'Donoughue
    14 April 2025

    :param x_sensor:    TDOA sensor positions
    :param x_source:    Source positions
    :param do_2d_aoa: Optional boolean parameter specifying whether 1D (az-only) or 2D (az/el) AOA is being performed
    :return jacobian:   Jacobian matrix representing the desired gradient
    """
    # Parse the reference index
    shp = np.shape(x_sensor)
    # num_dim = shp[0] if len(shp) > 0 else 1
    num_sensors = shp[1] if len(shp) > 1 else 1
    shp = np.shape(x_source)
    num_sources = shp[1] if len(shp) > 1 else 1

    # According to eq 6.32, the m-th row is 1 for every column in which the m-th sensor is a test index, and -1 for
    # every column in which the m-th sensor is a reference index.
    num_measurements = num_sensors * (1 + do_2d_aoa)
    grad = np.eye(num_measurements)

    # Repeat for each source position
    if num_sources > 1:
        grad = np.repeat(grad[:, :, np.newaxis], num_sources, axis=2)

    return grad


def grad_sensor_pos(x_sensor, x_source, do_2d_aoa=False):
    """
    Compute the gradient of TDOA measurements, with sensor uncertainties, with respect to sensor position,
    equation 6.21.

    Ported from MATLAB code.

    Nicholas O'Donoughue
    14 April 2025

    :param x_sensor:    TDOA sensor positions
    :param x_source:    Source positions
    :param do_2d_aoa: Optional boolean parameter specifying whether 1D (az-only) or 2D (az/el) AOA is being performed
    :return jacobian:   Jacobian matrix representing the desired gradient
    """
    # Parse inputs
    shp = np.shape(x_sensor)
    n_dim = shp[0] if len(shp) > 0 else 1
    n_sensor = shp[1] if len(shp) > 1 else 1
    shp = np.shape(x_source)
    n_source = shp[1] if len(shp) > 1 else 1

    # Compute the Jacobian for Azimuth measurements
    # Equation 6.22 and 6.23 show that the gradient with respect to sensor position is the negative of the gradient
    # with respect to target position for both azimuth and elevation angle measurements, but resampled to be on a block
    # diagonal.
    _grad_source = grad_source(x_sensor, x_source, do_2d_aoa)
    if _grad_source.ndim == 2:
        _grad_source = _grad_source[:, :, np.newaxis]

    grad = np.zeros((n_dim*n_sensor, n_sensor, n_source))
    for i in range(n_sensor):
        start = n_dim * i
        end = start + n_dim
        grad[start:end, i, :] = -_grad_source[:, i, :]  # The first n_sensor columns are J_az

    if do_2d_aoa:
        grad_el = np.zeros_like(grad)
        for i in range(n_sensor):
            start = n_dim * i
            end = start + n_dim
            grad_el[start:end, i, :] = -_grad_source[:, n_sensor + i, :]  # The second n_sensor columns are J_el

        grad = np.concatenate((grad, grad_el), axis=1)

    squeeze_axes = tuple(i for i in range(2, grad.ndim) if grad.shape[i] == 1)
    return np.squeeze(grad, axis=squeeze_axes) if squeeze_axes else grad


def aoa_error_from_snr(snr_db: npt.ArrayLike,
                       freq_hz: float,
                       aperture_m: float) -> npt.NDArray[np.float64]:
    """
    Compute azimuth AOA error variance for a 2-element interferometer from SNR.

        C_DF = (1 / (2 * SNR_lin)) * (c / (2*pi*f*d))²   [rad²]

    :param snr_db: Signal-to-noise ratio [dB]
    :param freq_hz: Carrier frequency [Hz]
    :param aperture_m: Interferometer baseline length [m]
    :return: AOA variance [rad²]
    """
    snr_lin = db_to_lin(snr_db)
    phase_to_angle = speed_of_light / (2.0 * np.pi * freq_hz * aperture_m)
    return (1.0 / (2.0 * snr_lin)) * phase_to_angle ** 2


def aoa_cov_from_snr(x_sensor: npt.ArrayLike,
                     x_source: npt.ArrayLike,
                     erp_dbw: float,
                     mds_dbw: float,
                     freq_hz: float,
                     aperture_m: float,
                     coord_system: str | None = None,
                     enu_ref_lla: tuple | None = None,
                     aperture_el_m: float | None = None,
                     do_2d_aoa: bool = False) -> CovarianceMatrix:
    """
    Compute a diagonal AOA covariance matrix from SNR-derived interferometer errors.

    With ``do_2d_aoa=False`` (default) the result is the N x N diagonal azimuth covariance, one entry per
    sensor.  With ``do_2d_aoa=True`` it is the 2N x 2N diagonal covariance matching the measurement order
    of 2-D AOA (see :func:`measurement`): the N azimuth variances first, then the N elevation variances.
    Both axes use the same interferometer model (:func:`aoa_error_from_snr`) and the same per-sensor SNR;
    they differ only in the baseline (``aperture_m`` for azimuth, ``aperture_el_m`` for elevation).

    :param x_sensor: (n_dim, n_sensor) array of sensor positions [m]
    :param x_source: (n_dim,) source position [m]
    :param erp_dbw: Effective radiated power [dBW]
    :param mds_dbw: Minimum detectable signal / noise floor [dBW]
    :param freq_hz: Carrier frequency [Hz]
    :param aperture_m: Interferometer baseline length for azimuth [m]
    :param coord_system: None | 'enu' | 'ecef'; see :func:`ewgeo.utils.snr.compute_snr_per_sensor`
    :param enu_ref_lla: (lat_deg, lon_deg, alt_m) of the ENU origin; see the same function
    :param aperture_el_m: Interferometer baseline length for elevation [m]; only used when ``do_2d_aoa`` is
                          True.  If None, the azimuth baseline ``aperture_m`` is used for elevation too.
    :param do_2d_aoa: If True, include the elevation measurements (2N x 2N result)
    :return: Diagonal CovarianceMatrix in AOA units [rad²]; N x N, or 2N x 2N when ``do_2d_aoa`` is True
    """
    from ewgeo.utils.snr import compute_snr_per_sensor

    snr_db = compute_snr_per_sensor(x_sensor=x_sensor, x_source=x_source,
                                    erp_dbw=erp_dbw, mds_dbw=mds_dbw, freq_hz=freq_hz,
                                    coord_system=coord_system, enu_ref_lla=enu_ref_lla)

    aoa_variances = np.atleast_1d(aoa_error_from_snr(snr_db, freq_hz, aperture_m))

    if do_2d_aoa:
        if aperture_el_m is None:
            aperture_el_m = aperture_m
        el_variances = np.atleast_1d(aoa_error_from_snr(snr_db, freq_hz, aperture_el_m))
        aoa_variances = np.concatenate((aoa_variances, el_variances))

    return CovarianceMatrix(np.diag(aoa_variances))
