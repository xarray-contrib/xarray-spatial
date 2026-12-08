"""Global spatial autocorrelation on a raster's contiguity graph."""

import numpy as np
import xarray as xr

try:
    import cupy
except ImportError:
    cupy = None

try:
    import dask.array as da
except ImportError:
    da = None

from xrspatial.utils import ArrayTypeFunctionMapping, _validate_raster, is_cupy_array


def _neighbor_sum(data, connectivity):
    """Sum adjacent cells without connecting opposite raster edges."""
    xp = cupy if is_cupy_array(data) else np
    dtype = np.uint8 if data.dtype == np.bool_ else np.float64
    padded = xp.pad(data, 1, mode='constant')
    height, width = data.shape
    result = xp.zeros(data.shape, dtype=dtype)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1),
                   (-1, -1), (-1, 1), (1, -1), (1, 1)):
        if connectivity == 4 and dy != 0 and dx != 0:
            continue
        result += padded[1 + dy:1 + dy + height,
                         1 + dx:1 + dx + width]
    return result


def _neighbor_sum_dask(data, connectivity):
    dtype = np.uint8 if data.dtype == np.bool_ else np.float64
    return data.map_overlap(
        _neighbor_sum, depth=1, boundary=0, trim=True,
        connectivity=connectivity, dtype=dtype,
        meta=data._meta.astype(dtype),
    )


def _moran(data, connectivity, row_standardize, xp, neighbor_sum):
    if data.size == 0:
        return data.sum(dtype=np.float64) * np.nan

    values = data.astype(np.float64, copy=False)
    finite = xp.isfinite(values)
    count = finite.sum()
    safe_count = xp.where(count > 0, count, 1)

    # Shifting near the data before scaling preserves small differences
    # around large offsets. Scaling then avoids overflow/underflow in z*z.
    low = xp.where(finite, values, np.inf).min()
    high = xp.where(finite, values, -np.inf).max()
    origin = (xp.where(count > 0, low, 0) / 2
              + xp.where(count > 0, high, 0) / 2)
    values = xp.where(finite, values, origin) - origin
    scale = xp.abs(values).max()
    values = values / xp.where(scale > 0, scale, 1)
    mean = values.sum(dtype=np.float64) / safe_count
    centered = xp.where(finite, values - mean, 0)

    degree = neighbor_sum(finite, connectivity)
    lag = neighbor_sum(centered, connectivity)
    if row_standardize:
        lag = lag / xp.where(degree > 0, degree, 1)
        weight_sum = (finite & (degree > 0)).sum()
    else:
        weight_sum = xp.where(finite, degree, 0).sum()

    numerator = (centered * lag).sum(dtype=np.float64)
    denominator = (centered * centered).sum(dtype=np.float64)
    safe_weights = xp.where(weight_sum > 0, weight_sum, 1)
    safe_denominator = xp.where(denominator > 0, denominator, 1)
    result = count / safe_weights * numerator / safe_denominator
    defined = (count >= 2) & (weight_sum > 0) & (denominator > 0)
    return xp.where(defined, result, np.nan)


def _moran_numpy(data, connectivity, row_standardize):
    return _moran(data, connectivity, row_standardize, np, _neighbor_sum)


def _moran_cupy(data, connectivity, row_standardize):
    return _moran(data, connectivity, row_standardize, cupy, _neighbor_sum)


def _moran_dask(data, connectivity, row_standardize):
    return _moran(data, connectivity, row_standardize, da, _neighbor_sum_dask)


def moran(agg, connectivity=8, row_standardize=True, name='moran'):
    """Compute global Moran's I with raster contiguity weights.

    This experimental API supports NumPy, CuPy, Dask+NumPy and Dask+CuPy.
    Dask inputs return a lazy scalar; constructing the result does not
    compute the input or transfer it to the host.

    Parameters
    ----------
    agg : xarray.DataArray
        Two-dimensional raster with a real numeric dtype of at most
        64 bits. Non-finite cells (NaN and infinity) are excluded, along
        with all their edges. Values are converted to float64.
    connectivity : {4, 8}, default 8
        Rook (4) or queen (8) contiguity. Raster edges do not wrap, and a
        cell is never its own neighbour. Coordinates and physical cell
        distances do not affect these contiguity weights.
    row_standardize : bool, default True
        If True, divide each cell's weights by its number of finite
        neighbours. Otherwise, each adjacency has binary weight 1.
        Finite cells with no neighbours remain in the observation count,
        mean and variance, but have zero spatial weight.
    name : str, default 'moran'
        Name of the output DataArray.

    Returns
    -------
    xarray.DataArray
        A zero-dimensional, float64 statistic on the input's backend.
        Returns NaN when fewer than two finite cells remain, there are
        no connected pairs, or the finite values are constant. Spatial
        dimensions, coordinates and raster attributes are not attached
        to the dimensionless scalar.

    Notes
    -----
    For centred values ``z`` and weights ``w``, the statistic is
    ``(n / sum(w)) * sum(w[i, j] * z[i] * z[j]) / sum(z**2)``.
    Positive values indicate similar neighbouring values; negative values
    indicate contrasting neighbours. The statistic is not generally
    restricted to [-1, 1]. This function does not compute p-values or
    perform a significance test.

    The computation uses float64 intermediates and linear working memory,
    without constructing a cell-by-cell weight matrix. Dask uses a
    one-cell overlap for neighbour sums and lazy global reductions.

    References
    ----------
    .. [1] Moran, P. A. P. (1950). Notes on Continuous Stochastic
       Phenomena. Biometrika, 37(1/2), 17-23. doi:10.2307/2332142.
    .. [2] https://pysal.org/esda/stable/generated/esda.Moran.html

    Examples
    --------
    >>> import numpy as np
    >>> import xarray as xr
    >>> from xrspatial.experimental import moran
    >>> raster = xr.DataArray(np.array([[0., 1.], [1., 0.]]),
    ...                       dims=('y', 'x'))
    >>> moran(raster, connectivity=4).item()
    -1.0
    """
    _validate_raster(agg, func_name='moran', name='agg', ndim=2)
    if agg.dtype.itemsize > 8:
        raise ValueError('moran(): dtype must be at most 64 bits')
    if (isinstance(connectivity, (bool, np.bool_))
            or not isinstance(connectivity, (int, np.integer))
            or connectivity not in (4, 8)):
        raise ValueError('moran(): connectivity must be 4 or 8')
    if not isinstance(row_standardize, (bool, np.bool_)):
        raise TypeError('moran(): row_standardize must be a bool')

    mapper = ArrayTypeFunctionMapping(
        numpy_func=_moran_numpy,
        cupy_func=_moran_cupy,
        dask_func=_moran_dask,
        dask_cupy_func=_moran_dask,
    )
    result = mapper(agg)(agg.data, connectivity, row_standardize)
    return xr.DataArray(result, name=name, attrs={'units': '1'})
