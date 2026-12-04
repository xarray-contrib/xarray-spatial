"""Global Moran's I against an independent, explicit weight matrix."""

import numpy as np
import pytest
import xarray as xr

from xrspatial.experimental import moran
from xrspatial.tests.general_checks import (create_test_raster, cuda_and_cupy_available,
                                            dask_array_available)

BACKENDS = [
    'numpy',
    pytest.param('dask+numpy', marks=dask_array_available),
    pytest.param('cupy', marks=cuda_and_cupy_available),
    pytest.param(
        'dask+cupy',
        marks=[dask_array_available, cuda_and_cupy_available],
    ),
]


def _scalar(result):
    data = result.data
    if hasattr(data, 'compute'):
        expected_type = type(data._meta)
        data = data.compute()
        if expected_type is np.ndarray:
            # Dask reductions can materialize as a NumPy scalar.
            assert isinstance(data, (np.ndarray, np.generic))
        else:
            assert isinstance(data, expected_type)
    if hasattr(data, 'get'):
        data = data.get()
    return np.asarray(data).item()


def _reference(data, connectivity, row_standardize):
    rows, cols = np.nonzero(np.isfinite(data))
    values = data[rows, cols].astype(np.float64)
    if len(values) < 2:
        return np.nan
    dy = np.abs(rows[:, None] - rows)
    dx = np.abs(cols[:, None] - cols)
    if connectivity == 4:
        weights = (dx + dy == 1).astype(np.float64)
    else:
        weights = (np.maximum(dx, dy) == 1).astype(np.float64)
    if row_standardize:
        degree = weights.sum(axis=1, keepdims=True)
        weights /= np.where(degree > 0, degree, 1)
    centered = values - values.mean()
    denominator = centered @ centered
    if not weights.sum() or not denominator:
        return np.nan
    return (len(values) / weights.sum()
            * (centered @ weights @ centered) / denominator)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('connectivity,expected', [(4, -1.), (8, -1. / 3)])
@pytest.mark.parametrize('row_standardize', [False, True])
def test_checkerboard_known_answer(
    backend, connectivity, expected, row_standardize,
):
    agg = create_test_raster(np.array([[0., 1.], [1., 0.]]),
                             backend=backend, chunks=(1, 1))
    result = moran(agg, connectivity, row_standardize)
    np.testing.assert_allclose(_scalar(result), expected, atol=1e-14)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('connectivity', [4, 8])
@pytest.mark.parametrize('row_standardize', [False, True])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_matches_weight_matrix(backend, connectivity, row_standardize, dtype):
    data = np.random.default_rng(42).normal(size=(7, 9)).astype(dtype)
    data[1:3, 2:5] = np.nan
    data[4, 5] = np.inf
    data[5, 6] = -np.inf
    before = data.copy()
    agg = create_test_raster(data, backend=backend, chunks=(3, 4))
    result = moran(agg, connectivity, row_standardize, name='autocorrelation')
    np.testing.assert_allclose(
        _scalar(result), _reference(data, connectivity, row_standardize),
        atol=1e-13, rtol=1e-12,
    )
    assert result.shape == ()
    assert result.dims == ()
    assert not result.coords
    assert result.dtype == np.float64
    assert result.name == 'autocorrelation'
    assert result.attrs == {'units': '1'}
    assert isinstance(result.data, type(agg.data))
    if 'dask' in backend:
        assert isinstance(result.data._meta, type(agg.data._meta))
    np.testing.assert_array_equal(data, before)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('row_standardize', [False, True])
def test_island_stays_in_count_and_mean(backend, row_standardize):
    data = np.array([[1., 2., np.nan, np.nan, 50.]])
    agg = create_test_raster(data, backend=backend, chunks=(1, 2))
    result = moran(agg, 4, row_standardize)
    np.testing.assert_allclose(_scalar(result),
                               _reference(data, 4, row_standardize))


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('data', [
    np.empty((0, 3)), np.empty((3, 0)), np.full((2, 3), np.nan),
    np.full((2, 3), np.inf), np.full((2, 3), 7.), np.array([[1.]]),
    np.array([[1., np.nan, 3.]]),
])
def test_undefined_statistic(backend, data):
    agg = create_test_raster(data, backend=backend, chunks=(1, 2))
    with np.errstate(all='raise'):
        result = moran(agg, connectivity=4)
        assert np.isnan(_scalar(result))


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('shape', [(1, 9), (9, 1), (5, 7)])
def test_thin_and_ragged_rasters(backend, shape):
    data = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    agg = create_test_raster(data, backend=backend, chunks=(2, 3))
    np.testing.assert_allclose(_scalar(moran(agg)), _reference(data, 8, True))


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('scale', [1e-300, 1e300, np.nextafter(0., 1.)])
def test_scale_invariance(backend, scale):
    data = np.arange(15, dtype=np.float64).reshape(3, 5)
    expected = _reference(data, 8, True)
    agg = create_test_raster(data * scale, backend=backend, chunks=(2, 2))
    np.testing.assert_allclose(_scalar(moran(agg)), expected, rtol=1e-12)


@pytest.mark.parametrize('backend', BACKENDS)
def test_large_offset_preserves_small_differences(backend):
    data = np.arange(15, dtype=np.float64).reshape(3, 5)
    agg = create_test_raster(data + 1e15, backend=backend, chunks=(2, 2))
    np.testing.assert_allclose(_scalar(moran(agg)), _reference(data, 8, True),
                               rtol=1e-12)


@pytest.mark.parametrize('backend', BACKENDS)
def test_extreme_finite_values(backend):
    limit = np.finfo(np.float64).max
    data = np.array([[-limit, limit], [limit, -limit]])
    agg = create_test_raster(data, backend=backend, chunks=(1, 1))
    with np.errstate(all='raise'):
        np.testing.assert_allclose(_scalar(moran(agg, 4)), -1.)


@dask_array_available
@pytest.mark.parametrize('chunks', [(1, 1), (2, 3), (3, 4), (7, 9)])
def test_dask_is_lazy_and_chunk_independent(chunks):
    from dask.callbacks import Callback

    data = np.random.default_rng(7).normal(size=(7, 9))
    agg = create_test_raster(data, backend='dask+numpy', chunks=chunks)
    tasks = []
    with Callback(pretask=lambda *args: tasks.append(args)):
        result = moran(agg)
    assert not tasks
    np.testing.assert_allclose(_scalar(result), _reference(data, 8, True),
                               atol=1e-13)


@pytest.mark.parametrize('connectivity', [True, False, 0, 3, 6, 8., 'queen', None])
def test_invalid_connectivity(connectivity):
    with pytest.raises(ValueError, match='connectivity must be 4 or 8'):
        moran(xr.DataArray(np.ones((2, 3))), connectivity=connectivity)


@pytest.mark.parametrize('value', [0, 1, 'row', None])
def test_invalid_row_standardize(value):
    with pytest.raises(TypeError, match='row_standardize must be a bool'):
        moran(xr.DataArray(np.ones((2, 3))), row_standardize=value)


@pytest.mark.parametrize('data', [
    np.ones((2, 3), dtype=bool), np.ones((2, 3), dtype=complex),
    np.full((2, 3), 'a'),
])
def test_invalid_dtype(data):
    with pytest.raises(ValueError, match='real numeric dtype'):
        moran(xr.DataArray(data))


def test_invalid_type_and_dimensions():
    with pytest.raises(TypeError, match='xarray.DataArray'):
        moran(np.ones((2, 3)))
    for shape in [(3,), (2, 3, 4)]:
        with pytest.raises(ValueError, match='must be 2D'):
            moran(xr.DataArray(np.ones(shape)))


@pytest.mark.skipif(np.dtype(np.longdouble).itemsize <= 8,
                    reason='No extended-precision float on this platform')
def test_extended_precision_is_not_silently_truncated():
    with pytest.raises(ValueError, match='at most 64 bits'):
        moran(xr.DataArray(np.ones((2, 3), dtype=np.longdouble)))


def test_numpy_scalar_parameters():
    data = np.array([[0., 1.], [1., 0.]])
    result = moran(xr.DataArray(data), np.int64(4), np.bool_(True))
    assert result.item() == -1.
