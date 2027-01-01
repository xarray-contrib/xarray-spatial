import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_allclose, assert_array_less

from xrspatial import hillshade
from xrspatial.hillshade import _run_numpy
from xrspatial.tests.general_checks import (assert_boundary_mode_correctness,
                                            assert_numpy_equals_cupy,
                                            assert_numpy_equals_dask_cupy,
                                            assert_numpy_equals_dask_numpy,
                                            create_test_raster,
                                            cuda_and_cupy_available,
                                            dask_array_available,
                                            general_output_checks)

from ..gpu_rtx import has_rtx


@pytest.fixture
def data_gaussian():
    _x = np.linspace(0, 50, 101)
    _y = _x.copy()
    _mean = 25
    _sdev = 5
    X, Y = np.meshgrid(_x, _y, sparse=True)
    x_fac = -np.power(X-_mean, 2)
    y_fac = -np.power(Y-_mean, 2)
    gaussian = np.exp((x_fac+y_fac)/(2*_sdev**2)) / (2.5*_sdev)
    return gaussian


def _make_raster(data, cellsize_x=1.0, cellsize_y=1.0):
    """Build an xr.DataArray with coordinates spaced at given cell sizes."""
    rows, cols = data.shape
    raster = xr.DataArray(
        data, dims=['y', 'x'],
        coords={
            'y': np.arange(rows) * cellsize_y,
            'x': np.arange(cols) * cellsize_x,
        },
    )
    return raster


def test_hillshade(data_gaussian):
    """
    Assert Simple Hillshade transfer function
    """
    da_gaussian = _make_raster(data_gaussian)
    da_gaussian_shade = hillshade(da_gaussian, name='hillshade_agg')
    general_output_checks(da_gaussian, da_gaussian_shade)
    assert da_gaussian_shade.name == 'hillshade_agg'
    assert da_gaussian_shade.mean() > 0
    assert da_gaussian_shade[60, 60] > 0


def test_hillshade_output_range():
    """Output should be in [0, 1] (plus NaN borders)."""
    rng = np.random.default_rng(42)
    data = rng.random((20, 20)) * 100
    raster = _make_raster(data)
    result = hillshade(raster)
    interior = result.values[1:-1, 1:-1]
    assert np.all(interior >= 0.0)
    assert np.all(interior <= 1.0)


def test_hillshade_flat_surface():
    """Flat surface should be uniformly lit (constant interior value)."""
    data = np.full((10, 10), 100.0)
    raster = _make_raster(data)
    result = hillshade(raster)
    interior = result.values[1:-1, 1:-1]
    assert np.all(np.isfinite(interior))
    # All interior values should be identical on a flat surface
    assert_allclose(interior, interior[0, 0], atol=1e-7)


def test_hillshade_resolution_sensitivity():
    """
    Different cell sizes must produce different results for the same
    raw elevation values.  The old code ignored resolution and would
    produce identical output regardless of cell size.
    """
    rng = np.random.default_rng(123)
    data = np.cumsum(rng.random((15, 15)), axis=0) * 100

    result_1m = _run_numpy(data, cellsize_x=1.0, cellsize_y=1.0)
    result_10m = _run_numpy(data, cellsize_x=10.0, cellsize_y=10.0)

    # Interior values should differ when cell size changes
    interior_1m = result_1m[1:-1, 1:-1]
    interior_10m = result_10m[1:-1, 1:-1]
    assert not np.allclose(interior_1m, interior_10m), \
        "hillshade should be sensitive to cell resolution"


def _horn_reference(data, cellsize_x, cellsize_y, azimuth, altitude):
    """Lambertian hillshade for a north-up array (row 0 is north).

    Written from the geometry instead of from the kernel's algebra, so a
    sign slip in the kernel cannot be copied here (issue #3778): build the
    unit surface normal from Horn's eastward and northward gradients, then
    take its dot product with the unit vector pointing at the sun.
    """
    north = data[:-2]
    south = data[2:]
    dz_dnorth = ((north[:, :-2] + 2 * north[:, 1:-1] + north[:, 2:])
                 - (south[:, :-2] + 2 * south[:, 1:-1] + south[:, 2:])
                 ) / (8 * cellsize_y)
    west = data[:, :-2]
    east = data[:, 2:]
    dz_deast = ((east[:-2] + 2 * east[1:-1] + east[2:])
                - (west[:-2] + 2 * west[1:-1] + west[2:])
                ) / (8 * cellsize_x)

    # (east, north, up) components
    normal = np.stack([-dz_deast, -dz_dnorth, np.ones_like(dz_deast)])
    normal /= np.linalg.norm(normal, axis=0)
    az_rad = np.deg2rad(azimuth)
    alt_rad = np.deg2rad(altitude)
    sun = np.array([np.cos(alt_rad) * np.sin(az_rad),
                    np.cos(alt_rad) * np.cos(az_rad),
                    np.sin(alt_rad)])
    return np.clip(np.tensordot(sun, normal, axes=1), 0.0, 1.0)


def test_hillshade_gdal_equivalence():
    """
    Verify that _run_numpy matches a Lambertian reference built on
    Horn's method (weighted 8-neighbor Sobel kernel) gradients.  A bare
    array is read as north-up.  See test_hillshade_matches_gdaldem for
    the comparison against real GDAL output.
    """
    rng = np.random.default_rng(99)
    data = rng.random((20, 20)).astype(np.float32) * 500
    cellsize_x, cellsize_y = 30.0, 30.0
    azimuth, altitude = 315.0, 45.0

    ref = _horn_reference(data, cellsize_x, cellsize_y, azimuth, altitude)

    result = _run_numpy(data, azimuth=azimuth, angle_altitude=altitude,
                        cellsize_x=cellsize_x, cellsize_y=cellsize_y)

    interior = slice(1, -1)
    assert_allclose(result[interior, interior], ref, atol=1e-6)


def test_hillshade_horn_vs_central_diff():
    """Horn's method should differ from simple central differences on noisy data.

    This validates that the implementation actually uses the 8-neighbor Sobel
    kernel rather than 2-point np.gradient, which was the bug in #1175.
    """
    rng = np.random.default_rng(1175)
    # Smooth ramp with noise to amplify the difference between methods
    rows, cols = 64, 64
    base = np.tile(np.linspace(0, 500, cols), (rows, 1))
    noise = rng.normal(0, 2, (rows, cols))
    data = (base + noise).astype(np.float32)
    cellsize_x, cellsize_y = 30.0, 30.0
    azimuth, altitude = 315.0, 45.0

    # Our result (should be Horn)
    result = _run_numpy(data, azimuth=azimuth, angle_altitude=altitude,
                        cellsize_x=cellsize_x, cellsize_y=cellsize_y)
    interior = slice(1, -1)

    # Horn reference
    horn_ref = _horn_reference(data, cellsize_x, cellsize_y, azimuth, altitude)
    assert_allclose(result[interior, interior], horn_ref, atol=1e-6)

    # np.gradient reference (old method) -- should NOT match
    az_rad = azimuth * np.pi / 180.
    alt_rad = altitude * np.pi / 180.
    dy, dx = np.gradient(data, cellsize_y, cellsize_x)
    xx_plus_yy = dx**2 + dy**2
    old_shaded = (
        np.sin(alt_rad) + np.cos(alt_rad) * (dy * np.cos(az_rad) - dx * np.sin(az_rad))
    ) / np.sqrt(1 + xx_plus_yy)
    old_ref = np.clip(old_shaded, 0.0, 1.0)

    max_diff = np.max(np.abs(result[interior, interior] - old_ref[interior, interior]))
    assert max_diff > 0.01, (
        f"Expected meaningful difference between Horn and central-diff, "
        f"got max diff {max_diff}"
    )


# 8x8 DEM and the interior of `gdaldem hillshade` (GDAL 3.11.4) run on it
# as a north-up GeoTIFF with 10 m x 20 m cells.  gdaldem writes
# 1 + 254 * shade as uint8.
_GDAL_DEM_3778 = np.array([
    [0, 60, 108, 136, 139, 120, 86, 49],
    [25, 82, 129, 155, 159, 142, 110, 76],
    [50, 100, 140, 164, 169, 157, 133, 106],
    [75, 113, 144, 165, 172, 167, 155, 140],
    [100, 123, 144, 159, 169, 174, 175, 176],
    [125, 132, 141, 151, 164, 179, 196, 212],
    [150, 142, 139, 144, 160, 185, 216, 249],
    [175, 154, 141, 142, 160, 194, 237, 283]], dtype=np.float32)

_GDAL_HILLSHADE_3778 = {
    (225, 25): np.array([
        [147, 147, 120, 1, 1, 1],
        [153, 165, 166, 1, 1, 1],
        [156, 182, 199, 119, 1, 1],
        [154, 196, 217, 198, 95, 1],
        [113, 195, 220, 208, 164, 96],
        [1, 116, 207, 195, 166, 130]]),
    (0, 45): np.array([
        [70, 87, 161, 228, 130, 112],
        [71, 78, 132, 224, 144, 134],
        [82, 77, 103, 191, 195, 192],
        [114, 88, 84, 128, 220, 254],
        [197, 126, 85, 91, 128, 168],
        [227, 193, 107, 80, 87, 108]]),
    (315, 45): np.array([
        [182, 195, 239, 144, 2, 1],
        [184, 192, 226, 170, 23, 5],
        [193, 192, 206, 206, 102, 79],
        [215, 199, 191, 209, 241, 227],
        [252, 215, 189, 198, 224, 239],
        [152, 206, 204, 194, 198, 207]]),
}


def _north_up_raster(data, cellsize_x=10.0, cellsize_y=10.0):
    rows, cols = data.shape
    return xr.DataArray(
        data, dims=['y', 'x'],
        coords={'y': np.arange(rows)[::-1] * cellsize_y,
                'x': np.arange(cols) * cellsize_x})


@pytest.mark.parametrize("azimuth,altitude", list(_GDAL_HILLSHADE_3778))
def test_hillshade_matches_gdaldem(azimuth, altitude):
    """North-up hillshade agrees with real gdaldem output (issue #3778)."""
    raster = _north_up_raster(_GDAL_DEM_3778, cellsize_x=10.0, cellsize_y=20.0)
    result = hillshade(raster, azimuth=azimuth, angle_altitude=altitude)
    scaled = 1 + 254 * result.data[1:-1, 1:-1]
    assert_allclose(scaled, _GDAL_HILLSHADE_3778[(azimuth, altitude)],
                    atol=1.0)


# 45 degree planes on a north-up grid with 10 m cells: name -> (elevation
# as a function of (x, y) ground coordinates, azimuth the slope faces).
_FACING_3778 = {
    'north': (lambda x, y: -y, 0),
    'east': (lambda x, y: -x, 90),
    'south': (lambda x, y: y, 180),
    'west': (lambda x, y: x, 270),
}

_LAYOUTS_3778 = {
    'north_up': lambda r: r,
    'y_ascending': lambda r: r.sortby('y'),
    'x_descending': lambda r: r.sortby('x', ascending=False),
    'both_flipped': lambda r: r.sortby('y').sortby('x', ascending=False),
}

_BACKENDS_3778 = [
    'numpy',
    pytest.param('dask+numpy', marks=dask_array_available),
    pytest.param('cupy', marks=cuda_and_cupy_available),
    pytest.param('dask+cupy',
                 marks=[dask_array_available, cuda_and_cupy_available]),
]


def _to_backend(raster, backend):
    data = raster.data
    if 'cupy' in backend:
        import cupy
        data = cupy.asarray(data)
    if 'dask' in backend:
        import dask.array as da
        data = da.from_array(data, chunks=(4, 4))
    return raster.copy(data=data)


def _to_numpy(result):
    data = result.data
    if hasattr(data, 'compute'):
        data = data.compute()
    if hasattr(data, 'get'):
        data = data.get()
    return np.asarray(data)


@pytest.mark.parametrize("backend", _BACKENDS_3778)
@pytest.mark.parametrize("layout", list(_LAYOUTS_3778))
@pytest.mark.parametrize("facing", list(_FACING_3778))
def test_hillshade_slope_faces_the_sun(facing, layout, backend):
    """A 45 degree slope is fully lit by a sun at 45 degrees on the side
    it faces and dark from the opposite side, however the raster is
    stored (issue #3778)."""
    surface, facing_azimuth = _FACING_3778[facing]
    y = np.arange(9)[::-1] * 10.0
    x = np.arange(9) * 10.0
    xx, yy = np.meshgrid(x, y)
    raster = xr.DataArray(surface(xx, yy), dims=['y', 'x'],
                          coords={'y': y, 'x': x})
    raster = _to_backend(_LAYOUTS_3778[layout](raster), backend)

    lit = _to_numpy(hillshade(raster, azimuth=facing_azimuth,
                              angle_altitude=45))
    dark = _to_numpy(hillshade(raster, azimuth=(facing_azimuth + 180) % 360,
                               angle_altitude=45))
    side = _to_numpy(hillshade(raster, azimuth=(facing_azimuth + 90) % 360,
                               angle_altitude=45))

    interior = (slice(1, -1), slice(1, -1))
    assert_allclose(lit[interior], 1.0, atol=1e-6)
    assert_allclose(dark[interior], 0.0, atol=1e-6)
    assert_allclose(side[interior], 0.5, atol=1e-6)


@pytest.mark.parametrize("layout", ['y_ascending', 'x_descending',
                                    'both_flipped'])
@pytest.mark.parametrize("azimuth", [0, 45, 225, 315])
def test_hillshade_independent_of_storage_order(layout, azimuth):
    """The same surface gives the same shading at the same location
    whichever way its axes are stored (issue #3778)."""
    rng = np.random.default_rng(3778)
    north_up = _north_up_raster(rng.random((12, 15)) * 100,
                                cellsize_x=10.0, cellsize_y=20.0)
    expected = hillshade(north_up, azimuth=azimuth)
    result = hillshade(_LAYOUTS_3778[layout](north_up), azimuth=azimuth)
    assert_allclose(result.sortby('y', ascending=False).sortby('x').data,
                    expected.data, atol=1e-6, equal_nan=True)


def test_hillshade_without_coords_is_north_up():
    """A DataArray with no coordinates is read as north-up (issue #3778)."""
    rng = np.random.default_rng(3778)
    data = rng.random((10, 12)) * 10
    bare = xr.DataArray(data, dims=['y', 'x'])
    north_up = _north_up_raster(data, cellsize_x=1.0, cellsize_y=1.0)
    assert_allclose(hillshade(bare).data, hillshade(north_up).data,
                    atol=1e-6, equal_nan=True)


def test_hillshade_reads_axes_by_position_not_name():
    """Orientation comes from the last two dims whatever they are called
    (issue #3778)."""
    rng = np.random.default_rng(3778)
    north_up = _north_up_raster(rng.random((10, 12)) * 100)
    renamed = north_up.rename(y='northing', x='easting')
    flipped = renamed.sortby('northing')
    expected = hillshade(north_up).data
    assert_allclose(hillshade(renamed).data, expected,
                    atol=1e-6, equal_nan=True)
    assert_allclose(hillshade(flipped).sortby('northing', ascending=False).data,
                    expected, atol=1e-6, equal_nan=True)


def test_hillshade_negative_res_attr_does_not_flip():
    """Orientation comes from the coordinates; a signed ``res`` attribute
    such as (10, -10) only supplies the cell size (issue #3778)."""
    rng = np.random.default_rng(3778)
    north_up = _north_up_raster(rng.random((10, 12)) * 100)
    signed = north_up.assign_attrs(res=(10.0, -10.0))
    assert_allclose(hillshade(signed).data, hillshade(north_up).data,
                    atol=1e-6, equal_nan=True)


@dask_array_available
@pytest.mark.parametrize("size", [(2, 4), (10, 15)])
@pytest.mark.parametrize(
    "dtype", [np.int32, np.int64, np.float32, np.float64])
def test_hillshade_numpy_equals_dask_numpy(random_data):
    numpy_agg = create_test_raster(random_data, backend='numpy')
    dask_agg = create_test_raster(random_data, backend='dask')
    assert_numpy_equals_dask_numpy(numpy_agg, dask_agg, hillshade)


@cuda_and_cupy_available
@pytest.mark.parametrize("size", [(2, 4), (10, 15)])
@pytest.mark.parametrize(
    "dtype", [np.int32, np.int64, np.float32, np.float64])
def test_hillshade_gpu_equals_cpu(random_data):
    numpy_agg = create_test_raster(random_data, backend='numpy')
    cupy_agg = create_test_raster(random_data, backend='cupy')
    assert_numpy_equals_cupy(numpy_agg, cupy_agg, hillshade, rtol=1e-6)


@dask_array_available
@cuda_and_cupy_available
@pytest.mark.parametrize("size", [(2, 4), (10, 15)])
@pytest.mark.parametrize(
    "dtype", [np.int32, np.int64, np.float32, np.float64])
def test_hillshade_numpy_equals_dask_cupy(random_data):
    numpy_agg = create_test_raster(random_data, backend='numpy')
    dask_cupy_agg = create_test_raster(random_data, backend='dask+cupy')
    assert_numpy_equals_dask_cupy(numpy_agg, dask_cupy_agg, hillshade,
                                  atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not has_rtx(), reason="RTX not available")
def test_hillshade_rtx_with_shadows(data_gaussian):
    import cupy

    tall_gaussian = 400*data_gaussian
    cpu = hillshade(_make_raster(tall_gaussian))

    tall_gaussian_cupy = cupy.asarray(tall_gaussian)
    raster_gpu = _make_raster(tall_gaussian)
    raster_gpu.data = tall_gaussian_cupy
    rtx = hillshade(raster_gpu)
    rtx.data = cupy.asnumpy(rtx.data)

    assert cpu.shape == rtx.shape
    nhalf = cpu.shape[0] // 2

    # Quadrant nearest sun direction should be almost identical.
    quad_cpu = cpu.data[nhalf::, ::nhalf]
    quad_rtx = cpu.data[nhalf::, ::nhalf]
    assert_allclose(quad_cpu, quad_rtx, atol=0.03)

    # Opposite diagonal should be in shadow.
    diag_cpu = np.diagonal(cpu.data[::-1])[nhalf:]
    diag_rtx = np.diagonal(rtx.data[::-1])[nhalf:]
    assert_array_less(diag_rtx, diag_cpu + 1e-3)


@dask_array_available
def test_boundary_modes(data_gaussian):
    numpy_agg = create_test_raster(data_gaussian, backend='numpy')
    dask_agg = create_test_raster(data_gaussian, backend='dask+numpy')
    assert_boundary_mode_correctness(numpy_agg, dask_agg, hillshade)


@dask_array_available
@pytest.mark.parametrize("boundary", ['nan', 'nearest', 'reflect', 'wrap'])
@pytest.mark.parametrize("size,chunks", [
    ((6, 8), (3, 4)),
    ((7, 9), (3, 3)),
    ((10, 15), (5, 5)),
    ((10, 15), (10, 15)),
    ((5, 5), (2, 2)),
])
def test_boundary_numpy_equals_dask(boundary, size, chunks):
    rng = np.random.default_rng(42)
    data = rng.random(size).astype(np.float64) * 500
    numpy_agg = create_test_raster(data, backend='numpy')
    dask_agg = create_test_raster(data, backend='dask+numpy', chunks=chunks)
    np_result = hillshade(numpy_agg, boundary=boundary)
    da_result = hillshade(dask_agg, boundary=boundary)
    np.testing.assert_allclose(
        np_result.data, da_result.data.compute(), equal_nan=True, rtol=1e-5)


@dask_array_available
@pytest.mark.parametrize("boundary", ['nearest', 'reflect', 'wrap'])
def test_boundary_no_nan_edges(boundary):
    """Non-nan modes produce no NaN output when source has no NaN."""
    rng = np.random.default_rng(99)
    data = rng.random((12, 14)).astype(np.float64) * 100
    numpy_agg = create_test_raster(data, backend='numpy')
    dask_agg = create_test_raster(data, backend='dask+numpy', chunks=(4, 7))
    np_result = hillshade(numpy_agg, boundary=boundary)
    da_result = hillshade(dask_agg, boundary=boundary)
    assert not np.any(np.isnan(np_result.data))
    assert not np.any(np.isnan(da_result.data.compute()))
    np.testing.assert_allclose(
        np_result.data, da_result.data.compute(), equal_nan=True, rtol=1e-5)


def test_boundary_invalid():
    data = np.ones((4, 5), dtype=np.float32)
    agg = _make_raster(data)
    with pytest.raises(ValueError, match="boundary must be one of"):
        hillshade(agg, boundary='invalid')
