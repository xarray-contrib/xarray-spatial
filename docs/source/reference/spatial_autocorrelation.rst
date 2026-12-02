.. _reference.spatial_autocorrelation:

***********************
Spatial autocorrelation
***********************

Global Moran's I
================

``xrspatial.experimental.moran`` measures similarity between neighbouring
raster values. This experimental API supports NumPy, CuPy, Dask+NumPy and
Dask+CuPy. It currently provides rook/queen contiguity, with binary or
row-standardized weights. Distance-band weights, local statistics and
significance tests are outside this initial implementation.

The result is a dimensionless, zero-dimensional DataArray. Raster coordinates
and spatial attributes are dropped. Dask results stay lazy until computed;
neighbourhood calculations cross chunk boundaries using a one-cell overlap.

.. code-block:: python

    import xarray as xr
    from xrspatial.experimental import moran

    raster = xr.DataArray([[0., 1.], [1., 0.]], dims=('y', 'x'))
    result = moran(raster, connectivity=4)
    assert result.item() == -1.0

    lazy = moran(raster.chunk({'y': 1, 'x': 1}), connectivity=4)
    assert lazy.compute().item() == -1.0

Non-finite cells and their incident edges are excluded. Isolated finite cells
remain part of the observation count, mean and variance, with zero spatial
weight. Constant rasters and rasters without connected finite pairs return NaN.
Moran's I is not generally bounded by [-1, 1], and a positive result alone does
not establish statistical significance.

.. autofunction:: xrspatial.experimental.moran
