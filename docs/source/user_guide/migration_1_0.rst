.. _migration_1_0:

**********************************
Migrating from 0.x to 1.0
**********************************

xarray-spatial 1.0.0 removes the keyword and function aliases that 0.10.x had
deprecated. Each one warned with a ``DeprecationWarning`` that named its
replacement; from 1.0.0 the old spelling raises ``TypeError`` (for keyword
arguments) or ``AttributeError`` / ``ImportError`` (for functions).

Two bug fixes also change what some calls return; see `Changed results`_
below. Everything else on the public surface is unchanged. If your code ran
on 0.10.20 without warnings, it still runs on 1.0.0.

Removed aliases
===============

.. list-table::
   :header-rows: 1
   :widths: 40 40 20

   * - Removed in 1.0.0
     - Use instead
     - Deprecated since
   * - ``xrspatial.basins`` / ``xrspatial.hydro.basins`` / ``basins_d8`` / ``.xrs.basins()``
     - ``basin`` / ``basin_d8`` / ``.xrs.basin()``
     - 0.10.2
   * - ``crop(zones_ids=...)`` and ``.xrs.crop(zones, zones_ids=...)``
     - ``crop(zone_ids=...)`` / ``.xrs.crop(zones, zone_ids=...)``
     - 0.10.1
   * - ``focal.apply(raster=...)`` and ``hotspots(raster=...)``
     - ``agg=``
     - 0.10.2
   * - ``natural_breaks(agg, k, name, num_sample)`` positional ``num_sample``
     - ``natural_breaks(agg, k, num_sample=...)``
     - 0.10.11
   * - ``rasterize(use_cuda=...)``
     - ``rasterize(gpu=...)``
     - 0.10.7
   * - ``reproject(src_vertical_crs=..., tgt_vertical_crs=...)``
     - ``source_vertical_crs=``, ``target_vertical_crs=``
     - 0.10.2
   * - ``open_geotiff(mask_nodata=...)``
     - ``open_geotiff(masked=...)``. Note the default is ``False``.
     - 0.10.5
   * - ``open_geotiff(name=...)``
     - ``open_geotiff(default_name=...)``
     - 0.10.5
   * - ``open_geotiff(mask_and_scale=...)``
     - ``open_geotiff(unpack=...)``
     - 0.10.7
   * - ``plot_geotiff(...)``
     - ``da.xrs.plot(...)``
     - 0.10.0
   * - ``owa(criterion_weights=...)``
     - ``owa(weights=...)``. ``weights`` is now required.
     - 0.10.7

Two private helpers also lost old spellings: the VRT writer's ``vrt_path=``
and ``crs_wkt=`` (now ``path=`` and ``crs=``) and the GPU reader's
``gpu='auto'`` / ``gpu='strict'`` (now ``on_gpu_failure=``). Neither was
part of the public surface; ``open_geotiff`` takes ``gpu=True`` and
``on_gpu_failure='auto'|'strict'`` as before.

Changed results
===============

Neither of these had a deprecation warning, so the check in the next section
will not find them.

- ``convolve_2d``, ``convolution_2d``, ``focal.mean``, ``focal.apply`` and
  ``focal_stats`` promote ``int32``, ``uint32``, ``int64`` and ``uint64``
  rasters to ``float64``. 0.10.x promoted them to ``float32``, which lost
  precision for values above 2**24. The output dtype for those inputs is
  now ``float64`` and working memory doubles. Narrower integers still go
  to ``float32`` and float inputs keep their dtype.
- ``surface_direction(method='geodesic')`` returns the initial great-circle
  bearing to the target. 0.10.x computed the bearing from row and column
  offsets, which was wrong away from the equator and across the
  antimeridian. Planar results are unchanged.

Finding the old spellings
=========================

Run your test suite on 0.10.20 with warnings turned into errors:

.. code-block:: bash

    python -W error::DeprecationWarning -m pytest

Every failure points at a line in the table above.

See the :ref:`stability policy <user_guide.stability_policy>` for how
deprecations work from 1.0 on.
