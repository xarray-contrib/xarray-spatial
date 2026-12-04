from xrspatial.experimental import moran

from .common import get_xr_dataarray


class GlobalMoran:
    params = ([300, 1000], ['numpy', 'cupy', 'dask', 'dask+cupy'], [4, 8])
    param_names = ('nx', 'type', 'connectivity')

    def setup(self, nx, type, connectivity):
        self.agg = get_xr_dataarray((nx, nx), type, include_nan=True)

    def time_moran(self, nx, type, connectivity):
        result = moran(self.agg, connectivity=connectivity).data
        if hasattr(result, 'compute'):
            result = result.compute()
        if hasattr(result, 'get'):
            result.get()
