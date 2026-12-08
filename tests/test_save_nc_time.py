import numpy as np
import pytest
from netCDF4 import Dataset

from .test_sediment_exchange import make_model


@pytest.mark.parametrize("fmt", ["NETCDF3_CLASSIC", "NETCDF3_64BIT", "NETCDF4_CLASSIC", "NETCDF4"])
def test_elapsed_seconds_and_data(tmp_path, fmt):
    model = make_model("GP1991field", False)
    series = tmp_path / "flow.nc"
    snapshots = []
    for i, dt in enumerate((0, 0.25, 0.375)):
        if dt:
            model.run_one_step(dt)
        frame = tmp_path / f"tc{i:04d}.nc"
        model.save_nc(frame, format=fmt)
        model.save_nc(series, format=fmt, append=True)
        with Dataset(frame) as ds:
            assert ds["time"][0] == [0, 0.25, 0.625][i]
            assert ds["time"].axis == "T"
            assert ds["time"].units.startswith("seconds since")
            for key in set(ds.variables) - {"ni", "nj", "time"}:
                assert ds[key].dimensions == ("time", "nj", "ni")
            snapshots.append(ds["flow__depth"][0])
            np.testing.assert_array_equal(snapshots[-1].ravel(), model.h)
    with Dataset(series) as ds:
        np.testing.assert_array_equal(ds["time"][:], [0, 0.25, 0.625])
        np.testing.assert_array_equal(ds["flow__depth"][:], snapshots)


def test_override_overwrite_and_rejected_append(tmp_path):
    model = make_model("GP1991field", False)
    path = tmp_path / "test.nc"
    model.save_nc(path, 42.5)
    model.save_nc(path, 116.25)
    with pytest.raises(ValueError, match="increase"):
        model.save_nc(path, 116.25, append=True)
    with pytest.raises(ValueError, match="finite"):
        model.save_nc(path, np.nan)
    with Dataset(path) as ds:
        np.testing.assert_array_equal(ds["time"][:], [116.25])


def test_append_does_not_modify_old_snapshot(tmp_path):
    model = make_model("GP1991field", False)
    path = tmp_path / "old.nc"
    with Dataset(path, "w") as ds:
        ds.createDimension("t", 1)
        ds.createVariable("t", "f8", ("t",))[:] = 50
    with pytest.raises(ValueError, match="timed save_nc"):
        model.save_nc(path, time=100, append=True)
    with Dataset(path) as ds:
        np.testing.assert_array_equal(ds["t"][:], [50])
