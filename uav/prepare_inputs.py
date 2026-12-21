"""
Thermal VRTs for the Tabernacle drone ATI runs.

The May 9 orthomosaics store empty collar pixels as exactly 1.0 C. That is
not a surface temperature (the real night distribution starts several degrees
warmer, and the histogram has an empty gap after the spike at 1). A VRT marks
1.0 as no-data so the Pisgah reader drops those pixels. The multispectral
mosaics are already MAPIR-panel reflectance in [0, 1]; they are used as-is.

The thermal mosaics are the day and night entries of `tabernacle_sites` in
config.yaml. VRTs are written to inputs/ beside this script, which is where
run_tabernacle_ati.py reads them.

    python prepare_inputs.py
"""
from pathlib import Path
import numpy as np
import rasterio

import drone_io

VRT_DIR = Path(__file__).resolve().parent / "inputs"


def thermal_mosaics() -> dict[str, Path]:
    sites = drone_io.load_config().get("tabernacle_sites") or {}
    if not sites:
        raise SystemExit(f"No tabernacle_sites in {drone_io.config_file()}; copy config.example.yaml first.")
    return {path.stem: path
            for spec in sites.values()
            for path in (drone_io.config_path(spec["day"]), drone_io.config_path(spec["night"]))}


def fill_report(path: Path) -> None:
    with rasterio.open(path) as src:
        a = src.read(1, out_shape=(max(1, src.height // 30), max(1, src.width // 30)),
                     masked=False).astype("float64")
    finite = a[np.isfinite(a)]
    n = finite.size
    n1 = int(np.sum(finite == 1.0))
    n_gap = int(np.sum((finite > 1.0) & (finite < 3.0)))
    print(f"{path.name}: n={n} exactly_1={n1} ({100.0 * n1 / n:.1f}%)  "
          f"between_1_and_3={n_gap} ({100.0 * n_gap / n:.2f}%)")


def write_vrt(src_path: Path, vrt_path: Path) -> None:
    with rasterio.open(src_path) as src:
        t = src.transform
        w, h = src.width, src.height
    geo = f"{t.c},{t.a},{t.b},{t.f},{t.d},{t.e}"
    # WKT so a LOCAL_CS tag on the source is not what the VRT advertises.
    srs = (
        'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],'
        'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4326"]]'
    )
    xml = f"""<VRTDataset rasterXSize="{w}" rasterYSize="{h}">
  <SRS>{srs}</SRS>
  <GeoTransform>{geo}</GeoTransform>
  <VRTRasterBand dataType="Float32" band="1">
    <NoDataValue>1</NoDataValue>
    <SimpleSource>
      <SourceFilename relativeToVRT="0">{src_path}</SourceFilename>
      <SourceBand>1</SourceBand>
      <SourceProperties RasterXSize="{w}" RasterYSize="{h}" DataType="Float32"/>
      <SrcRect xOff="0" yOff="0" xSize="{w}" ySize="{h}"/>
      <DstRect xOff="0" yOff="0" xSize="{w}" ySize="{h}"/>
      <NODATA>1</NODATA>
    </SimpleSource>
  </VRTRasterBand>
</VRTDataset>
"""
    vrt_path.write_text(xml)
    with rasterio.open(vrt_path) as src:
        a = src.read(1, out_shape=(max(1, src.height // 40), max(1, src.width // 40)),
                     masked=True)
        data = np.ma.compressed(a).astype("float64")
        data = data[np.isfinite(data)]
    still = int(np.sum(data == 1.0)) if data.size else 0
    print(f"  wrote {vrt_path.name}: nodata check remaining_ones={still} "
          f"median={np.median(data):.2f}" if data.size else f"  wrote {vrt_path.name}: empty")


def main() -> None:
    VRT_DIR.mkdir(parents=True, exist_ok=True)
    for name, path in thermal_mosaics().items():
        fill_report(path)
        write_vrt(path, VRT_DIR / f"{name}.vrt")


if __name__ == "__main__":
    main()
