from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen, urlretrieve
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr


BUCKET = "noaa-goes19"
PRODUCT = "ABI-L2-CMIPF"
DATA_DIR = Path("dados")
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
BAND_FOR_CLOUD_TOP_TEMP = "C13"
CENTER_LAT = -26.433762672476718
CENTER_LON = -49.155365858144634
RADIUS_KM = 30.0
ZOOM_FACTOR = 3.0
# Proxy thresholds from IR cloud-top brightness temperature (C13).
# 235 K (~ -38.15 C) is commonly used as deep-convection indicator.
RAIN_BT_THRESHOLD_C = -38.15
HEAVY_RAIN_BT_THRESHOLD_C = -52.0


def _list_common_prefixes(prefix: str, delimiter: str = "/") -> list[str]:
    """List child prefixes under prefix using ListObjectsV2 + delimiter."""
    base_url = f"https://{BUCKET}.s3.amazonaws.com"
    token = None
    prefixes: list[str] = []

    while True:
        params = {
            "list-type": 2,
            "prefix": prefix,
            "delimiter": delimiter,
            "max-keys": 1000,
        }
        if token:
            params["continuation-token"] = token

        list_url = f"{base_url}?{urlencode(params)}"
        with urlopen(list_url) as response:
            xml_data = response.read()

        root = ET.fromstring(xml_data)

        for item in root.findall("s3:CommonPrefixes", NS):
            child_prefix = item.findtext("s3:Prefix", default="", namespaces=NS)
            if child_prefix:
                prefixes.append(child_prefix)

        is_truncated = root.findtext("s3:IsTruncated", default="false", namespaces=NS).lower() == "true"
        if not is_truncated:
            break

        token = root.findtext("s3:NextContinuationToken", default="", namespaces=NS)
        if not token:
            break

    return prefixes


def _iter_objects(prefix: str):
    """Iterate objects for a given prefix."""
    base_url = f"https://{BUCKET}.s3.amazonaws.com"
    token = None

    while True:
        params = {
            "list-type": 2,
            "prefix": prefix,
            "max-keys": 1000,
        }
        if token:
            params["continuation-token"] = token

        list_url = f"{base_url}?{urlencode(params)}"
        with urlopen(list_url) as response:
            xml_data = response.read()

        root = ET.fromstring(xml_data)

        for content in root.findall("s3:Contents", NS):
            key = content.findtext("s3:Key", default="", namespaces=NS)
            if key:
                yield key

        is_truncated = root.findtext("s3:IsTruncated", default="false", namespaces=NS).lower() == "true"
        if not is_truncated:
            break

        token = root.findtext("s3:NextContinuationToken", default="", namespaces=NS)
        if not token:
            break


def _find_latest_key_today() -> str:
    # NOAA organizes by Julian day: ABI-L2-CMIPF/YYYY/DDD/HH/
    now_utc = datetime.now(timezone.utc)
    year = now_utc.strftime("%Y")
    julian_day = now_utc.strftime("%j")
    day_prefix = f"{PRODUCT}/{year}/{julian_day}/"

    hours = _list_common_prefixes(day_prefix)
    if not hours:
        raise RuntimeError(f"Nenhum dado encontrado para hoje em {day_prefix}")

    latest_hour = max(hours)

    latest_key = None
    for key in _iter_objects(latest_hour):
        # Cloud-top temperature comes from IR brightness temperature files.
        if f"-M6{BAND_FOR_CLOUD_TOP_TEMP}_" not in key:
            continue
        if latest_key is None or key > latest_key:
            latest_key = key

    if not latest_key:
        raise RuntimeError(
            f"Nenhum arquivo da banda {BAND_FOR_CLOUD_TOP_TEMP} encontrado em {latest_hour}"
        )

    return latest_key


def _haversine_km(lat1, lon1, lat2, lon2):
    earth_radius_km = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2.0) ** 2
    )
    return 2.0 * earth_radius_km * np.arcsin(np.sqrt(a))


def _region_mask_by_radius(ds: xr.Dataset, center_lat: float, center_lon: float, radius_km: float):
    try:
        from pyproj import Proj
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Dependencia ausente: pyproj. Instale com: pip install -r requirements.txt"
        ) from exc

    if "goes_imager_projection" not in ds:
        raise RuntimeError("Variavel 'goes_imager_projection' nao encontrada no arquivo.")
    if "x" not in ds or "y" not in ds:
        raise RuntimeError("Coordenadas x/y nao encontradas no arquivo.")

    proj = ds["goes_imager_projection"].attrs
    geos = Proj(
        proj="geos",
        h=proj["perspective_point_height"],
        lon_0=proj["longitude_of_projection_origin"],
        sweep=proj["sweep_angle_axis"],
        a=proj["semi_major_axis"],
        b=proj["semi_minor_axis"],
    )

    sat_height = proj["perspective_point_height"]
    x_m = ds["x"].values * sat_height
    y_m = ds["y"].values * sat_height
    xx, yy = np.meshgrid(x_m, y_m)

    lons, lats = geos(xx, yy, inverse=True)
    distance_km = _haversine_km(center_lat, center_lon, lats, lons)

    return (distance_km <= radius_km) & np.isfinite(lats) & np.isfinite(lons)


def _classify_rain_from_cloud_top(temp_region_c: np.ndarray) -> tuple[str, float, float]:
    valid = np.isfinite(temp_region_c)
    if not np.any(valid):
        return "Sem dados validos para inferir chuva", 0.0, 0.0

    cold_fraction = float(np.mean(temp_region_c[valid] <= RAIN_BT_THRESHOLD_C) * 100.0)
    very_cold_fraction = float(np.mean(temp_region_c[valid] <= HEAVY_RAIN_BT_THRESHOLD_C) * 100.0)

    if cold_fraction >= 10.0 or very_cold_fraction >= 3.0:
        return "CHUVA PROVAVEL na regiao", cold_fraction, very_cold_fraction
    return "NAO ha sinal forte de chuva pela temperatura do topo das nuvens", cold_fraction, very_cold_fraction


def open_image_from_nc(nc_path: Path) -> None:
    ds = xr.open_dataset(nc_path)
    try:
        if "CMI" not in ds:
            raise RuntimeError(f"Variavel 'CMI' nao encontrada em {nc_path}")

        cmi_k = ds["CMI"].values
        temp_c = cmi_k - 273.15
        region_mask = _region_mask_by_radius(ds, CENTER_LAT, CENTER_LON, RADIUS_KM)
        temp_region_c = np.where(region_mask, temp_c, np.nan)

        valid = np.isfinite(temp_region_c)
        if not np.any(valid):
            raise RuntimeError("Nenhum pixel valido encontrado dentro do raio configurado.")

        tmin = float(np.nanmin(temp_region_c))
        tmean = float(np.nanmean(temp_region_c))
        tmax = float(np.nanmax(temp_region_c))
        rain_msg, cold_frac, very_cold_frac = _classify_rain_from_cloud_top(temp_region_c)
        print(
            f"Regiao (lat={CENTER_LAT}, lon={CENTER_LON}, raio={RADIUS_KM} km) "
            f"-> Tmin={tmin:.2f} °C, Tmed={tmean:.2f} °C, Tmax={tmax:.2f} °C"
        )
        print(
            f"{rain_msg} | area <= {RAIN_BT_THRESHOLD_C:.2f} C: {cold_frac:.1f}% | "
            f"area <= {HEAVY_RAIN_BT_THRESHOLD_C:.2f} C: {very_cold_frac:.1f}%"
        )

        plt.figure(figsize=(8, 8))
        img = plt.imshow(temp_region_c, cmap="turbo", vmin=-90, vmax=40)
        # Focus the view on the valid masked region instead of the image center.
        ys, xs = np.where(np.isfinite(temp_region_c))
        if ys.size > 0 and xs.size > 0:
            xmin, xmax = int(xs.min()), int(xs.max())
            ymin, ymax = int(ys.min()), int(ys.max())
            center_x = (xmin + xmax) // 2
            center_y = (ymin + ymax) // 2
            region_w = max(1, xmax - xmin + 1)
            region_h = max(1, ymax - ymin + 1)

            # ZOOM_FACTOR:
            # 1.0 = more context around the selected region
            # >1.0 = progressively closer zoom on the selected region
            context_scale = max(0.25, 2.0 / ZOOM_FACTOR)
            half_w = max(30, int(region_w * context_scale))
            half_h = max(30, int(region_h * context_scale))

            width = temp_region_c.shape[1]
            height = temp_region_c.shape[0]
            x0 = max(0, center_x - half_w)
            x1 = min(width - 1, center_x + half_w)
            y0 = max(0, center_y - half_h)
            y1 = min(height - 1, center_y + half_h)

            plt.xlim(x0, x1)
            plt.ylim(y1, y0)
        cbar = plt.colorbar(img)
        cbar.set_label("Temperatura de brilho no topo das nuvens (°C)")
        plt.title(
            f"GOES-19 {PRODUCT} {BAND_FOR_CLOUD_TOP_TEMP} - Topo de nuvem (°C)\n"
            f"Centro: ({CENTER_LAT}, {CENTER_LON}) | Raio: {RADIUS_KM} km | Zoom: {ZOOM_FACTOR}x"
        )
        plt.tight_layout()
        plt.show()
    finally:
        ds.close()


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    key = _find_latest_key_today()
    file_name = Path(key).name
    destination = DATA_DIR / file_name

    file_url = f"https://{BUCKET}.s3.amazonaws.com/{key}"
    print(f"Arquivo mais recente de hoje: {key}")
    print(f"Baixando para: {destination}")

    urlretrieve(file_url, destination)

    print("Download concluido.")
    open_image_from_nc(destination)


if __name__ == "__main__":
    main()
