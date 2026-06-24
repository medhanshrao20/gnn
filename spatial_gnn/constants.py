"""Shared constants for the spatial GNN pipeline."""

STATION_ORDER = [
    "BRAGE",
    "GJOAFELTET",
    "GRANEFELTET",
    "HEIDRUN",
    "KVITEBJORNFELTET",
    "NORNE",
    "OSEBERG_C",
    "OSEBERG_SOR",
    "SLEIPNER_A",
    "SNORRE_B",
    "STATFJORD_A",
    "TROLL_A",
    "VISUNDFELTET",
]

FEATURE_COLUMNS = [
    "air_temperature_mean",
    "air_temperature_std",
    "relative_humidity_mean",
    "relative_humidity_std",
    "wind_speed_mean",
    "wind_speed_std",
    "dew_point_temperature_mean",
    "dew_point_temperature_std",
    "wind_from_direction_circ_mean",
    "wind_from_direction_circ_std",
    "wind_speed_p10",
    "wind_speed_p90",
]

CORRELATION_FEATURES = [
    "air_temperature",
    "relative_humidity",
    "wind_speed",
    "dew_point_temperature",
    "wind_from_direction",
]
