import numpy as np
import pandas as pd
from easy_vic_build import logger
from easy_vic_build.tools.nested_basin_func.nested_basin_func import get_all_upstreams, get_topo_order
from GRB_build_evb_dir import build_modeling_dir

# general info
scalemap = {
    "3km": 0.025,
    "6km": 0.055,
    "8km": 0.072,
    "12km": 0.11,
    "1_32_deg": 1/32,  # ~3.5km
    "1_20_deg": 1/20,  # ~5.5km, 0.05deg
    "1_16_deg": 1/16,  # ~7km, 0.0625deg
    "1_14_deg": 1/14,  # ~8km, 0.071deg
    "1_12_deg": 1/12,  # ~9.2km, 0.083deg
    
    # used scales
    "1_10_deg": 1/10,  # ~11km, 0.1deg (CMFD scale)
    "1_8_deg": 1/8,  # ~13.8km, 0.125deg, maybe the prefer scale
    "1_6_deg": 1/6, # ~18.5km, 0.166deg
    "1_5_deg": 1/5, # ~22.2km, 0.2deg
    "1_4_deg": 1/4,  # ~27km, 0.25deg
    "1_2_deg": 1/2,  # ~55km, 0.5deg
    "1_deg": 1, # ~111km, 1deg
    "1_grid": None,
}

# set stations
station_name = "06934000"  # control total basin
station_names = ["06934000"]
basin_index = 397

# station_coords = {
#     # "wuhou": (33.146500, 106.616666),
#     "hanzhong": (33.049000, 107.023315),
#     "yangxian": (33.218708, 107.536583),
#     "youshui": (33.267975, 107.766781),
#     "lianghekou": (33.26325, 108.06896),
#     "shiquan": (33.038635, 108.240737),
# }  # modified

# nest_upstream_map = {
#     "hanzhong": [],
#     "yangxian": ["hanzhong"],
#     "youshui": [],
#     "lianghekou": [],
#     "shiquan": ["hanzhong", "yangxian", "youshui", "lianghekou"],
# }

# topo_station_order = get_topo_order(station_names, nest_upstream_map)


# station_coords_df = pd.DataFrame({
#     "station_name": station_names,
#     "lat": [station_coords[name][0] for name in station_names],
#     "lon": [station_coords[name][1] for name in station_names],
# })

# boundary = [105.6, 32, 109, 34.8]

# basin_outlets_reference_i_map = {
#     "hanzhong": 0, "yangxian": 1,
#     "youshui": 2, "lianghekou": 3, "shiquan": 4,
# }

# set configuration
model_scale = "6km" # "12km"
timestep = "H"
timestep_evaluate = "D"

date_period=["19980101 00:00:00", "20101231 23:00:00"]
warmup_date_period = ["19980101 00:00:00", "19991231 21:00:00"]
calibrate_date_period = ["20000101 00:00:00", "20071231 21:00:00"]
verify_date_period = ["20080101 00:00:00", "20101231 21:00:00"]

date = pd.date_range(date_period[0], date_period[1], freq=timestep)
warmup_date = pd.date_range(warmup_date_period[0], warmup_date_period[1], freq=timestep)
calibrate_date = pd.date_range(calibrate_date_period[0], calibrate_date_period[1], freq=timestep)
verify_date = pd.date_range(verify_date_period[0], verify_date_period[1], freq=timestep)

date_evaluate = pd.date_range(date_period[0], date_period[1], freq=timestep_evaluate)
warmup_date_evaluate = pd.date_range(warmup_date_period[0], warmup_date_period[1], freq=timestep_evaluate)
calibrate_date_evaluate = pd.date_range(calibrate_date_period[0], calibrate_date_period[1], freq=timestep_evaluate)
verify_date_evaluate = pd.date_range(verify_date_period[0], verify_date_period[1], freq=timestep_evaluate)

reverse_lat=True

# set scale level
grid_res_level0= 0.00833
grid_res_level1=scalemap[model_scale]
grid_res_level2=scalemap[model_scale]  # to be consistent with level1

# build evb
try:
    evb_dir_hydroanalysis = build_modeling_dir(subname="hydroanalysis")
except:
    logger.info("hydroanalysis dir exists")
    
try:
    evb_dir_modeling = build_modeling_dir(subname=f"{station_name}_{model_scale}")
except:
    logger.info("modeling dir exists")
    
evb_dir_modeling_12km = build_modeling_dir(subname=f"{station_name}_12km")
evb_dir_modeling_8km = build_modeling_dir(subname=f"{station_name}_8km")
evb_dir_modeling_6km = build_modeling_dir(subname=f"{station_name}_6km")