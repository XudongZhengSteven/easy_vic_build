# code: utf-8
# author: Xudong Zheng
# email: z786909151@163.com

import os
import geopandas as gpd

from easy_vic_build.tools.dpc_func.basin_grid_class import Basins, Grids
from easy_vic_build.tools.dpc_func.basin_grid_func import build_grid_shp, createGridForBasin, shift_grids
from easy_vic_build.tools.dpc_func.dpc_base import dataProcess_base
from easy_vic_build.tools.dpc_func.dpc_subclass import dataProcess_VIC_level0, dataProcess_VIC_level1, dataProcess_VIC_level2, dataProcess_VIC_level3
from easy_vic_build.tools.decoractors import processing_step
from easy_vic_build.tools.dpc_func.extractData_func import Extract_UMD_1km
from easy_vic_build.tools.utilities import read_one_HCDN_basin_shp, check_and_mkdir

from GRB_extractData_func import Extract_ERA5_SoilTemperature, Extract_MODIS_BSA, Extract_MODIS_NDVI, Extract_MODIS_LAI

from easy_vic_build import logger
from general_info import *
import matplotlib.pyplot as plt

from copy import deepcopy


dataProcess_VIC_level0_GRB = dataProcess_VIC_level0
dataProcess_VIC_level1_GRB = dataProcess_VIC_level1
dataProcess_VIC_level2_GRB = dataProcess_VIC_level2
dataProcess_VIC_level3_GRB = dataProcess_VIC_level3

def build_basin_shp_GRB(basin_index):
    # read shpfile and get basin_shp (Basins)
    basin_shp_all, basin_shp = read_one_HCDN_basin_shp(basin_index)
    return basin_shp


def build_dpc_VIC_GRB(evb_dir_modeling, date_period, reverse_lat=True):
    # read shpfile and get basin_shp (Basins)
    basin_shp = build_basin_shp_GRB(basin_index)
    
    # build grid_shp
    grid_shp_level0, grid_shp_level1, grid_shp_level2, grid_shp_level3 = build_grid_shp(
        basin_shp,
        grid_res_level0,
        grid_res_level1,
        grid_res_level2,
        expand_grids_num=1,
        plot=True,
    )
    
    # grid_shp save
    grid_shp_save = False
    if grid_shp_save:
        check_and_mkdir(os.path.join(evb_dir_modeling.dpcFile_dir, "grid_shp"))
        
        grid_shp_level0_grid = grid_shp_level0.loc[:, "geometry"]
        grid_shp_level0_center = grid_shp_level0.loc[:, "point_geometry"]
        grid_shp_level0_grid.to_file(os.path.join(evb_dir_modeling.dpcFile_dir, "grid_shp", "grid_shp_level0_grid.shp"), driver="ESRI Shapefile", encoding="utf-8")
        grid_shp_level0_center.to_file(os.path.join(evb_dir_modeling.dpcFile_dir, "grid_shp", "grid_shp_level0_center.shp"), driver="ESRI Shapefile", encoding="utf-8")
        
        grid_shp_level1_grid = grid_shp_level1.loc[:, "geometry"]
        grid_shp_level1_center = grid_shp_level1.loc[:, "point_geometry"]
        grid_shp_level1_grid.to_file(os.path.join(evb_dir_modeling.dpcFile_dir, "grid_shp", "grid_shp_level1_grid.shp"), driver="ESRI Shapefile", encoding="utf-8")
        grid_shp_level1_center.to_file(os.path.join(evb_dir_modeling.dpcFile_dir, "grid_shp", "grid_shp_level1_center.shp"), driver="ESRI Shapefile", encoding="utf-8")
    
    # build dpc base
    build_dpc_base = False
    if build_dpc_base:
        dpc_VIC_base = dataProcess_base(
            load_path=os.path.join(evb_dir_modeling.dpcFile_dir, "dpc_VIC_base.pkl"),
            reset_on_load_failure=True,
        )
        
        dpc_VIC_base.loaddata_pipeline(
            save_path=os.path.join(evb_dir_modeling.dpcFile_dir, "dpc_VIC_base.pkl"),
            loaddata_kwargs={
                "basin_shp": basin_shp,
                "grid_shp": grid_shp_level1,
                "grid_res": grid_res_level1,
            }
        )
        
        dpc_VIC_base.save_state(os.path.join(evb_dir_modeling.dpcFile_dir, "dpc_VIC_base.pkl"))
    
    # build dpc level0
    build_dpc_VIC_level0 = False
    if build_dpc_VIC_level0:
        dpc_VIC_level0 = dataProcess_VIC_level0_GRB(
            load_path=evb_dir_modeling._dpc_VIC_level0_path,
            reset_on_load_failure=True,
        )
        
        dpc_VIC_level0.loaddata_pipeline(
            save_path=evb_dir_modeling._dpc_VIC_level0_path,
            loaddata_kwargs={
                "basin_shp": basin_shp,
                "grid_shp": grid_shp_level0,
                "grid_res": grid_res_level0,
            }
        )
        
        dpc_VIC_level0.plot()
        dpc_VIC_level0.save_state(evb_dir_modeling._dpc_VIC_level0_path)
    
    # build level2
    build_dpc_VIC_level2_NLDAS = False
    if build_dpc_VIC_level2_NLDAS:
        dpc_VIC_level2_NLDAS = dataProcess_VIC_level2_GRB(
            load_path=evb_dir_modeling._dpc_VIC_level2_path.replace(".pkl", "_NLDAS.pkl"),
            reset_on_load_failure=True,
        )
        
        dpc_VIC_level2_NLDAS.loaddata_pipeline(
            save_path=evb_dir_modeling._dpc_VIC_level2_path.replace(".pkl", "_NLDAS.pkl"),
            loaddata_kwargs={
                "basin_shp": basin_shp,
                "grid_shp": grid_shp_level2,
                "grid_res": grid_res_level2,
                "date_period": date_period,
                "search_method": "radius_rectangle_reverse"# "nearest", # src: 0.1 deg ~= 11km, nearest, "radius_rectangle", "radius_rectangle
            }
        )
        
        dpc_VIC_level2_NLDAS.save_state(evb_dir_modeling._dpc_VIC_level2_path.replace(".pkl", "_NLDAS.pkl"))
    
    # build dpc level1
    build_dpc_VIC_level1 = False
    if build_dpc_VIC_level1:
        dpc_VIC_level1 = dataProcess_VIC_level1_GRB(
            load_path=evb_dir_modeling._dpc_VIC_level1_path,
            reset_on_load_failure=True,
        )
        
        dpc_VIC_level1.loaddata_pipeline(
            save_path=evb_dir_modeling._dpc_VIC_level1_path,
            loaddata_kwargs={
                "basin_shp": basin_shp,
                "grid_shp": grid_shp_level1,
                "grid_res": grid_res_level1,
                "date_period": date_period,
                "evb_dir": evb_dir_modeling,
                "reverse_lat": reverse_lat,
                "search_method_st": "radius_rectangle_reverse", # "nearest", # src: 0.1 deg ~= 11km, nearest, radius_rectangle
                "search_method_annual_P": "radius_rectangle_reverse"  # src: 0.125 deg ~= 13.875 km, nearest, radius_rectangle
            }
        )
        
        dpc_VIC_level1.plot()
        dpc_VIC_level1.save_state(evb_dir_modeling._dpc_VIC_level1_path)
    
    # build dpc level3
    build_dpc_VIC_level3 = True
    if build_dpc_VIC_level3:
        dpc_VIC_level3 = dataProcess_VIC_level3_GRB(
            load_path=evb_dir_modeling._dpc_VIC_level3_path,
            reset_on_load_failure=True,
        )

        dpc_VIC_level3.loaddata_pipeline(
            save_path=evb_dir_modeling._dpc_VIC_level3_path,
            loaddata_kwargs={
                "basin_shp": basin_shp,
                "date_period": date_period,
                "k_list": ["camels_topo"],
            }
        )
        
        dpc_VIC_level3.save_state(evb_dir_modeling._dpc_VIC_level3_path)
    
if __name__ == "__main__":
    # build dpc
    build_dpc_VIC_GRB(evb_dir_modeling, date_period)
    
