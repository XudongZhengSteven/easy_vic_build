# code: utf-8
# author: Xudong Zheng
# email: z786909151@163.com

from general_info import *
import numpy as np
import random
import matplotlib.pyplot as plt
import os
import geopandas as gpd

from GRB_build_dpc import dataProcess_VIC_level0_GRB, dataProcess_VIC_level1_GRB
from GRB_extractData_func.Extract_CONUS_SOIL import CONUS_soillayerresampler, set_g_params_CONUS_layer

from easy_vic_build.tools.params_func.build_Param_interface import buildParam_level0_interface, buildParam_level1_interface, buildParam_level0_interface_ARNO_spatially_uniform, buildParam_level0_interface_Nijssen_spatially_uniform
from easy_vic_build.tools.utilities import readDomain
from easy_vic_build.build_Param import buildParam_level0, buildParam_level1, scaling_level0_to_level1
from easy_vic_build.tools.params_func.params_set import *
from easy_vic_build.tools.params_func.TransferFunction import TF_VIC
from easy_vic_build.tools.dpc_func.basin_grid_func import createEmptyArray_from_gridshp, assignValue_for_grid_array, createStand_grids_lat_lon_from_gridshp
from easy_vic_build.tools.nested_basin_func.nested_basin_func import cal_unique_mask_nested_basin
from easy_vic_build.bulid_Domain import remap_level1_to_level0_mask

buildParam_level0_interface_GRB = buildParam_level0_interface
buildParam_level1_interface_GRB = buildParam_level1_interface
        

# class buildParam_level0_interface_ARNO_spatially_uniform_HRB(buildParam_level0_interface_ARNO_spatially_uniform, buildParam_level0_interface_HRB):
#     pass

# class buildParam_level0_interface_Nijssen_spatially_uniform_HRB(buildParam_level0_interface_Nijssen_spatially_uniform, buildParam_level0_interface_HRB):
#     pass

def build_params_GRB(evb_dir_modeling, reverse_lat=True):
    # read dpc
    dpc_VIC_level0 = dataProcess_VIC_level0_GRB(evb_dir_modeling._dpc_VIC_level0_path)
    dpc_VIC_level1 = dataProcess_VIC_level1_GRB(evb_dir_modeling._dpc_VIC_level1_path)
    
    # merge
    dpc_VIC_level0.merge_grid_data()
    dpc_VIC_level1.merge_grid_data()
    
    # read domain
    domain_dataset = readDomain(evb_dir_modeling)

    # build parameters
    default_params_HRB = default_params
    default_params_HRB = set_g_params_CONUS_layer(default_params_HRB)
    default_params_HRB["g_params"]["soil_layers_breakpoints"]["optimal"] = [2, 5]
    
    # build params_level0 with default params
    buildParam_level0_interface_instance = buildParam_level0(
        evb_dir_modeling,
        default_params_HRB["g_params"],
        CONUS_soillayerresampler,
        dpc_VIC_level0,
        TF_VIC_class=TF_VIC,
        buildParam_level0_interface_class=buildParam_level0_interface_GRB,
        reverse_lat=reverse_lat,
        stand_grids_lat_level0=None,
        stand_grids_lon_level0=None,
        rows_index_level0=None,
        cols_index_level0=None,
    )
    
    params_dataset_level0, stand_grids_lat_level0, stand_grids_lon_level0, rows_index_level0, cols_index_level0 = (
        buildParam_level0_interface_instance.params_dataset_level0, 
        buildParam_level0_interface_instance.stand_grids_lat_level0,
        buildParam_level0_interface_instance.stand_grids_lon_level0,
        buildParam_level0_interface_instance.rows_index_level0,
        buildParam_level0_interface_instance.cols_index_level0
    )
    
    # build params_level1
    buildParam_level1_interface_instance = buildParam_level1(
        evb_dir_modeling,
        dpc_VIC_level1,
        TF_VIC_class=TF_VIC,
        buildParam_level1_interface_class=buildParam_level1_interface_GRB,
        reverse_lat=reverse_lat,
        domain_dataset=domain_dataset,
        stand_grids_lat_level1=None,
        stand_grids_lon_level1=None,
        rows_index_level1=None,
        cols_index_level1=None,
    )
    
    params_dataset_level1, stand_grids_lat_level1, stand_grids_lon_level1, rows_index_level1, cols_index_level1 = (
        buildParam_level1_interface_instance.params_dataset_level1, 
        buildParam_level1_interface_instance.stand_grids_lat_level1,
        buildParam_level1_interface_instance.stand_grids_lon_level1,
        buildParam_level1_interface_instance.rows_index_level1,
        buildParam_level1_interface_instance.cols_index_level1,
    )
    
    # scaling_level0_to_level1
    params_dataset_level1, searched_grids_bool_index = scaling_level0_to_level1(
        params_dataset_level0, params_dataset_level1,
        searched_grids_bool_index=None,
        nlayer_list=[1, 2, 3],
        elev_scaling=None, #"Arithmetic_min",
    )
    
    # close
    domain_dataset.close()
    params_dataset_level0.close()
    params_dataset_level1.close()


if __name__ == "__main__":
    # build params based on default
    build_params_GRB(evb_dir_modeling, reverse_lat)
    
    