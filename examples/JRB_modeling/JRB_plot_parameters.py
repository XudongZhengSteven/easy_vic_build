# code: utf-8
# author: Xudong Zheng
# email: z786909151@163.com

import os
from general_info import *
from JRB_build_evb_dir import build_modeling_dir
from JRB_build_dpc import (dataProcess_VIC_level0_JRB, dataProcess_VIC_level1_JRB, dataProcess_VIC_level2_CMADSV1_JRB, dataProcess_VIC_level2_CMFD_JRB, 
                           dataProcess_VIC_level2_CDMet_JRB, dataProcess_VIC_level3_JRB)
from easy_vic_build.tools.mete_func.build_MeteForcing_interface import buildMeteForcing_interface
from easy_vic_build.tools.dpc_func.basin_grid_func import createEmptyArray_from_gridshp, assignValue_for_grid_array, createArray_from_gridshp
from easy_vic_build.build_GlobalParam import buildGlobalParam
from easy_vic_build.tools.plot_func.plot_utilities import get_UMD_LULC_cmap, set_boundary, set_xyticks, get_colorbar
from easy_vic_build import build_MeteForcing
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import FuncFormatter, MultipleLocator
from matplotlib.colors import Normalize
from matplotlib.colors import PowerNorm
from copy import deepcopy
from netCDF4 import Dataset
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = "Arial"
plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 13,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12
})


def JRB_build_MeteForcing_test_parameter(evb_dir_test_parameter):
    # read dpc_VIC_level2
    dpc_VIC_level2_CMFD = dataProcess_VIC_level2_CMFD_JRB(evb_dir_test_parameter._dpc_VIC_level2_path.replace(".pkl", "_CMFD.pkl"))
    forcing_df = deepcopy(dpc_VIC_level2_CMFD.merge_grid_data())
    
    # read artifical mete
    artifical_Mete = pd.read_csv(os.path.join(evb_dir_test_parameter.MeteForcing_dir, "artificial_3h_rain_meteo_single_peak.csv"))
    test_parameter_date_period = ["20250101 00:00:00", "20250102 21:00:00"]
    test_parameter_date = pd.date_range(test_parameter_date_period[0], test_parameter_date_period[1], freq=timestep)

    # apply
    for col in artifical_Mete.columns:
        forcing_df[col] = forcing_df[col] = [artifical_Mete[col].tolist()] * len(forcing_df)
    
    dpc_VIC_level2_CMFD.save_data_to_cache(
            save_name="merged_grid_shp",
            data=forcing_df,
            data_level="grid_level",
            step_name=None,
        )
    
    # build
    buildMeteForcing_interface_instance = build_MeteForcing.buildMeteForcing(
        evb_dir_test_parameter,
        dpc_VIC_level2_CMFD,
        test_parameter_date_period,
        test_parameter_date_period,
        buildMeteForcing_interface,
        timestep="3H",
        reverse_lat=True,
        stand_grids_lat_level2=None,
        stand_grids_lon_level2=None,
        rows_index_level2=None,
        cols_index_level2=None,
        file_format="NETCDF4",
    )

def JRB_build_Parameter_test_parameter(evb_dir_test_parameter):
    parameter_leve0_fp = os.path.join(evb_dir_test_parameter.ParamFile_dir, "params_level0.nc")
    parameter_leve1_fp = os.path.join(evb_dir_test_parameter.ParamFile_dir, "params_level1.nc")
    
    params_level0 = Dataset(parameter_leve0_fp, "r+")
    params_level1 = Dataset(parameter_leve1_fp, "r+")
    
    params_level0.variables["init_moist"][0, :, :] = 0.7 * np.nanmean(params_level0.variables["fc"][0, :, :], axis=(0, 1)) * np.nanmean(params_level0.variables["depth"][0, :, :], axis=(0, 1)) * 1000  # set initial soil moisture to 0.0
    params_level0.variables["init_moist"][1, :, :] = 0.7 * np.nanmean(params_level0.variables["fc"][1, :, :], axis=(0, 1)) * np.nanmean(params_level0.variables["depth"][1, :, :], axis=(0, 1)) * 1000
    params_level0.variables["init_moist"][2, :, :] = 0.8 * np.nanmean(params_level0.variables["fc"][2, :, :], axis=(0, 1)) * np.nanmean(params_level0.variables["depth"][2, :, :], axis=(0, 1)) * 1000
    
    params_level1.variables["init_moist"][0, :, :] = 0.7 * np.nanmean(params_level1.variables["fc"][0, :, :], axis=(0, 1)) * np.nanmean(params_level1.variables["depth"][0, :, :], axis=(0, 1)) * 1000 # set initial soil moisture to 0.0
    params_level1.variables["init_moist"][1, :, :] = 0.7 * np.nanmean(params_level1.variables["fc"][1, :, :], axis=(0, 1)) * np.nanmean(params_level1.variables["depth"][1, :, :], axis=(0, 1)) * 1000
    params_level1.variables["init_moist"][2, :, :] = 0.8 * np.nanmean(params_level1.variables["fc"][2, :, :], axis=(0, 1)) * np.nanmean(params_level1.variables["depth"][2, :, :], axis=(0, 1)) * 1000
    
    params_level0.close()
    params_level1.close()
    
    # parameter_leve0_fp = os.path.join(evb_dir_test_parameter.ParamFile_dir, "params_level0.nc")
    # parameter_leve1_fp = os.path.join(evb_dir_test_parameter.ParamFile_dir, "params_level1.nc")
    
    # params_level0 = Dataset(parameter_leve0_fp, "r+")
    # params_level1 = Dataset(parameter_leve1_fp, "r+")
    
    # params_level0.variables["init_moist"][0, :, :] = 0.7 * np.nanmean(params_level0.variables["fc"][0, :, :], axis=(0, 1)) * np.nanmean(params_level0.variables["depth"][0, :, :], axis=(0, 1))  # set initial soil moisture to 0.0
    # params_level0.variables["init_moist"][1, :, :] = 0.7 * np.nanmean(params_level0.variables["fc"][1, :, :], axis=(0, 1)) * np.nanmean(params_level0.variables["depth"][1, :, :], axis=(0, 1))
    # params_level0.variables["init_moist"][2, :, :] = 0.8 * np.nanmean(params_level0.variables["fc"][2, :, :], axis=(0, 1)) * np.nanmean(params_level0.variables["depth"][2, :, :], axis=(0, 1))
    
    # params_level1.variables["init_moist"][0, :, :] = 0.7 * np.nanmean(params_level1.variables["fc"][0, :, :], axis=(0, 1)) * np.nanmean(params_level1.variables["depth"][0, :, :], axis=(0, 1))  # set initial soil moisture to 0.0
    # params_level1.variables["init_moist"][1, :, :] = 0.7 * np.nanmean(params_level1.variables["fc"][1, :, :], axis=(0, 1)) * np.nanmean(params_level1.variables["depth"][1, :, :], axis=(0, 1))
    # params_level1.variables["init_moist"][2, :, :] = 0.8 * np.nanmean(params_level1.variables["fc"][2, :, :], axis=(0, 1)) * np.nanmean(params_level1.variables["depth"][2, :, :], axis=(0, 1))
    
    # params_level0.close()
    # params_level1.close()

def JRB_build_GlobalParam_test_parameter(evb_dir_test_parameter):
    GlobalParam_dict = {
        "Simulation": {
            "MODEL_STEPS_PER_DAY": "1",
            "SNOW_STEPS_PER_DAY": "8",
            "RUNOFF_STEPS_PER_DAY": "8",
            "STARTYEAR": str(int(2025)),
            "STARTMONTH": str(int(1)),
            "STARTDAY": str(int(1)),
            "ENDYEAR": str(int(2025)),  # calibrate_date_period
            "ENDMONTH": str(int(1)),  # calibrate_date_period
            "ENDDAY": str(int(2)),  # calibrate_date_period
            "OUT_TIME_UNITS": "DAYS",
        },
        "Output": {"AGGFREQ": "NDAYS   1"},
        "OUTVAR1": {"OUTVAR": ["OUT_DISCHARGE", "OUT_BASEFLOW", "OUT_RUNOFF", "OUT_EVAP", "OUT_EVAP_BARE", "OUT_EVAP_CANOP", "OUT_INFLOW", "OUT_SOIL_MOIST", "OUT_ROOTMOIST", "OUT_WDEW"]},  # , "OUT_RUNOFF", "OUT_SOIL_MOIST"
    }
    
    buildGlobalParam(evb_dir_test_parameter, GlobalParam_dict)

def JRB_plot_parameters(evb_dir_modeling):
    # read VIC result file
    VIR_result_fp = os.path.join(evb_dir_modeling.VICResults_dir, "fluxes.2025-01-01-00000.nc")
    VIR_result_dataset = Dataset(VIR_result_fp, "r")
    
    # read params
    parameter_leve0_fp = os.path.join(evb_dir_modeling.ParamFile_dir, "params_level0.nc")
    parameter_leve1_fp = os.path.join(evb_dir_modeling.ParamFile_dir, "params_level1.nc")
    params_level0 = Dataset(parameter_leve0_fp, "r")
    params_level1 = Dataset(parameter_leve1_fp, "r")
    
    # read dpc
    dpc_VIC_level0 = dataProcess_VIC_level0_JRB(evb_dir_modeling._dpc_VIC_level0_path)
    dpc_VIC_level1 = dataProcess_VIC_level1_JRB(evb_dir_modeling._dpc_VIC_level1_path)
    
    grid_shp_level0 = dpc_VIC_level0.get_data_from_cache("grid_shp")[0]
    grids_level0_lat = grid_shp_level0.point_geometry.y.to_list()
    grids_level0_lon = grid_shp_level0.point_geometry.x.to_list()
    _, _, _, extent_level0 = grid_shp_level0.createBoundaryShp()
    
    grid_shp_level1 = dpc_VIC_level1.get_data_from_cache("grid_shp")[0]
    grids_level1_lat = grid_shp_level1.point_geometry.y.to_list()
    grids_level1_lon = grid_shp_level1.point_geometry.x.to_list()
    _, _, _, extent_level1 = grid_shp_level1.createBoundaryShp()
    
    grid_shp_level0_dem = dpc_VIC_level0.get_data_from_cache("dem")[0]
    grid_shp_level1_lulc = dpc_VIC_level1.get_data_from_cache("lulc")[0]
    grid_shp_level0_soil = dpc_VIC_level0.get_data_from_cache("soil")[0]
    
    # plot runoff - b - slope
    def plot_runoff_b_ele_std():
        gridspec_kw = dict(
            left=0.06,
            right=0.96,
            bottom=0.05,
            top=0.95,
            hspace=0.18,
            wspace=0.15
        )
        fig, axes = plt.subplots(1, 4, sharey=True, figsize=(15, 5), gridspec_kw=gridspec_kw)
        
        pad = 0.1
        runoff_total = np.nansum(VIR_result_dataset.variables["OUT_RUNOFF"][:, :, :], axis=0)
        runoff_total = runoff_total.filled(np.nan)
        handle_runoff_total = axes[0].imshow(runoff_total * 4,  cmap='viridis', extent=[extent_level1[0], extent_level1[2], extent_level1[1], extent_level1[3]])
        plt.colorbar(handle_runoff_total, ax=axes[0], orientation='horizontal', label='Runoff (mm)', pad=pad)
        axes[0].set_title("Runoff")
        
        binfilt_level1 = params_level1.variables["infilt"][:]
        binfilt_level1 = binfilt_level1.filled(np.nan)
        handle_binfilt_level1 = axes[1].imshow(binfilt_level1,  cmap='coolwarm', extent=[extent_level1[0], extent_level1[2], extent_level1[1], extent_level1[3]])
        plt.colorbar(handle_binfilt_level1, ax=axes[1], orientation='horizontal', label='binfilt', pad=pad)
        axes[1].set_title("binfilt Level 1")
        
        binfilt_level0 = params_level0.variables["infilt"][:]
        binfilt_level0 = binfilt_level0.filled(np.nan)
        handle_binfilt_level0 = axes[2].imshow(binfilt_level0,  cmap='coolwarm', extent=[extent_level1[0], extent_level1[2], extent_level1[1], extent_level1[3]])
        plt.colorbar(handle_binfilt_level0, ax=axes[2], orientation='horizontal', label='binfilt', pad=pad)
        axes[2].set_title("binfilt Level 0")
        
        grid_array_mean_slope, _, _, _, _ = createArray_from_gridshp(
            grid_shp_level0_dem,
            "ASTGTM_DEM_mean_slope_Value%"
        )
        slope_level0 = grid_array_mean_slope
        handle_slope_level0 = axes[3].imshow(slope_level0,  cmap='terrain', extent=[extent_level0[0], extent_level0[2], extent_level0[1], extent_level0[3]])
        plt.colorbar(handle_slope_level0, ax=axes[3], orientation='horizontal', label='Slope (%)', pad=pad)
        axes[3].set_title("Slope (%)")
        
        letters = ['(a)', '(b)', '(c)', '(d)']

        for i, ax in enumerate(axes):
            ax.text(0.02, 0.95, letters[i],
                    transform=ax.transAxes,
                    fontsize=18, fontweight='bold', color='k', family='Arial',
                    va='top', ha='left')
            set_xyticks(ax, x_locator_interval=0.8, y_locator_interval=0.8, yticks_rotation=90)
        
        plt.tight_layout()
        fig.savefig(os.path.join(evb_dir_modeling.VICResults_dir, "runoff_binfilt_slope.tiff"), dpi=300)
    
    def plot_baseflow_ws_fc_soil():
        gridspec_kw = dict(
            left=0.04,
            right=0.96,
            bottom=0.03,
            top=0.94,
            hspace=0.2,
            wspace=0.13
        )
        fig, axes = plt.subplots(2, 3, sharey=True, figsize=(10, 8), gridspec_kw=gridspec_kw)
        
        pad = 0.1
        baseflow = np.nansum(VIR_result_dataset.variables["OUT_BASEFLOW"][:, :, :], axis=0)
        baseflow = baseflow.filled(np.nan)
        handle_baseflow = axes[0, 0].imshow(baseflow,  cmap='Greens', extent=[extent_level1[0], extent_level1[2], extent_level1[1], extent_level1[3]])
        plt.colorbar(handle_baseflow, ax=axes[0, 0], orientation='horizontal', label='Baseflow (mm)', pad=pad)
        axes[0, 0].set_title("Baseflow")
        
        Ws_level1 = params_level1.variables["Ws"][:]
        Ws_level1 = Ws_level1.filled(np.nan)
        handle_Ws_level1 = axes[0, 1].imshow(Ws_level1,  cmap='coolwarm', extent=[extent_level1[0], extent_level1[2], extent_level1[1], extent_level1[3]])
        plt.colorbar(handle_Ws_level1, ax=axes[0, 1], orientation='horizontal', label='Ws (fraction)', pad=pad)
        axes[0, 1].set_title("Ws Level 1")
        
        fc_level1 = params_level1.variables["fc"][2, :, :]
        fc_level1 = fc_level1.filled(np.nan)
        handle_fc_level1 = axes[0, 2].imshow(fc_level1,  cmap='coolwarm', extent=[extent_level1[0], extent_level1[2], extent_level1[1], extent_level1[3]])
        plt.colorbar(handle_fc_level1, ax=axes[0, 2], orientation='horizontal', label='Field capacity (m$^3$/m$^3$)', pad=pad)
        axes[0, 2].set_title("Field capacity Level 1")
        
        grid_array_l3_sand, _, _, _, _ = createArray_from_gridshp(
            grid_shp_level0_soil,
            "soil_l3_sand_nearest_Value"
        )
        l3_sand_level0 = grid_array_l3_sand / 10
        handle_l3_sand_level0 = axes[1, 0].imshow(l3_sand_level0,  cmap='BrBG', extent=[extent_level0[0], extent_level0[2], extent_level0[1], extent_level0[3]])
        plt.colorbar(handle_l3_sand_level0, ax=axes[1, 0], orientation='horizontal', label='Sand (%)', pad=pad)
        axes[1, 0].set_title("Sand fraction Level 0")
        
        grid_array_l3_silt, _, _, _, _ = createArray_from_gridshp(
            grid_shp_level0_soil,
            "soil_l3_silt_nearest_Value"
        )
        l3_silt_level0 = grid_array_l3_silt / 10
        handle_l3_silt_level0 = axes[1, 1].imshow(l3_silt_level0,  cmap='BrBG', extent=[extent_level0[0], extent_level0[2], extent_level0[1], extent_level0[3]])
        plt.colorbar(handle_l3_silt_level0, ax=axes[1, 1], orientation='horizontal', label='Silt (%)', pad=pad)
        axes[1, 1].set_title("Silt fraction Level 0")
        
        grid_array_l3_clay, _, _, _, _ = createArray_from_gridshp(
            grid_shp_level0_soil,
            "soil_l3_clay_nearest_Value"
        )
        l3_clay_level0 = grid_array_l3_clay / 10
        handle_l3_clay_level0 = axes[1, 2].imshow(l3_clay_level0,  cmap='BrBG', extent=[extent_level0[0], extent_level0[2], extent_level0[1], extent_level0[3]])
        plt.colorbar(handle_l3_clay_level0, ax=axes[1, 2], orientation='horizontal', label='Clay (%)', pad=pad)
        axes[1, 2].set_title("Clay fraction Level 0")
        
        letters = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']

        axes_flatten = axes.flatten()
        for i, ax in enumerate(axes_flatten):
            ax.text(0.02, 0.95, letters[i],
                    transform=ax.transAxes,
                    fontsize=18, fontweight='bold', color='k', family='Arial',
                    va='top', ha='left')
            set_xyticks(ax, x_locator_interval=0.8, y_locator_interval=0.8, yticks_rotation=90)
        
        plt.tight_layout()
        fig.savefig(os.path.join(evb_dir_modeling.VICResults_dir, "baseflow_ws_fc_soil.tiff"), dpi=300)

    # fig, ax = plt.subplots()
    # baseflow = VIR_result_dataset.variables["OUT_BASEFLOW"][:, :, :]
    # baseflow = baseflow.filled(np.nan)
    
    # ax.plot(np.nanmean(baseflow[:, :10, :], axis=(1, 2)), "k-")
    # ax.plot(np.nanmean(baseflow[:, 10:, :], axis=(1, 2)), "r*")
    
    # plot fc: Dai: TH33.nc: Water content at -33 kPa of suction pressure, or field capacity; Params: fc (m3/m3)
    # plot wp: Dai: TH1500.nc: Water content at -1500 kPa of suction pressure, or permanent wilting point
    def plot_fc_wp_dai_params():
        with Dataset("E:\\data\\LULC\\Dai_soil_hydraulic_parameters_China\\dataset\\TH33.nc", "r") as fc_dataset:
            fc_Dai = fc_dataset.variables["TH33"][:, :, :]
            fc_lat_dai = fc_dataset.variables["lat"][:]
            fc_lon_dai = fc_dataset.variables["lon"][:]
        
        fc_param_level0 = params_level0.variables["fc"][1:2, :, :]
        fc_param_level0_ver_avg = np.nanmean(fc_param_level0, axis=0)
        fc_param_level0_ver_avg = fc_param_level0_ver_avg.filled(np.nan)

        with Dataset("E:\\data\\LULC\\Dai_soil_hydraulic_parameters_China\\dataset\\TH1500.nc", "r") as wp_dataset:
            wp_Dai = wp_dataset.variables["TH1500"][:, :, :]
            wp_lat_dai = wp_dataset.variables["lat"][:]
            wp_lon_dai = wp_dataset.variables["lon"][:]
            
        wp_param_level0 = params_level0.variables["wp"][1:2, :, :]
        wp_param_level0_ver_avg = np.nanmean(wp_param_level0, axis=0)
        wp_param_level0_ver_avg = wp_param_level0_ver_avg.filled(np.nan)
        
        extent_param_level0 = extent_level0
        
        # mask
        fc_Dai_ver_avg = np.nanmean(fc_Dai, axis=0)
        fc_Dai_ver_avg = fc_Dai_ver_avg.filled(np.nan)
        
        lat_mask = (fc_lat_dai >= extent_level0[1]) & (fc_lat_dai <= extent_level0[3])
        lon_mask = (fc_lon_dai >= extent_level0[0]) & (fc_lon_dai <= extent_level0[2])

        lat_idx = np.where(lat_mask)[0]
        lon_idx = np.where(lon_mask)[0]
        
        fc_Dai_clip = fc_Dai_ver_avg[np.ix_(lat_idx, lon_idx)]
        fc_lat_dai_clip = fc_lat_dai[lat_idx]
        fc_lon_dai_clip = fc_lon_dai[lon_idx]
        
        fc_extent_dai = [np.min(fc_lon_dai_clip), np.min(fc_lat_dai_clip), np.max(fc_lon_dai_clip), np.max(fc_lat_dai_clip)]
        
        wp_Dai_ver_avg = np.nanmean(wp_Dai, axis=0)
        wp_Dai_ver_avg = wp_Dai_ver_avg.filled(np.nan)
        
        lat_mask = (wp_lat_dai >= extent_level0[1]) & (wp_lat_dai <= extent_level0[3])
        lon_mask = (wp_lon_dai >= extent_level0[0]) & (wp_lon_dai <= extent_level0[2])

        lat_idx = np.where(lat_mask)[0]
        lon_idx = np.where(lon_mask)[0]
        
        wp_Dai_clip = wp_Dai_ver_avg[np.ix_(lat_idx, lon_idx)]
        wp_lat_dai_clip = wp_lat_dai[lat_idx]
        wp_lon_dai_clip = wp_lon_dai[lon_idx]
        
        wp_extent_dai = [np.min(wp_lon_dai_clip), np.min(wp_lat_dai_clip), np.max(wp_lon_dai_clip), np.max(wp_lat_dai_clip)]
        
        gridspec_kw = dict(
            left=0.06,
            right=0.96,
            bottom=0.05,
            top=0.95,
            hspace=0.18,
            wspace=0.15
        )
        fig, axes = plt.subplots(1, 4, sharey=True, figsize=(15, 5), gridspec_kw=gridspec_kw)
        
        pad = 0.1
        handle_fc_param_level0_ver_avg = axes[0].imshow(
            fc_param_level0_ver_avg,  cmap='coolwarm',
            extent=[extent_param_level0[0], extent_param_level0[2], extent_param_level0[1], extent_param_level0[3]],
            vmin=0.12, vmax=0.32
        )
        plt.colorbar(handle_fc_param_level0_ver_avg, ax=axes[0], orientation='horizontal', label=r'$\theta_s$ (m$^3$/m$^3$)', pad=pad)  #'Fc (%/%)'
        axes[0].set_title("Calibration")
        
        handle_fc_Dai_ver_avg = axes[1].imshow(
            fc_Dai_clip,  cmap='coolwarm', extent=[fc_extent_dai[0], fc_extent_dai[2], fc_extent_dai[1], fc_extent_dai[3]], origin='lower',
            vmin=0.12, vmax=0.32
        )
        plt.colorbar(handle_fc_Dai_ver_avg, ax=axes[1], orientation='horizontal', label=r'$\theta_s$ (m$^3$/m$^3$)', pad=pad)  # 'Fc (%/%)'
        axes[1].set_title("Dai")
        
        handle_wp_param_level0_ver_avg = axes[2].imshow(
            wp_param_level0_ver_avg,  cmap='RdBu_r', extent=[extent_param_level0[0], extent_param_level0[2], extent_param_level0[1], extent_param_level0[3]],
            # vmin=0.05, vmax=0.2
        )
        plt.colorbar(handle_wp_param_level0_ver_avg, ax=axes[2], orientation='horizontal', label=r'$\theta_{wp}$ (m$^3$/m$^3$)', pad=pad) # 'Wp (%)'
        axes[2].set_title("Calibration")
        
        handle_wp_Dai_ver_avg = axes[3].imshow(
            wp_Dai_clip,  cmap='RdBu_r', extent=[wp_extent_dai[0], wp_extent_dai[2], wp_extent_dai[1], wp_extent_dai[3]], origin='lower',
            # vmin=0.05, vmax=0.2
        )
        plt.colorbar(handle_wp_Dai_ver_avg, ax=axes[3], orientation='horizontal', label=r'$\theta_{wp}$ (m$^3$/m$^3$)', pad=pad)  # 'Wp (%)'
        axes[3].set_title("Dai")
        
        letters = ['(a)', '(b)', '(c)', '(d)']

        for i, ax in enumerate(axes):
            ax.text(0.02, 0.95, letters[i],
                    transform=ax.transAxes,
                    fontsize=18, fontweight='bold', color='k', family='Arial',
                    va='top', ha='left')
            set_xyticks(ax, x_locator_interval=0.8, y_locator_interval=0.8, yticks_rotation=90)
        
        plt.tight_layout()
        fig.savefig(os.path.join(evb_dir_modeling.VICResults_dir, "wp_fc_param0_Dai.tiff"), dpi=300)
        # plt.show(block=True)
    
    plot_fc_wp_dai_params()
    x=1

def plot_ET_SM_LULC():
    # plot ET, SM - LULC
    # gridspec_kw = dict(
    #     left=0.06,
    #     right=0.96,
    #     bottom=0.05,
    #     top=0.98,
    #     hspace=0.18,
    #     wspace=0.15
    # )
    # fig, axes = plt.subplots(1, 4, sharey=True, figsize=(15, 6), gridspec_kw=gridspec_kw)
    
    # SM_top = VIR_result_dataset.variables["OUT_SOIL_MOIST"][1, 0, :, :]
    # SM_top = SM_top.filled(np.nan)
    # handle_SM_top = axes[0].imshow(SM_top,  cmap='BrBG', extent=[extent_level1[0], extent_level1[2], extent_level1[1], extent_level1[3]])
    # plt.colorbar(handle_SM_top, ax=axes[0], orientation='horizontal', label='Soil Moisture Top Layer')
    # axes[0].set_title("Soil Moisture (mm)")
    
    # ET = VIR_result_dataset.variables["OUT_EVAP"][1, :, :]
    # ET = ET.filled(np.nan)
    # handle_ET = axes[1].imshow(ET,  cmap='BrBG', extent=[extent_level1[0], extent_level1[2], extent_level1[1], extent_level1[3]])
    # plt.colorbar(handle_ET, ax=axes[1], orientation='horizontal', label='Evaporation')
    # axes[1].set_title("Evaporation (mm)")
    
    # grid_array_major_lulc, _, _, _, _ = createArray_from_gridshp(
    #     grid_shp_level1_lulc,
    #     "umd_lc_major_Value"
    # )
    
    # UMD_LULC_cmap, UMD_LULC_norm, UMD_LULC_ticks, UMD_LULC_ticks_position, UMD_LULC_colorlist, UMD_LULC_colorlevel = get_UMD_LULC_cmap()
    # major_lulc_level1 = grid_array_major_lulc
    # handle_major_lulc_level1 = axes[2].imshow(major_lulc_level1,  cmap=UMD_LULC_cmap, norm=UMD_LULC_norm,
    #                                    extent=[extent_level0[0], extent_level0[2], extent_level0[1], extent_level0[3]])
    # lulc_vmin = -0.5
    # lulc_vmax = 13.5
    # lulc_cmap = UMD_LULC_cmap
    # norm = Normalize(vmin=lulc_vmin, vmax=lulc_vmax)
    # sm = ScalarMappable(norm=norm, cmap=UMD_LULC_cmap)
    # cbar = plt.colorbar(sm, ax=axes[2], orientation='horizontal', label="UMD LULC Classification")
    # axes[2].set_title("UMD LULC")
    
    # letters = ['(a)', '(b)', '(c)', '(d)']

    # for i, ax in enumerate(axes):
    #     ax.text(0.02, 0.95, letters[i],
    #             transform=ax.transAxes,
    #             fontsize=18, fontweight='bold', color='k', family='Arial',
    #             va='top', ha='left')
    
    # plt.tight_layout()
    pass

def plot_baseflow_Ds():
    # # plot baseflow - Ds
    # gridspec_kw = dict(
    #     left=0.06,
    #     right=0.96,
    #     bottom=0.05,
    #     top=0.98,
    #     hspace=0.18,
    #     wspace=0.15
    # )
    # fig, axes = plt.subplots(1, 4, sharey=True, figsize=(15, 6), gridspec_kw=gridspec_kw)
    
    # baseflow_mean = VIR_result_dataset.variables["OUT_BASEFLOW"][:, :, :].mean(axis=0)
    # baseflow_mean = baseflow_mean.filled(np.nan)
    # handle_baseflow = axes[0].imshow(baseflow_mean,  cmap='viridis', extent=[extent_level1[0], extent_level1[2], extent_level1[1], extent_level1[3]])
    # plt.colorbar(handle_baseflow, ax=axes[0], orientation='horizontal', label='Baseflow (mm/3h)')
    # axes[0].set_title("Baseflow Mean (mm/3h)")
    
    # baseflow_mean = np.nansum(VIR_result_dataset.variables["OUT_BASEFLOW"][:, :, :], axis=0)
    # baseflow_mean = baseflow_mean.filled(np.nan)
    # handle_baseflow = axes[0].imshow(baseflow_mean,  cmap='viridis', extent=[extent_level1[0], extent_level1[2], extent_level1[1], extent_level1[3]])
    # plt.colorbar(handle_baseflow, ax=axes[0], orientation='horizontal', label='Baseflow')
    # axes[0].set_title("Baseflow Mean (mm)")
    
    # Ds_level1 = params_level1.variables["Ds"][:]
    # Ds_level1 = Ds_level1.filled(np.nan)
    # handle_Ds_level1 = axes[1].imshow(Ds_level1,  cmap='coolwarm', extent=[extent_level1[0], extent_level1[2], extent_level1[1], extent_level1[3]])
    # plt.colorbar(handle_Ds_level1, ax=axes[1], orientation='horizontal', label='Ds')
    # axes[1].set_title("Ds Level 1")
    
    # Ds_level0 = params_level0.variables["Ds"][:]
    # Ds_level0 = Ds_level0.filled(np.nan)
    # handle_Ds_level0 = axes[2].imshow(Ds_level0,  cmap='coolwarm', extent=[extent_level0[0], extent_level0[2], extent_level0[1], extent_level0[3]])
    # plt.colorbar(handle_Ds_level0, ax=axes[2], orientation='horizontal', label='Ds')
    # axes[2].set_title("Ds Level 0")
    
    # grid_array_mean_slope, _, _, _, _ = createArray_from_gridshp(
    #     grid_shp_level0_dem,
    #     "ASTGTM_DEM_mean_slope_Value%"
    # )
    # slope_level0 = grid_array_mean_slope
    # handle_slope_level0 = axes[3].imshow(slope_level0,  cmap='terrain', extent=[extent_level0[0], extent_level0[2], extent_level0[1], extent_level0[3]])
    # plt.colorbar(handle_slope_level0, ax=axes[3], orientation='horizontal', label='Slope (%)')
    # axes[3].set_title("Slope (%)")
      
    # letters = ['(a)', '(b)', '(c)', '(d)']

    # for i, ax in enumerate(axes):
    #     ax.text(0.02, 0.95, letters[i],
    #             transform=ax.transAxes,
    #             fontsize=18, fontweight='bold', color='k', family='Arial',
    #             va='top', ha='left')
    
    # plt.tight_layout()
    pass
    

if __name__ == "__main__":
    evb_dir_test_parameter = build_modeling_dir(subname="Zhangjiashan_1_8_deg_test_parameter")
    
    # JRB_build_Parameter_test_parameter(evb_dir_test_parameter)
    # JRB_build_MeteForcing_test_parameter(evb_dir_test_parameter)
    # JRB_build_GlobalParam_test_parameter(evb_dir_test_parameter)
    JRB_plot_parameters(evb_dir_test_parameter)
    