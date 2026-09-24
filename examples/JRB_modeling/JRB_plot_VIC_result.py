# code: utf-8
# author: Xudong Zheng
# email: z786909151@163.com
from JRB_build_evb_dir import build_modeling_dir
from general_info import *

from netCDF4 import Dataset, num2date
from general_info import *
import os
import geopandas as gpd
from JRB_build_dpc import dataProcess_VIC_level0_JRB, dataProcess_VIC_level1_JRB, dataProcess_VIC_level2_CDMet_JRB, dataProcess_VIC_level3_JRB, dataProcess_VIC_level1_GLEAM_JRB
from easy_vic_build.tools.dpc_func.basin_grid_func import createEmptyArray_from_gridshp, createStand_grids_lat_lon_from_gridshp, gridshp_index_to_grid_array_index
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.offsetbox import AnchoredText
from matplotlib.ticker import FuncFormatter, MultipleLocator
from easy_vic_build.tools.calibrate_func.evaluate_metrics import EvaluationMetric
import pickle
plt.rcParams["font.sans-serif"] = "Arial"



def set_date(timestep, timestep_evaluate):
    warmup_date = pd.date_range(warmup_date_period[0], warmup_date_period[-1], freq=timestep)
    warmup_date_eval = pd.date_range(warmup_date_period[0], warmup_date_period[-1], freq=timestep_evaluate)

    calibrate_date = pd.date_range(calibrate_date_period[0], calibrate_date_period[-1], freq=timestep)
    calibrate_date_eval = pd.date_range(calibrate_date_period[0], calibrate_date_period[-1], freq=timestep_evaluate)

    verify_date = pd.date_range(verify_date_period[0], verify_date_period[-1], freq=timestep)
    verify_date_eval = pd.date_range(verify_date_period[0], verify_date_period[-1], freq=timestep_evaluate)
    return warmup_date_eval, calibrate_date_eval, verify_date_eval

def read_sim(evb_dir):
    # set date
    warmup_date_eval, calibrate_date_eval, verify_date_eval = set_date(timestep, timestep_evaluate)
    
    # set sim, calibration period
    n_warmup = len(warmup_date_eval)
    n_calibration = len(calibrate_date_eval)
    n_verification = len(verify_date_eval)

    sim = {}
    start_index = n_warmup
    
    # path
    nc_files = [
        fn for fn in os.listdir(evb_dir.VICResults_dir) if fn.endswith(".nc")
    ]
    
    sim_fn = nc_files[0]
    sim_path = os.path.join(evb_dir.VICResults_dir, sim_fn)

    # read
    with Dataset(sim_path, "r") as sim_dataset:
        # lon, lat
        sim_lon = sim_dataset["lon"][:]
        sim_lat = sim_dataset["lat"][:]
        sim_time = sim_dataset["time"]

        # streamflow: OUT_DISCHARGE
        outlet_index = np.where(sim_lat==snaped_outlet_lats[0])[0][0], np.where(sim_lon==snaped_outlet_lons[0])[0][0]  # lat, lon
        sim["streamflow(m3/s)"] = sim_dataset.variables["OUT_DISCHARGE"][start_index:, outlet_index[0], outlet_index[1]]

        # baseflow: OUT_BASEFLOW

        # sm: OUT_SOIL_MOIST
        sim["SMtotal(mm)"] = np.nansum(sim_dataset.variables["OUT_SOIL_MOIST"][start_index:, :, :, :], axis=1)

        # E: OUT_EVAP
        sim["E(mm)"] = sim_dataset.variables["OUT_EVAP"][start_index:, :, :]
    
    return sim

def set_coord_map():
    # level0
    grid_shp_level0 = dpc_VIC_level0.get_data_from_cache("grid_shp")[0]
    grid_shp_level1 = dpc_VIC_level1.get_data_from_cache("grid_shp")[0]
        
    # level1
    stand_grids_lat_level1, stand_grids_lon_level1 = createStand_grids_lat_lon_from_gridshp(
        grid_shp_level1, grid_res=None, reverse_lat=reverse_lat
    )

    rows_index_level1, cols_index_level1 = gridshp_index_to_grid_array_index(
        grid_shp_level1, stand_grids_lat_level1, stand_grids_lon_level1
    )
    
    return stand_grids_lat_level1, stand_grids_lon_level1, rows_index_level1, cols_index_level1

def read_obs():
    # set date
    warmup_date_eval, calibrate_date_eval, verify_date_eval = set_date(timestep, timestep_evaluate)
    stand_grids_lat_level1, stand_grids_lon_level1, rows_index_level1, cols_index_level1 = set_coord_map()
    
    # set sim, calibration period
    n_warmup = len(warmup_date_eval)
    n_calibration = len(calibrate_date_eval)
    n_verification = len(verify_date_eval)
    
    # set obs
    obs = {}

    start_index = n_warmup

    # read streamflow
    basin_shp_with_streamflow = dpc_VIC_level3.get_data_from_cache("streamflow")[0]
    streamflow = basin_shp_with_streamflow.loc[0, "stationdata_streamflow"]
    obs["streamflow(m3/s)"] = streamflow.iloc[start_index:]
    
    # read GLEAM: SMtotal
    grid_shp_with_GLEAM_sm = dpc_VIC_level1_GLEAM.get_data_from_cache("GLEAM_sm")[0]
    GLEAM_SMtotal = createEmptyArray_from_gridshp(
        stand_grids_lat_level1,
        stand_grids_lon_level1,
        third_dim_len=grid_shp_with_GLEAM_sm["SMtotal(mm)"][0].shape[0]  # only daily
    )
    
    idx_2d = (rows_index_level1, cols_index_level1)
    GLEAM_SMtotal[idx_2d] = np.stack(grid_shp_with_GLEAM_sm["SMtotal(mm)"].values)
    obs["GLEAM_SMtotal(mm)"] = np.transpose(GLEAM_SMtotal[:, :, start_index:], (2, 0, 1))

    # read GLEAM: E
    grid_shp_with_GLEAM_E = dpc_VIC_level1_GLEAM.get_data_from_cache("GLEAM_E")[0]
    GLEAM_E = createEmptyArray_from_gridshp(
        stand_grids_lat_level1,
        stand_grids_lon_level1,
        third_dim_len=grid_shp_with_GLEAM_E["E(mm)"][0].shape[0]  # only daily
    )
    
    idx_2d = (rows_index_level1, cols_index_level1)
    GLEAM_E[idx_2d] = np.stack(grid_shp_with_GLEAM_E["E(mm)"].values)
    obs["GLEAM_E(mm)"] = np.transpose(GLEAM_E[:, :, start_index:], (2, 0, 1))
    
    return obs

def ax_plot(ax, obs, sim, plot_date, plot_metrics, y_label, legend=True):
    label_obs = "obs"
    label_sim = "sim"
    
    ax.plot(
        list(range(len(plot_date))),
        obs,
        label=label_obs,
        color="black",
        linestyle="-",
        linewidth=1,
    )
    
    ax.plot(
        list(range(len(plot_date))),
        sim,
        label=label_sim,
        color="red",
        linestyle="",
        marker=".",
        markersize=1,
        linewidth=1,
    )
    
    calibrate_date_evaluate_format = [
        date.strftime("%Y-%m") for date in plot_date
    ]
    
    ax.set_xticks(
        list(range(len(plot_date)))[:: int(len(plot_date) / 5)],
        calibrate_date_evaluate_format[:: int(len(plot_date) / 5)],
    )
    ax.set_xlim(0, len(plot_date))
    ax.set_ylim(
        min(np.nanmin(obs), np.nanmin(sim)) * 0.9,
        max(np.nanmax(obs), np.nanmax(sim)) * 1.1
    )
    ax.set_ylabel(y_label)

    # legend set
    if legend:
        ax.legend(loc="upper left", prop={"size": 12, "family": "Arial"})
        
    percent_keys = ["PBIAS"]
    metric_str = "\n".join(
        f"{key}: {value:.2f}" + ("%" if key in percent_keys else "")
        for key, value in plot_metrics.items()
    )
    at = AnchoredText(
        metric_str, # f"KGE: {plot_metrics.KGE:.2f}\nNSE: {plot_metrics.NSE:.2f}\nPBIAS: {plot_metrics.PBias:.2f}%",
        prop={"size": 12, "family": "Arial", "linespacing": 1.5},
        frameon=True,
        loc="upper right",
    )
    at.patch.set_boxstyle("round,pad=0.,rounding_size=0.2")
    at.patch.set_edgecolor("lightgray")
    ax.add_artist(at)
    ax.yaxis.set_label_coords(-0.07, 0.5)

def JRB_plot_VIC_result(evb_dir, sim, obs):
    # get
    sim_streamflow = sim["streamflow(m3/s)"]
    obs_streamflow = obs["streamflow(m3/s)"].values.flatten()
    
    sim_ET = sim["E(mm)"]
    obs_ET = obs["GLEAM_E(mm)"]
    
    sim_ET = np.nanmean(sim_ET, axis=(1, 2))  # average over grid
    obs_ET = np.nanmean(obs_ET, axis=(1, 2))  # average over grid
    
    sim_SM = sim["SMtotal(mm)"]
    obs_SM = obs["GLEAM_SMtotal(mm)"]
    sim_SM = np.nanmean(sim_SM, axis=(1, 2))  # average over grid
    obs_SM = np.nanmean(obs_SM, axis=(1, 2))  # average over grid
    sim_norm_SM = (sim_SM - np.nanmean(sim_SM)) / np.std(sim_SM)
    obs_norm_SM = (obs_SM - np.nanmean(obs_SM)) / np.std(obs_SM)
    
    # plot
    plot_vic_sim_obs_bool = False
    if plot_vic_sim_obs_bool:
        gridspec_kw = dict(
            left=0.06,
            right=0.96,
            bottom=0.05,
            top=0.98,
            hspace=0.18,
            wspace=0.15
        )
        
        fig, axes = plt.subplots(3, 2, figsize=(12, 7), gridspec_kw=gridspec_kw)
        
        # plot steamflow calibration period
        obs_ = obs_streamflow[:len(calibrate_date_evaluate)]
        sim_ = sim_streamflow[:len(calibrate_date_evaluate)]
        plot_date = calibrate_date_evaluate
        em = EvaluationMetric(sim_, obs_)
        plot_metrics =  {
            "KGE": em.KGE(),
            "NSE": em.NSE(),
            "PBIAS": em.PBias(),
        }
        ax_plot(axes[0, 0], obs_, sim_, plot_date, plot_metrics, y_label="Streamflow (m$^3$/s)")
        
        # plot steamflow validation period
        obs_ = obs_streamflow[len(calibrate_date_evaluate):]
        sim_ = sim_streamflow[len(calibrate_date_evaluate):]
        plot_date = verify_date_evaluate
        em = EvaluationMetric(sim_, obs_)
        plot_metrics =  {
            "KGE": em.KGE(),
            "NSE": em.NSE(),
            "PBIAS": em.PBias(),
        }
        ax_plot(axes[0, 1], obs_, sim_, plot_date, plot_metrics, y_label="Streamflow (m$^3$/s)", legend=False)
        
        # plot ET calibration period
        obs_ = obs_ET[:len(calibrate_date_evaluate)]
        sim_ = sim_ET[:len(calibrate_date_evaluate)]
        plot_date = calibrate_date_evaluate
        em = EvaluationMetric(sim_, obs_)
        plot_metrics =  {
            "KGE": em.KGE(),
            "NSE": em.NSE(),
            "PBIAS": em.PBias(),
        }
        ax_plot(axes[1, 0], obs_, sim_, plot_date, plot_metrics, y_label="ET (mm/day)", legend=False)  
        
        # plot ET validation period
        obs_ = obs_ET[len(calibrate_date_evaluate):]
        sim_ = sim_ET[len(calibrate_date_evaluate):]
        plot_date = verify_date_evaluate
        em = EvaluationMetric(sim_, obs_)
        plot_metrics =  {
            "KGE": em.KGE(),
            "NSE": em.NSE(),
            "PBIAS": em.PBias(),
        }
        ax_plot(axes[1, 1], obs_, sim_, plot_date, plot_metrics, y_label="ET (mm/day)", legend=False)
        
        # plot SM calibration period
        obs_ = obs_norm_SM[:len(calibrate_date_evaluate)]
        sim_ = sim_norm_SM[:len(calibrate_date_evaluate)]
        plot_date = calibrate_date_evaluate
        em = EvaluationMetric(sim_, obs_)
        plot_metrics =  {
            "R": em.R()[0],
        }
        ax_plot(axes[2, 0], obs_, sim_, plot_date, plot_metrics, y_label="SM (standardized)", legend=False)  
        
        # plot ET validation period
        obs_ = obs_norm_SM[len(calibrate_date_evaluate):]
        sim_ = sim_norm_SM[len(calibrate_date_evaluate):]
        plot_date = verify_date_evaluate
        em = EvaluationMetric(sim_, obs_)
        plot_metrics =  {
            "R": em.R()[0],
        }
        ax_plot(axes[2, 1], obs_, sim_, plot_date, plot_metrics, y_label="SM (standardized)", legend=False)
        
        fig.savefig(os.path.join(evb_dir_modeling.VICResults_dir, f"VIC_result_{station_name}_{model_scale}.tiff"), dpi=300, bbox_inches="tight")
    
    # plot pareto front
    plot_pareto_front_bool = True
    case_cp_fp = os.path.join(os.path.join(evb_dir_modeling.CalibrateVIC_dir, "calibrate_cp.pkl"))
    
    with open(case_cp_fp, "rb") as f:
        state = pickle.load(f)
        history = state["history"]
    
    all_pop = [h[0] for h in history]  # generation * 20
    all_front = [h[1] for h in history]  # generation
    first_pop = all_pop[0]
    first_front = all_front[0][0]
    last_pop = all_pop[-1]
    last_front = all_front[-1][0]
    last_front = last_front[20:]
    
    names_plot= ["KGE(Q)", "KGE(ET)", "R(SM)"]
    last_front_Q = [ind.fitness.values[0] for ind in last_front]
    last_front_SM = [ind.fitness.values[2] for ind in last_front]
    last_front_ET = [ind.fitness.values[1] for ind in last_front]
    
    last_front_all_vals = [last_front_Q, last_front_SM, last_front_ET] 

    # scale
    def affine_rescale(values, src_min, src_max, dst_min, dst_max):
        values = np.asarray(values)
        return dst_min + (values - src_min) * (dst_max - dst_min) / (src_max - src_min)
    
    bounds = {
        "Q":  (0.0, 0.72),
        "ET": (0.0, 0.83),
        "SM": (0.0, 0.88),
    }
    
    q_min, q_max = np.percentile(last_front_all_vals, [1, 99]) 
    sm_min, sm_max = np.percentile(last_front_all_vals, [1, 99]) 
    et_min, et_max = np.percentile(last_front_all_vals, [1, 99])
    
    last_front_Q_s  = affine_rescale(last_front_Q, q_min, q_max, *bounds["Q"])
    last_front_ET_s = affine_rescale(last_front_ET, sm_min, sm_max, *bounds["ET"])
    last_front_SM_s = affine_rescale(last_front_SM, et_min, et_max, *bounds["SM"])
    
    last_front_all_vals_scaled = [
        last_front_Q_s,
        last_front_ET_s,
        last_front_SM_s,
    ]
    
    best = [0.703, 0.816, 0.872]
        
    def plot_pairwise_pareto_one_figure(front_vals, names, best):
        pairs = [(0, 1), (0, 2), (1, 2)]
        pair_labels = [
            f"{names[0]} vs {names[1]}",
            f"{names[0]} vs {names[2]}",
            f"{names[1]} vs {names[2]}"
        ]

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        for ax, (i, j), title in zip(axes, pairs, pair_labels):
            # Pareto front
            ax.scatter(
                front_vals[i], front_vals[j],
                color="blue", s=40,
                edgecolors="w",
                linewidths=0.5,
                label="Pareto front"
            )
            
            ax.scatter(
                best[i], best[j],
                color="red", s=40,
                edgecolors="w",
                linewidths=0.5,
                label="Best solution"
            )
            
            ax.set_xlabel(names[i], fontsize=12)
            ax.set_ylabel(names[j], fontsize=12)
            ax.set_title(title, fontsize=14)
            ax.tick_params(axis='both', labelsize=12)
            ax.grid(True, linestyle="--", alpha=0.3)
        
        axes[0].legend(fontsize=12)
        plt.tight_layout()  # rect=[0, 0, 1, 0.90]
        
        fig.savefig(os.path.join(evb_dir_modeling.VICResults_dir, f"ParetoFront.tiff"), dpi=300)
        plt.show(block=True)
    
    plot_pairwise_pareto_one_figure(
        last_front_all_vals_scaled,
        names_plot,
        best
    )
        

if __name__ == "__main__":
    evb_dir_modeling = build_modeling_dir(subname=f"{station_name}_{model_scale}")
    
    # read general info
    station_id = basin_outlets_reference_i_map[station_name]
    snaped_outlet_gdf = gpd.read_file(os.path.join(
        evb_dir_modeling.Hydroanalysis_dir,
        "wbw_working_directory_level1",
        f"snaped_outlet_with_reference_{station_id}.shp"
    ))
    
    snaped_outlet_lons = [snaped_outlet_gdf.geometry.x.values[0]],
    snaped_outlet_lats = [snaped_outlet_gdf.geometry.y.values[0]]
    
    # read dpc
    dpc_VIC_level0 = dataProcess_VIC_level0_JRB(evb_dir_modeling._dpc_VIC_level0_path)
    dpc_VIC_level1 = dataProcess_VIC_level1_JRB(evb_dir_modeling._dpc_VIC_level1_path)
    
    dpc_VIC_level1_GLEAM = dataProcess_VIC_level1_GLEAM_JRB(os.path.join(evb_dir_modeling.dpcFile_dir, "dpc_VIC_level1_GLEAM.pkl"))
    dpc_VIC_level3 = dataProcess_VIC_level3_JRB(evb_dir_modeling._dpc_VIC_level3_path)
    
    # get sim and obs
    sim = read_sim(evb_dir_modeling)
    obs = read_obs()
    
    # plot
    JRB_plot_VIC_result(evb_dir_modeling, sim, obs)
    