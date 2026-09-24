# code: utf-8
# author: Xudong Zheng
# email: z786909151@163.com

from easy_vic_build.tools.utilities import readDomain, readParam
from easy_vic_build.build_hydroanalysis import buildHydroanalysis_level0, buildHydroanalysis_level1, buildRivernetwork_level1
from easy_vic_build.tools.geo_func.clip import clip_tiff
from easy_vic_build.tools.hydroanalysis_func import create_dem
from general_info import *
import os
import pickle
from GRB_build_dpc import dataProcess_VIC_level3_GRB
from copy import deepcopy
import geopandas as gpd

#* you can also get dem from the param file, see buildHydroanalysis_level1

def build_dem_level0_GRB(evb_dir_modeling, crs_str="EPSG:4326"):
    # read params
    params_dataset_level0, params_dataset_level1 = readParam(evb_dir_modeling)
    
    dem_level0_path = os.path.join(evb_dir_modeling.Hydroanalysis_dir, "dem_level0.tif")
    transform = create_dem.create_dem_from_params(
        params_dataset_level0,
        dem_level0_path,
        crs_str=crs_str,
        reverse_lat=reverse_lat,
    )
    

def hydroanalysis_level0_GRB(evb_dir_modeling):
    dpc_VIC_level3 = dataProcess_VIC_level3_GRB(
            load_path=evb_dir_modeling._dpc_VIC_level3_path,
            reset_on_load_failure=False,
    )
    
    gauge_info = dpc_VIC_level3.get_data_from_cache("basin_attribute")[0]
    station_lons = [gauge_info["camels_topo:gauge_lon"].values[0]]
    station_lats = [gauge_info["camels_topo:gauge_lat"].values[0]]
    
    # hydroanalysis
    buildHydroanalysis_level0(
        evb_dir_modeling,
        dem_level0_path="F:\\research\\Research\\easy_vic_build\\paper\\examples\\CAMELS_modeling_revision2\\modeling\\GRB_06934000_12km\\Hydroanalysis\\dem_level0.tif",
        flow_direction_pkg="wbw",
        stream_acc_threshold=None,  #None, # cal using calculate_streamnetwork_threshold
        calculate_streamnetwork_threshold_kwargs={
            "method": "drainage_area",
            "drainage_area_km2": 0.01,
        },
        d8_streamnetwork_kwargs={
          "snap_dist": 0.001,
        },
        snap_outlet_to_stream_kwargs={
            "snap_dist": 30.0,
        },
        crs_str="EPSG:4326",
        esri_pointer=True,
        outlets_with_reference_coords=[station_lons, station_lats],
        filldem_kwargs={
            # "add_perturbation": False,
            # "fill_depressions_bool": True,
            # "max_dist": 500,
            # "flat_increment": 0.001,
        }
    )
    
    
def hydroanalysis_level1_GRB(evb_dir_modeling, reverse_lat):
    # read stations coord
    dpc_VIC_level3 = dataProcess_VIC_level3_GRB(
            load_path=evb_dir_modeling._dpc_VIC_level3_path,
            reset_on_load_failure=False,
    )
    
    gauge_info = dpc_VIC_level3.get_data_from_cache("basin_attribute")[0]
    station_lons = [gauge_info["camels_topo:gauge_lon"].values[0]]
    station_lats = [gauge_info["camels_topo:gauge_lat"].values[0]]
    
    outlets_with_reference_coords = [
        station_lons,
        station_lats
    ]
    
    # read params
    params_dataset_level0, params_dataset_level1 = readParam(evb_dir_modeling)
    
    # read domain
    domain_dataset = readDomain(evb_dir_modeling)
    
    # build hydroanalysis level1
    buildHydroanalysis_level1(
        evb_dir_modeling,
        params_dataset_level1,
        domain_dataset,
        reverse_lat,
        stream_acc_threshold=2,
        flow_direction_pkg="wbw",
        crs_str="EPSG:4326",
        d8_streamnetwork_kwargs={
          "snap_dist": 0.001,
        },
        snap_outlet_to_stream_kwargs={
            "snap_dist": 30.0,
        },
        outlets_with_reference_coords=outlets_with_reference_coords,
        filldem_kwargs={
            "add_perturbation": True,
            "fill_depressions_bool": True,
        }
    )
    
    # close
    domain_dataset.close()
    params_dataset_level0.close()
    params_dataset_level1.close()
    
    
def get_outlets_nodes(evb_dir_modeling):    
    snaped_outlet_gdf = gpd.read_file(os.path.join(
        evb_dir_modeling.Hydroanalysis_dir,
        "wbw_working_directory_level1",
        f"snaped_outlets_with_reference.shp"
    ))
    station_lons = [snaped_outlet_gdf.geometry.x.values[0]]
    station_lats = [snaped_outlet_gdf.geometry.y.values[0]]
    
    domain_dataset = readDomain(evb_dir_modeling)
    lon = domain_dataset.variables["lon"][:]
    lat = domain_dataset.variables["lat"][:]
    
    # find outlet
    outlets = []
    for i, name in enumerate(station_names):
        lon_index = np.argmin(np.abs(lon - station_lons[i]))
        lat_index = np.argmin(np.abs(lat - station_lats[i]))
        node_name = f"cell_{int(lat_index)}_{int(lon_index)}"
        outlets.append(node_name)
    
    return outlets, domain_dataset
    
def buildRivernetwork_level1_GRB(evb_dir_modeling, threshold=None):
    #* import to check the river network
    outlets, domain_dataset = get_outlets_nodes(evb_dir_modeling)
    
    river_network = buildRivernetwork_level1(
        evb_dir_modeling,
        threshold=threshold,
        domain_dataset=domain_dataset,
        plot_bool=True,
        labeled_nodes=outlets,
    )
    
    save_path_river_network = os.path.join(evb_dir_modeling.Hydroanalysis_dir, "river_network_graph.pkl")
    save_path_river_network_full = os.path.join(evb_dir_modeling.Hydroanalysis_dir, "river_network_graph_full.pkl")
    save_path_river_network_connected = os.path.join(evb_dir_modeling.Hydroanalysis_dir, "river_network_graph_connected.pkl")
    
    with open(save_path_river_network, "wb") as f:
        pickle.dump(river_network["river_network_graph"], f)
    
    with open(save_path_river_network_full, "wb") as f:
        pickle.dump(river_network["river_network_graph_full"], f)
    
    with open(save_path_river_network_connected, "wb") as f:
        pickle.dump(river_network["river_network_graph_connected"], f)
        
    river_network["figs"]["fig_river_network"].savefig(os.path.join(evb_dir_modeling.Hydroanalysis_dir, "fig_river_network.tiff"))
    river_network["figs"]["fig_river_network_full"].savefig(os.path.join(evb_dir_modeling.Hydroanalysis_dir, "fig_river_network_full.tiff"))
    river_network["figs"]["fig_river_network_connected"].savefig(os.path.join(evb_dir_modeling.Hydroanalysis_dir, "fig_river_network_connected.tiff"))
    
# def move_outlets():
#     dpc_VIC_level3 = dataProcess_VIC_level3_GRB(
#             load_path=evb_dir_modeling._dpc_VIC_level3_path,
#             reset_on_load_failure=False,
#     )
    
#     gauge_info = dpc_VIC_level3.get_data_from_cache("basin_attribute")[0]
#     station_lons = [gauge_info["camels_topo:gauge_lon"].values[0]]
#     station_lats = [gauge_info["camels_topo:gauge_lat"].values[0]]
    
#     domain_dataset = readDomain(evb_dir_modeling)
#     lon = domain_dataset.variables["lon"][:]
#     lat = domain_dataset.variables["lat"][:]
    
#     outlets = []
#     outlets_coord_index = []
#     for i, name in enumerate(station_names):
#         lon_index = np.argmin(np.abs(lon - station_lons[i]))
#         lat_index = np.argmin(np.abs(lat - station_lats[i]))
#         node_name = f"cell_{int(lat_index)}_{int(lon_index)}"
#         outlets.append(node_name)
#         outlets_coord_index.append((lon_index, lat_index))
    
    # to modify
    # outlets_coord_index_moved = [
    #     (outlets_coord_index[0][0], outlets_coord_index[0][1]),
    # ]
    # outlets_coord_index_moved = [
    #     (outlets_coord_index[0][0], outlets_coord_index[0][1]),
    #     (outlets_coord_index[1][0], outlets_coord_index[1][1]),
    #     (outlets_coord_index[2][0], outlets_coord_index[2][1]),
    #     (outlets_coord_index[3][0], outlets_coord_index[3][1]),
    #     (outlets_coord_index[4][0], outlets_coord_index[4][1]),
    # ]

    # gauge_info_moved = deepcopy(gauge_info)
    
    # for i, name in enumerate(station_names):
    #     lon_index = outlets_coord_index_moved[i][0]
    #     lat_index = outlets_coord_index_moved[i][1]
    #     gauge_info_moved[name]["gauge_coord(lon, lat)_level1"] = [lon[lon_index], lat[lat_index]]
    #     print(f"{name}: {gauge_info[name]['gauge_coord(lon, lat)_level1']} -> {gauge_info_moved[name]['gauge_coord(lon, lat)_level1']}")
    
    # # save to dpc_VIC_level3
    # dpc_VIC_level3.clear_data_from_cache(
    #     save_names=["gauge_info"],
    #     step_name="load_gauge_info"
    # )
    
    # dpc_VIC_level3.save_data_to_cache(
    #     save_name="gauge_info",
    #     data=gauge_info_moved,
    #     data_level="basin_level",
    #     step_name="load_gauge_info",
    # )
    
    # dpc_VIC_level3.save_state(evb_dir_modeling._dpc_VIC_level3_path)
    

if __name__ == "__main__":
    # mosaic_dem()
    # clip_dem()
    # build_dem_level0_GRB(evb_dir_modeling)
    # hydroanalysis_level0_GRB(evb_dir_modeling)
    hydroanalysis_level1_GRB(evb_dir_modeling, reverse_lat)
    buildRivernetwork_level1_GRB(evb_dir_modeling, threshold=2)
    # move_outlets()
    # clip_dem_for_basin_shp()
    