# code: utf-8
# author: Xudong Zheng
# email: z786909151@163.com

from general_info import *
from easy_vic_build.build_RVIC_Param import buildRVICParam_basic
from easy_vic_build.tools.utilities import *
from easy_vic_build.tools.routing_func.create_uh import createGUH
from easy_vic_build.tools.params_func.params_set import *
from GRB_build_dpc import dataProcess_VIC_level3_GRB

def GRB_build_RVIC_Param(evb_dir_modeling):
    # read params
    domain_dataset = readDomain(evb_dir_modeling)
    
    # read outlets
    dpc_VIC_level3 = dataProcess_VIC_level3_GRB(
            load_path=evb_dir_modeling._dpc_VIC_level3_path,
            reset_on_load_failure=False,
    )
    
    # read snaped outlet gdf
    snaped_outlet_gdf = gpd.read_file(os.path.join(
        evb_dir_modeling.Hydroanalysis_dir,
        "wbw_working_directory_level1",
        f"snaped_outlets_with_reference.shp"
    ))
    
    # build RVICParam_general
    buildRVICParam_basic(evb_dir_modeling, domain_dataset,
                           ppf_kwargs={
                               "names": [station_name],
                               "lons": [snaped_outlet_gdf.geometry.x.values[0]],
                               "lats": [snaped_outlet_gdf.geometry.y.values[0]]
                            },
                           
                           uh_params={
                               "createUH_func": createGUH,
                               "uh_dt": 3600,
                               "tp": guh_params["tp"]["default"][0],
                               "mu": guh_params["mu"]["default"][0],
                               "m": guh_params["m"]["default"][0],
                               "plot_bool": True, "max_day":None, "max_day_range": (0, 10), "max_day_converged_threshold": 0.001
                            },
                           
                           cfg_params={
                               "VELOCITY": 1.5,
                               "DIFFUSION": 800.0,
                               "OUTPUT_INTERVAL": 86400,
                               "SUBSET_DAYS": 10,
                               "CELL_FLOWDAYS": 2,
                               "BASIN_FLOWDAYS": 50
                           }
                        )
    
    domain_dataset.close()
    
if __name__ == "__main__":
    GRB_build_RVIC_Param(evb_dir_modeling)
    