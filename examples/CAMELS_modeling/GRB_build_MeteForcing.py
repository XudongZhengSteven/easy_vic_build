# code: utf-8
# author: Xudong Zheng
# email: z786909151@163.com

from general_info import *
from GRB_build_dpc import dataProcess_VIC_level2_GRB
from easy_vic_build.tools.mete_func.build_MeteForcing_interface import buildMeteForcing_interface
from easy_vic_build import build_MeteForcing


class buildMeteForcing_interface_GRB(buildMeteForcing_interface):
    def set_vars_names_map(self):
        self.vars_names_maps = {
            "tas": "tmp_avg_C",
            "prcp": "pre_mm_per_step", #"pre_mm_per_day",  # per_step (H) is right
            "pres": "prs_kPa",
            "dswrf": "swd_W_per_m2",
            "dlwrf": "lwd_W_per_m2",
            "vp": "vp_kPa",
            "wind": "wind_m_per_s"
        }

def HRB_build_MeteForcing(evb_dir_modeling):
    # read dpc_VIC_level2
    dpc_VIC_level2_NLDAS = dataProcess_VIC_level2_GRB(evb_dir_modeling._dpc_VIC_level2_path.replace(".pkl", "_NLDAS.pkl"))
    
    # merge
    dpc_VIC_level2_NLDAS.merge_grid_data()
    
    # build
    buildMeteForcing_interface_instance = build_MeteForcing.buildMeteForcing(
        evb_dir_modeling,
        dpc_VIC_level2_NLDAS,
        date_period,
        date_period,
        buildMeteForcing_interface_GRB,
        reverse_lat=True,
        stand_grids_lat_level2=None,
        stand_grids_lon_level2=None,
        rows_index_level2=None,
        cols_index_level2=None,
        file_format="NETCDF4",
        timestep=timestep,
    )
    

if __name__ == "__main__":
    HRB_build_MeteForcing(evb_dir_modeling)