# code: utf-8
# author: Xudong Zheng
# email: z786909151@163.com

import os
from general_info import *
from easy_vic_build.bulid_Domain import buildDomain, addElevIntoDomain
from easy_vic_build.tools.utilities import readParam
from GRB_build_dpc import dataProcess_VIC_level0_GRB, dataProcess_VIC_level1_GRB, dataProcess_VIC_level3_GRB


def build_domain_GRB(evb_dir_modeling, reverse_lat=True):    
    # read dpc_VIC_level
    dpc_VIC_level0 = dataProcess_VIC_level0_GRB(evb_dir_modeling._dpc_VIC_level0_path)
    dpc_VIC_level1 = dataProcess_VIC_level1_GRB(evb_dir_modeling._dpc_VIC_level1_path)
    dpc_VIC_level3 = dataProcess_VIC_level3_GRB(evb_dir_modeling._dpc_VIC_level3_path)
    basin_shp = dpc_VIC_level3.get_data_from_cache("basin_shp")[0]
    
    # level1
    # evb_dir_modeling.domainFile_path = os.path.join(evb_dir_modeling.DomainFile_dir, f"domain_{station_name}.nc")
    buildDomain(
        evb_dir_modeling,
        dpc_VIC_level1,
        reverse_lat,
        basin_shp
    )
    
if __name__ == "__main__":
    # build domain
    build_domain_GRB(evb_dir_modeling, reverse_lat)
    