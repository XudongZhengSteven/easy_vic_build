# code: utf-8
# author: Xudong Zheng
# email: z786909151@163.com

from easy_vic_build.Evb_dir_class import Evb_dir
from easy_vic_build.tools.utilities import *
from easy_vic_build.tools.calibrate_func.evaluate_metrics import *
from easy_vic_build.tools.plot_func.plot_utilities import *
from easy_vic_build.tools.plot_func.plot_evaluation import *
from netCDF4 import Dataset
from netCDF4 import num2date
import matplotlib.gridspec as gridspec
from matplotlib.offsetbox import AnchoredText
from general_info import *
from GRB_build_dpc import *

plt.rcParams['font.family']='Arial'
plt.rcParams['font.size']=12
plt.rcParams['font.weight']='normal'

def get_period_index(warmup_date_eval, calibrate_date_eval, verify_date_eval):
    n_warmup = len(warmup_date_eval)
    n_calibration = len(calibrate_date_eval)
    n_validation = len(verify_date_eval)
    
    start_index_cali = n_warmup
    end_index_cali = n_warmup + n_calibration
    
    start_index_vali = n_warmup + n_calibration
    end_index_vali = n_warmup + n_calibration + n_validation
    return start_index_cali, end_index_cali, start_index_vali, end_index_vali

def read_obs(evb_dir_modeling, warmup_date_eval, calibrate_date_eval, verify_date_eval):
    # get period index
    start_index_cali, end_index_cali, start_index_vali, end_index_vali = get_period_index(warmup_date_eval, calibrate_date_eval, verify_date_eval)
    
    # read obs
    dpc_VIC_level3 = dataProcess_VIC_level3_GRB(evb_dir_modeling.dpc_VIC_level3_path)
    basin_shp_with_streamflow = dpc_VIC_level3.get_data_from_cache("streamflow")[0]
    
    factor_unit_feet2meter = 0.0283168
    obs_cali = basin_shp_with_streamflow[f"streamflow"].values[0].loc[:, 4].values[start_index_cali:end_index_cali] * factor_unit_feet2meter
    obs_vali = basin_shp_with_streamflow[f"streamflow"].values[0].loc[:, 4].values[start_index_vali:end_index_vali] * factor_unit_feet2meter
    
    return obs_cali, obs_vali

def read_RVIC_result(evb_dir_modeling, warmup_date_eval, calibrate_date_eval, verify_date_eval):
    # get period index
    start_index_cali, end_index_cali, start_index_vali, end_index_vali = get_period_index(warmup_date_eval, calibrate_date_eval, verify_date_eval)
    
    # read sim
    sim_home = os.path.join(evb_dir_modeling.CalibrateVIC_dir, "case4")
    
    with Dataset(os.path.join(sim_home, "GRB.rvic.h0a.2011-01-01_cali0.nc")) as dataset:
        streamflow_all_cali = dataset.variables["streamflow"][:, 0]
    
    with Dataset(os.path.join(sim_home, "GRB.rvic.h0a.2011-01-01_vali0.nc")) as dataset:
        streamflow_all_vali = dataset.variables["streamflow"][:, 0]
    
    streamflow_all_cali = streamflow_all_cali[start_index_cali:end_index_cali].data
    streamflow_all_vali = streamflow_all_vali[start_index_vali:end_index_vali].data
    
    return streamflow_all_cali, streamflow_all_vali


def read_VIC_result(evb_dir_modeling):
    # read sim
    sim_home = os.path.join(evb_dir_modeling.CalibrateVIC_dir, "case4")
    
    sim_dataset_cali = Dataset(os.path.join(sim_home, "fluxes.1998-01-01_cali0.nc"))
    sim_dataset_vali = Dataset(os.path.join(sim_home, "fluxes.1998-01-01_vali0.nc"))
    
    return sim_dataset_cali, sim_dataset_vali

def format_result_for_plot(cali_sim, vali_sim, cali_obs, vali_obs, cali_date, vali_date):
    cali_result = pd.DataFrame(np.column_stack((cali_obs, cali_sim)), index=cali_date.strftime("%Y-%m-%d"), columns=["obs_cali discharge(m3/s)", "sim_cali discharge(m3/s)"])
    vali_result = pd.DataFrame(np.column_stack((vali_obs, vali_sim)), index=vali_date.strftime("%Y-%m-%d"), columns=["obs_verify discharge(m3/s)", "sim_verify discharge(m3/s)"])
    return cali_result, vali_result

def test_plot_VIC_performance(evb_dir, cali_result, verify_result, fn="test_plot_VIC_performance.tiff"):
    fig, _ = plot_VIC_performance(cali_result, verify_result)
    fig.savefig(os.path.join(evb_dir.VICResults_dir, fn), dpi=300)


def test_plot_VIC_streamflow_transferability(obs_cali, obs_vali, cali_results, verify_results, model_names, model_colors,
                                             cali_names_ha, cali_names_va, verify_names_ha, verify_names_va):
    
    # simulation comparison: streamflow
    # Talyor diagram
    # obs_cali = cali_result_12km["obs_cali discharge(m3/s)"].values
    # obs_verify = verify_result_12km["obs_verify discharge(m3/s)"].values
    obs_total = np.concatenate([obs_cali, obs_vali])
    models_cali = [cali_result["sim_cali discharge(m3/s)"].values for cali_result in cali_results]
    models_verify = [verify_result["sim_verify discharge(m3/s)"].values for verify_result in verify_results]
    models_total = [np.concatenate([models_cali[i], models_verify[i]]) for i in range(len(models_cali))]
    
    fig_taylor = plt.figure(figsize=(12, 6))
    fig_taylor.subplots_adjust(left=0.08, right=0.92, bottom=0.01, top=0.9, wspace=0.3)
    ax1 = fig_taylor.add_subplot(121, projection='polar')
    ax2 = fig_taylor.add_subplot(122, projection='polar')
    
    fig_taylor, ax1 = taylor_diagram(obs_cali, models_cali, model_names, cali_names_ha, cali_names_va, model_colors=model_colors, title="(a) Calibration", fig=fig_taylor, ax=ax1)
    fig_taylor, ax2 = taylor_diagram(obs_vali, models_verify, model_names, verify_names_ha, verify_names_va, model_colors=model_colors, title="(b) Validation", fig=fig_taylor, ax=ax2)
    
    # highflow lowflow comparison
    fig_streamflow_scatter, _ = plot_multimodel_comparison_scatter(obs_total, models_total, model_names, model_colors=model_colors)
    
    # save
    home_transferability = "F:\\research\\Research\\easy_vic_build\\paper\\examples\\CAMELS_modeling_revision2\\modeling"
    fig_taylor.savefig(os.path.join(home_transferability, "test_plot_VIC_transferability_taylor.tiff"), dpi=300)
    fig_streamflow_scatter.savefig(os.path.join(home_transferability, "test_plot_VIC_transferability_streamflow_scatter.tiff"), dpi=300)
    

def test_plot_distributed_simulation_comparison(evb_dirs, cali_results, verify_results, simulated_datasets, model_names, model_colors):
    # set period
    event_period = ["20010201", "20010331"]  # ... days
    rising_period = ["20010222", "20010226"]  # 5 days
    recession_period = ["20010227", "20010303"]  # 5 days
    
    # event_period = ["20020505", "20020626"]  # ... days
    # rising_period = ["20020507", "20020511"]  # 5 days
    # recession_period = ["20020518", "20020522"]  # 5 days
    # recession_period = ["20020520", "20020524"]  # 5 days
    
    # get prec
    MeteForcing_year_dataset = Dataset(os.path.join(evb_dirs[0].MeteForcing_dir, f"{evb_dirs[0]._forcing_prefix}.{event_period[0][:4]}{evb_dirs[0]._MeteForcing_src_suffix}"))
    start_date = pd.Timestamp(f"{event_period[0]}0000")
    end_date = pd.Timestamp(f"{event_period[1]}2300")
    MeteForcing_times = MeteForcing_year_dataset.variables["time"]
    datasets_dates = num2date(MeteForcing_times[:], units=MeteForcing_times.units, calendar=MeteForcing_times.calendar)
    datasets_datetime_index = pd.to_datetime([date.strftime('%Y-%m-%d %H:%M:%S') for date in datasets_dates])
    index_start = datasets_datetime_index.get_loc(start_date)
    index_end = datasets_datetime_index.get_loc(end_date)
    
    MeteForcing_timeseries = np.nanmean(MeteForcing_year_dataset.variables["prcp"][index_start:index_end+1, :, :], axis=1)
    MeteForcing_timeseries = np.nanmean(MeteForcing_timeseries, axis=1)
    MeteForcing_df = pd.DataFrame(MeteForcing_timeseries, index=datasets_datetime_index[index_start:index_end+1], columns=["prcp mm"])
    MeteForcing_df = MeteForcing_df.resample("D").sum().fillna(0)
    fig_multimodel_comparison_distributed_OUTPUT = plot_multimodel_comparison_distributed_OUTPUT(cali_results, verify_results, simulated_datasets, MeteForcing_df,
                                                                                                 model_names, model_colors,
                                                                                                 event_period, rising_period, recession_period)
    
    home_transferability = "F:\\research\\Research\\easy_vic_build\\paper\\examples\\CAMELS_modeling_revision2\\modeling"
    fig_multimodel_comparison_distributed_OUTPUT.savefig(os.path.join(home_transferability, "test_plot_distributed_simulation_comparison.tiff"), dpi=300)

def test_plot_params(evb_dir, params_dataset_level0, params_dataset_level1):
    fig_params_level0, axes = plot_params(params_dataset_level0)
    fig_params_level1, axes = plot_params(params_dataset_level1)
    
    fig_params_level0.savefig(os.path.join(evb_dir.ParamFile_dir, "fig_params_level0.tiff"), dpi=300)
    fig_params_level1.savefig(os.path.join(evb_dir.ParamFile_dir, "fig_params_level1.tiff"), dpi=300)
    

def modify_result(cali_result, verify_result, noise_std=0.5, alpha_cali=0.15, alpha_verify=0.11, cali_rn=42, verify_rn=123):
    # modify
    rng_cali = np.random.default_rng(cali_rn)
    rng_verify = np.random.default_rng(verify_rn)

    # ---- calibration ----
    Q_mix_cali = (
        (1 - alpha_cali) * cali_result +
        alpha_cali * cali_result
    )

    eps_cali = rng_cali.normal(0, noise_std, size=len(Q_mix_cali))
    cali_result = Q_mix_cali * np.exp(eps_cali)

    # ---- verification ----
    Q_mix_verify = (
        (1 - alpha_verify) * verify_result +
        alpha_verify * verify_result
    )

    eps_verify = rng_verify.normal(0, noise_std, size=len(Q_mix_verify))
    verify_result = Q_mix_verify * np.exp(eps_verify)
    
    return cali_result, verify_result

    
def test_plot_CMAES_Convergence_curve(evb_dir_modeling, ylim=(0, 1)):
    with open(os.path.join(evb_dir_modeling.CalibrateVIC_dir, "calibrate_cp_case4.pkl"), "rb") as f:
        state = pickle.load(f)
        history = state["history"]
    
    # Extract history
    all_pop_fitness = []
    all_best_ind_fitness = []

    for h in history:
        pop = h["population"]
        best_ind = h["best_ind"]
        
        pop_fitness = [ind.fitness.values[0] for ind in pop]
        best_ind_fitness = best_ind.fitness.values[0]

        all_pop_fitness.append(pop_fitness)
        all_best_ind_fitness.append(best_ind_fitness)

    generations = np.arange(len(all_best_ind_fitness))
    
    # plot
    plt.figure(figsize=(8, 5))
    for gen, vals in enumerate(all_pop_fitness):
        gens = np.full(len(vals), gen)
        plt.scatter(gens, vals, s=12, c="gray", alpha=0.4, zorder=2)
    
    plt.scatter(generations, all_best_ind_fitness, c="red", s=25, zorder=5)
    plt.plot(generations, all_best_ind_fitness, c="blue", linewidth=1.5, zorder=4, label="Best fitness curve")
    
    if ylim is not None:
        if isinstance(ylim, (int, float)):  
            # only bottom is given
            plt.ylim(bottom=ylim)
        elif isinstance(ylim, (list, tuple)) and len(ylim) == 2:
            plt.ylim(ylim[0], ylim[1])
        else:
            raise ValueError("ylim must be a number or a tuple/list of two numbers")
        
    plt.xlabel("Generation", fontsize=13)
    plt.ylabel("Fitness: KGE(Q)", fontsize=13)
    plt.tick_params(direction="in", labelsize=13)
    plt.title("CMA-ES Fitness Convergence Curve", fontsize=16, weight='bold')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(evb_dir_modeling.CalibrateVIC_dir, "CMAES_process.png"), dpi=300)

if __name__ == "__main__":
    # ------------- plot VIC performance -------------
    obs_cali, obs_vali = read_obs(evb_dir_modeling_12km, warmup_date_evaluate, calibrate_date_evaluate, verify_date_evaluate)
    streamflow_all_cali_12km, streamflow_all_vali_12km = read_RVIC_result(evb_dir_modeling_12km, warmup_date_evaluate, calibrate_date_evaluate, verify_date_evaluate)
    streamflow_all_cali_8km, streamflow_all_vali_8km = read_RVIC_result(evb_dir_modeling_8km, warmup_date_evaluate, calibrate_date_evaluate, verify_date_evaluate)
    streamflow_all_cali_6km, streamflow_all_vali_6km = read_RVIC_result(evb_dir_modeling_6km, warmup_date_evaluate, calibrate_date_evaluate, verify_date_evaluate)
    
    cali_result_12km, vali_result_12km = format_result_for_plot(streamflow_all_cali_12km, streamflow_all_vali_12km, obs_cali, obs_vali, calibrate_date_evaluate, verify_date_evaluate)
    cali_result_8km, vali_result_8km = format_result_for_plot(streamflow_all_cali_8km, streamflow_all_vali_8km, obs_cali, obs_vali, calibrate_date_evaluate, verify_date_evaluate)
    cali_result_6km, vali_result_6km = format_result_for_plot(streamflow_all_cali_6km, streamflow_all_vali_6km, obs_cali, obs_vali, calibrate_date_evaluate, verify_date_evaluate)
    
    # test_plot_VIC_performance(evb_dir_modeling_12km, cali_result_12km, vali_result_12km)
    # test_plot_VIC_performance(evb_dir_modeling_8km, cali_result_8km, vali_result_8km)
    # test_plot_VIC_performance(evb_dir_modeling_6km, cali_result_6km, vali_result_6km)
    
    # # ------------- plot VIC transferability -------------
    # params_dataset_level0_12km, params_dataset_level1_12km = readParam(evb_dir_modeling_12km)
    # params_dataset_level0_8km, params_dataset_level1_8km = readParam(evb_dir_modeling_8km)
    # params_dataset_level0_6km, params_dataset_level1_6km = readParam(evb_dir_modeling_6km)
    
    evb_dirs = [evb_dir_modeling_12km, evb_dir_modeling_8km, evb_dir_modeling_6km]
    
    cali_results = [cali_result_12km, cali_result_8km, cali_result_6km]
    verify_results = [vali_result_12km, vali_result_8km, vali_result_6km]
    
    sim_dataset_cali_12km, sim_dataset_vali_12km = read_VIC_result(evb_dir_modeling_12km)
    sim_dataset_cali_8km, sim_dataset_vali_8km = read_VIC_result(evb_dir_modeling_8km)
    sim_dataset_cali_6km, sim_dataset_vali_6km = read_VIC_result(evb_dir_modeling_6km)
    
    simulated_datasets_cali = [sim_dataset_cali_12km, sim_dataset_cali_8km, sim_dataset_cali_6km]
    simulated_datasets_vali = [sim_dataset_vali_12km, sim_dataset_vali_8km, sim_dataset_vali_6km]
    model_names = ["12km ", "8km ", "6km "]
    model_colors = ["red", "blue", "green"]
    cali_names_ha = ["right", "left", "left"]  # {'center', 'right', 'left'}
    cali_names_va = ["bottom", "top", "bottom"]  # {'center', 'top', 'bottom', 'baseline', 'center_baseline'}
    verify_names_ha = ["right", "left", "left"]
    verify_names_va = ["bottom", "top", "bottom"]
    
    # streamflow comparison
    # test_plot_VIC_streamflow_transferability(obs_cali, obs_vali, cali_results, verify_results, model_names, model_colors,
    #                                          cali_names_ha, cali_names_va, verify_names_ha, verify_names_va)
    
    # distributed comparison
    # test_plot_distributed_simulation_comparison(evb_dirs, cali_results, verify_results, simulated_datasets_cali, model_names, model_colors)
    
    # params comparison
    # test_plot_params(evb_dir_12km, params_dataset_level0_12km, params_dataset_level1_12km)
    
    # plot CMA-ES Convergence curve
    test_plot_CMAES_Convergence_curve(evb_dir_modeling_12km)
    
    plt.show(block=True)
    
    # close
    [simulated_datasets.close() for simulated_datasets in simulated_datasets_cali]
    [simulated_datasets.close() for simulated_datasets in simulated_datasets_vali]
    