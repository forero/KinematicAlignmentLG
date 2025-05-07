from funcs_cosmo import *
from tqdm import tqdm


def read_data(sim_file,cosmo_model,bound_pair_mass = True,pair_convention = 'velocity'):
    sim_data = read_sim_data(sim_file)

    if pair_convention == 'mass':
        sim_data = exchange_pairs_by_mass(sim_data.copy())
    elif pair_convention == 'velocity':
        sim_data = exchange_pairs_by_velocity(sim_data.copy())

    sim_data = apply_units(sim_data.copy(),cosmo_model)

    if bound_pair_mass:
        sim_data = filter_mass_pairs(sim_data.copy())

    return sim_data


def get_dists(sim_data,cosmo,shift_pos=True):
    v_cm = get_vcm(sim_data)
    speed_vcm = np.linalg.norm(v_cm,axis=1)

    if shift_pos:
        p_rel = shift_positions(sim_data,cosmo,0.1)
    else:
        p_rel = sim_data['pos_A'] - sim_data['pos_B']

    mu = get_mu(v_cm,p_rel)

    v_rel = sim_data['vel_A'] - sim_data['vel_B']
    vrel_rad, vrel_tan = v_rad_tan(v_rel,p_rel,correct_HubbleFlow=True,H=cosmo.H(0.1))

    mass_LG = sim_data['mass_A'] + sim_data['mass_B']

    return {'mu':mu, 'p_rel':p_rel, 'v_rel':v_rel, 'speed_vcm':speed_vcm,
            'vrel_rad':vrel_rad,'vrel_tan':vrel_tan, 'mass_LG':mass_LG}


def get_masks(obs_data, dists,cosmo,v_rad_max=0*u.km/u.s):
    mask_neg = find_neg_pairs(dists['vrel_rad'],v_rad_max)
    mask_close = find_close_pairs(dists['p_rel'],cosmo.H(0.1),option='less')
    mask_fast = find_fast_pairs(dists['speed_vcm'],obs_data['v_cm'],option='greater')
    mask_aligned = find_aligned_pairs(dists['mu'],obs_data['mu'],option='less')

    mask_trad = mask_neg & mask_close
    mask_real = mask_neg & mask_close & mask_fast & mask_aligned

    masks = [mask_trad, mask_real]
    
    return masks


def apply_masks(dists,masks):
    all_filtered_dists = dists.copy()
    for key in dists.keys():
        filtered_dists = []
        dist = dists[key]

        for mask in masks:
                filtered_dists.append(dist[mask])
        
        all_filtered_dists[key] = filtered_dists

    return all_filtered_dists


def get_stats_results(filtered_dists,labels):
    mode = np.zeros(len(labels))
    mean = np.zeros(len(labels))
    median = np.zeros(len(labels))
    std = np.zeros(len(labels))
    size = np.zeros(len(labels))
    mean_diff = np.zeros(len(labels))
    ks_pvalues = np.zeros(len(labels))
    ks_statistics = np.zeros(len(labels))
    max_values = np.zeros(len(labels))
    min_values = np.zeros(len(labels))

    for i in range(len(labels)):
        filtered_dists[i] = filtered_dists[i].value
        mode[i] = stats.mode(filtered_dists[i]).mode
        mean[i] = np.mean(filtered_dists[i])
        median[i] = np.median(filtered_dists[i])
        std[i] = np.std(filtered_dists[i],ddof=1)
        max_values[i] = np.max(filtered_dists[i])
        min_values[i] = np.min(filtered_dists[i])
        size[i] = len(filtered_dists[i])

        if i == 0:
            mean_diff[i] = np.nan
            ks_pvalues[i] = np.nan
        else:
            mean_diff[i] = (mean[i] - mean[0]) / mean[0] * 100
            ks_pvalues[i], ks_statistics[i] = ks_pvalue_statisitc(filtered_dists[0],filtered_dists[i])


    results = pd.DataFrame({'Mode':mode,'Median':median,'Mean':mean,'Std':std,'Min':min_values,'Max':max_values,
                            'M diff':mean_diff,'statistic':ks_statistics,'pvalue':ks_pvalues,'Size':size},index = labels)

    
    return results


def all_cosmo_results(file_names, cosmo_models, cosmo_tags, obs_data, labels, suffix):
    all_results = {}
    final_dists = {}

    for i in tqdm(range(len(file_names)), desc='Processing cosmologies'):
        sim_data = read_data(file_names[i], cosmo_models[i], bound_pair_mass=True, pair_convention='velocity')

        dists = get_dists(sim_data.copy(), cosmo_models[i], shift_pos=True)
        masks = get_masks(obs_data, dists.copy(), cosmo_models[i], v_rad_max=0*u.km/u.s)

        filtered_dists = apply_masks(dists.copy(), masks)

        dists_M = filtered_dists['mass_LG']
        dists_vrel_rad = filtered_dists['vrel_rad']
        dists_vrel_tan = filtered_dists['vrel_tan']
        dists_mu = filtered_dists['mu']
        dists_vcm = filtered_dists['speed_vcm']

        results_M = get_stats_results(dists_M, labels)
        results_v_rel_rad = get_stats_results(dists_vrel_rad, labels)
        results_v_rel_tan = get_stats_results(dists_vrel_tan, labels)

        all_results[i] = {
            'mass_LG': results_M,
            'vrel_rad': results_v_rel_rad,
            'vrel_tan': results_v_rel_tan
        }

        final_dists[i] = {
            'vrel_rad': dists_vrel_rad,
            'vrel_tan': dists_vrel_tan,
            'mu': dists_mu,
            'vcm': dists_vcm,
            'mass_LG': dists_M
        }
    
    df_results = pd.concat({k: pd.concat(v) for k, v in all_results.items()}, axis=0)
    df_results.index = pd.MultiIndex.from_tuples(
        [(cosmo_tags[level[0]], level[1], level[2]) for level in df_results.index],
        names=['cosmo', 'variable', 'filter']
    )
    
    records = []
    index_tuples = []

    for i, my_dict in final_dists.items():
        cosmo_tag = cosmo_tags[i] 
        for var, arrays in my_dict.items():
            for j, quantity_array in enumerate(arrays):
                index_tuples.append((cosmo_tag, var, labels[j]))
                records.append(quantity_array)

    index = pd.MultiIndex.from_tuples(index_tuples, names=["cosmo", "variable", "filter"])
    df_dists = pd.DataFrame({'dist': records}, index=index)

    print('Saving results...')
    df_results.to_pickle('results/cosmo_results_' + suffix + '.pkl')
    df_dists.to_pickle('results/dists_' + suffix + '.pkl')
    print('Results saved.')

    return df_results


def all_cosmo_analysis(df_results,suffix):
    # Remove cosmologies with no significant differences
    df_filtered = df_results[df_results['pvalue'] < 0.05]

    # Mean and number of cosmologies with significant differences by filter
    df_filtered2 = df_results[(df_results['pvalue'] < 0.05) | (df_results['pvalue'].isna())]
    df_means = df_filtered2.groupby(level=[1,2]).mean()
    df_counts = df_filtered2.groupby(level=[1,2]).size()

    # Count the number of cosmologies with significant differences
    df_counts.name = 'counts'
    df_cosmo_analysis = pd.concat([df_means,df_counts],axis=1,keys=['mean','num_cosmo'])

    # Save results
    print('Saving analysis results...')
    df_filtered.to_pickle('results/cosmo_results_significant_' + suffix + '.pkl')
    df_cosmo_analysis.to_pickle('results/cosmo_analysis_' + suffix + '.pkl')
    print('Analysis results saved.')

    return None


def main():
    # Data files
    file_names, cosmo_names, cosmo_tags = read_files('data')
    cosmo_models = create_cosmo(cosmo_names)
    obs_data = read_obs_data('results/montecarlo_results.csv')

    # Sample names       
    labels = ['Trad','Real']

    # Directory to save results
    suffix = input('Enter suffix for results: ')

    # Get results
    df_results = all_cosmo_results(file_names,cosmo_models,cosmo_tags,obs_data,labels,suffix)

    # Significance and average analysis
    all_cosmo_analysis(df_results,suffix)

main()