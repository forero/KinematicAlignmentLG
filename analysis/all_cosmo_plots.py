from funcs_cosmo import cumulative_distribution, read_obs_data
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import os
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches


def plot_cdf(dists,label,obs_value,uncertainty,xlim,variable,fig_name,iteration_dir,show_fig=False):
    '''Plot the cumulative distributions'''
    plot_path = os.path.join(iteration_dir,fig_name + '.pdf')
    line_styles = ['-', '--', '-.', ':', '-', '--', '-.', ':']
    alphas = [1, 0.8, 0.6, 1, 0.8, 0.6]

    for i in range(len(dists)):
        mu_sorted, cdf = cumulative_distribution(dists[i])
        plt.plot(mu_sorted, cdf, label=label[i],linestyle=line_styles[i],alpha=alphas[0], linewidth=2)
    
    plt.fill_betweenx([0, 1], obs_value - uncertainty, obs_value + uncertainty, color='skyblue', alpha=0.3, label='Observed value')
    plt.xlim(xlim)
    plt.xlabel(variable)
    plt.ylabel('CDF')
    plt.legend(loc='best')
    plt.grid()
    plt.tight_layout()
    plt.savefig(plot_path)
    if show_fig:
        plt.show()
    plt.clf()


def plot_cdf_kinematics(df_velocities,obs_data,labels,plot_directory, num_cosmo='c000'):
    dists_mu_raw = df_velocities.xs((num_cosmo, 'mu'), level=('cosmo', 'variable')).values
    dists_vcm_raw = df_velocities.xs((num_cosmo, 'vcm'), level=('cosmo', 'variable')).values
    dists_vrel_rad_raw = df_velocities.xs((num_cosmo, 'vrel_rad'), level=('cosmo', 'variable')).values
    dists_vrel_tan_raw = df_velocities.xs((num_cosmo, 'vrel_tan'), level=('cosmo', 'variable')).values

    dists_mu = [x[0].value for x in dists_mu_raw]
    dists_vcm = [x[0].value for x in dists_vcm_raw]
    dists_vrel_rad = [x[0] for x in dists_vrel_rad_raw]
    dists_vrel_tan = [x[0] for x in dists_vrel_tan_raw]

    labels_mu = labels.copy()
    labels_vcm = labels.copy()

    uniform = np.random.uniform(-1,1,len(dists_mu[0]))
    dists_mu.insert(0,uniform)
    labels_mu.insert(0,'Uniform') 
    
    plot_cdf(dists_mu,labels_mu,obs_data['mu'][0],obs_data['mu'][1],
             [-1,1],r'$\mu$','mu_cdf_' + num_cosmo,plot_directory)

    plot_cdf(dists_vcm,labels_vcm,obs_data['v_cm'][0],obs_data['v_cm'][1],
             [0,1200],r'$v_{b}$ $[\text{kms}^{-1}]$','v_cm_cdf_' + num_cosmo,plot_directory)

    plot_cdf(dists_vrel_rad,labels,obs_data['v_rad'][0],obs_data['v_rad'][1], 
             [-500,0],r'$v_{r}$ $[\text{kms}^{-1}]$','v_rel_rad_cdf_' + num_cosmo,plot_directory)

    plot_cdf(dists_vrel_tan,labels,obs_data['v_tan'][0],obs_data['v_tan'][1],
            [0,500],r'$v_{t}$ $[\text{kms}^{-1}]$','v_rel_tan_cdf_' + num_cosmo,plot_directory)


def plot_pvalues(df_results,cosmo_names,plot_directory):
    pvalues_vrad = df_results.xs(('vrel_rad', 'Real'), level=['variable', 'filter'])['pvalue']
    pvalues_vtan = df_results.xs(('vrel_tan', 'Real'), level=['variable', 'filter'])['pvalue']

    fig, axes = plt.subplots(nrows=1, ncols=2, sharey=True, figsize=(12,4))
    ax1,ax2 = axes.flatten()

    ax2.bar(cosmo_names, np.log10(pvalues_vtan), color='C0', alpha=0.7, label=r'$v_t$ ')
    ax1.bar(cosmo_names,np.log10(pvalues_vrad), color='C1', alpha=0.7, label=r'$v_r$ ')

    ax1.axhline(y=np.log10(0.05), color='k', linestyle='--', label=r'$\log_{10}(0.05)$')
    ax2.axhline(y=np.log10(0.05), color='k', linestyle='--')

    ax1.set_ylabel(r'$\log_{10}$(p-value)')
    ax1.set_xlabel('Cosmology')
    ax2.set_xlabel('Cosmology')

    ax1.set_xticklabels([])
    ax2.set_xticklabels([])

    fig.legend(loc="lower right", bbox_to_anchor=(0.95, 0.2))
    plt.tight_layout()
    plt.savefig(plot_directory + '/pvalues.pdf')


def plot_cdf_comparison(df_velocities,cosmo_max_rad,cosmo_max_tan,obs_data,plot_directory):
 
    dists_vrel_rad_raw1 = df_velocities.xs((cosmo_max_rad, 'vrel_rad'), level=('cosmo', 'variable')).values
    dists_vrel_tan_raw1 = df_velocities.xs((cosmo_max_rad, 'vrel_tan'), level=('cosmo', 'variable')).values

    dists_vrel_rad1 = [x[0] for x in dists_vrel_rad_raw1]
    dists_vrel_tan1 = [x[0] for x in dists_vrel_tan_raw1]

    dists_vrel_rad_raw2 = df_velocities.xs((cosmo_max_tan, 'vrel_rad'), level=('cosmo', 'variable')).values
    dists_vrel_tan_raw2 = df_velocities.xs((cosmo_max_tan, 'vrel_tan'), level=('cosmo', 'variable')).values

    dists_vrel_rad2 = [x[0] for x in dists_vrel_rad_raw2]
    dists_vrel_tan2 = [x[0] for x in dists_vrel_tan_raw2]

    fig, axes = plt.subplots(nrows=2, ncols=2, sharey='row',sharex='col',figsize=(12, 8))

    ax1,ax2, ax3, ax4 = axes.flatten()

    ax2.fill_betweenx([0, 1],obs_data['v_tan'][0] - obs_data['v_tan'][1],obs_data['v_tan'][0] + obs_data['v_tan'][1], 
                            alpha=0.3, color='skyblue', label='Observed')
    ax1.fill_betweenx([0, 1],obs_data['v_rad'][0] - obs_data['v_rad'][1],obs_data['v_rad'][0] + obs_data['v_rad'][1], 
                            alpha=0.3, color='skyblue')
    ax3.fill_betweenx([0, 1],obs_data['v_rad'][0] - obs_data['v_rad'][1],obs_data['v_rad'][0] + obs_data['v_rad'][1],
                            alpha=0.3, color='skyblue')
    ax4.fill_betweenx([0, 1],obs_data['v_tan'][0] - obs_data['v_tan'][1],obs_data['v_tan'][0] + obs_data['v_tan'][1],
                            alpha=0.3, color='skyblue')
    

    # Cosmo with max difference for v_rad
    ax1.plot(*cumulative_distribution(dists_vrel_rad1[0]),color='C0',label='Traditional')
    ax1.plot(*cumulative_distribution(dists_vrel_rad1[1]), color='C1',linestyle='dashed',label='Realistic - significant')

    ax2.plot(*cumulative_distribution(dists_vrel_tan1[0]),color='C0')
    ax2.plot(*cumulative_distribution(dists_vrel_tan1[1]), color='C2',linestyle='dashdot',label='Realistic - not significant')

    # Cosmo with max difference for v_tan
    ax3.plot(*cumulative_distribution(dists_vrel_rad2[0]),color='C0')
    ax3.plot(*cumulative_distribution(dists_vrel_rad2[1]), color='C2',linestyle='dashdot')

    ax4.plot(*cumulative_distribution(dists_vrel_tan2[0]),color='C0')
    ax4.plot(*cumulative_distribution(dists_vrel_tan2[1]), color='C1',linestyle='dashed')

    ax1.set_ylabel('CDF')
    ax3.set_ylabel('CDF')

    ax1.set_xlim(-400,0)
    ax2.set_xlim(0,400)
    ax3.set_xlim(-400,0)
    ax4.set_xlim(0,400)

    ax3.set_xlabel(r'$v_r$ [$\text{kms}^{-1}$]')
    ax4.set_xlabel(r'$v_t$ [$\text{kms}^{-1}$]')

    fig.legend(loc="center left", bbox_to_anchor=(0.1, 0.3))
    for ax in axes.flatten():
        ax.grid()

    plt.suptitle('Cosmology 004',y=0.95)
    plt.figtext(0.5, 0.5, 'Cosmology 130 ', ha='center', va='center')

    plt.tight_layout()
    plt.savefig(plot_directory + '/cdf_velocities.pdf')


def plot_num_pairs(df_results, cosmo_names,plot_directory):
    filts = ['Trad','Real']
    labels = ['Traditional','Realistic']
    sizes = [df_results.xs(('vrel_rad',f),level=('variable','filter'))['Size'] for f in filts]

    fmts = ['-o', '-s', '-D', '-^', '-x']

    fig, ax = plt.subplots(figsize=(8,6))
    for i, size in enumerate(sizes):
        ax.plot(cosmo_names,size, fmts[i],label=labels[i], linewidth=1.5)
        
    ax.set_xlabel('Cosmology')
    ax.set_ylabel('Number of pairs')
    ax.set_yscale('log')
    ax.set_xticklabels([])
    ax.legend()
    plt.tight_layout()
    plt.savefig(plot_directory + '/number_of_pairs.pdf')


def scatter_plot_cosmo_params(df_results, cosmo_params_df, plot_directory,variables,filters,params,titles,case):
    df_vrad = df_results.loc[(slice(None), slice(None), slice(None), variables[0], filters[0])]
    df_vtan = df_results.loc[(slice(None), slice(None), slice(None), variables[1], filters[1])]

    significance_labels_vrad = (df_vrad['pvalue'] < 0.05).astype(int)  # Binary labels indicating significance
    significance_labels_vtan = (df_vtan['pvalue'] < 0.05).astype(int)  # Binary labels indicating significance

    param1_vrad = cosmo_params_df[params[0][0]]
    param2_vrad = cosmo_params_df[params[0][1]]

    param1_vtan = cosmo_params_df[params[1][0]]
    param2_vtan = cosmo_params_df[params[1][1]]

    fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(10, 6))
    ax1, ax2 = axs.flatten()

    ax1.set_title(titles[0])
    ax2.set_title(titles[1])

    # Define a black-and-white colormap
    cmap = mcolors.ListedColormap(['black', 'white'])
    norm = mcolors.BoundaryNorm(boundaries=[-0.5, 0.5, 1.5], ncolors=2)

    # Scatter plots
    scatter1 = ax1.scatter(param1_vrad, param2_vrad, c=significance_labels_vtan, cmap=cmap, norm=norm,edgecolors='k')
    scatter2 = ax2.scatter(param1_vtan, param2_vtan, c=significance_labels_vrad, cmap=cmap, norm=norm,edgecolors='k')

    # Add colorbars
    cbar2 = fig.colorbar(scatter2, ax=ax2, orientation='vertical', ticks=[0, 1])
    cbar2.ax.set_yticklabels(['Not Significant', 'Significant'],rotation=90)


    # Axis labels
    ax1.set_xlabel(params[0][0])
    ax1.set_ylabel(params[0][1])

    ax2.set_xlabel(params[1][0])
    ax2.set_ylabel(params[1][1])

    plt.tight_layout()
    plt.savefig(plot_directory + '/cosmo_scatter_' + case + '.pdf')


def plot_means(df_results,df_results_significant,plot_directory):
    mean_trad_vrad = df_results.xs(('vrel_rad', 'Trad'), level=['variable', 'filter'])['Mean']
    mean_trad_vtan = df_results.xs(('vrel_tan', 'Trad'), level=['variable', 'filter'])['Mean']


    fig, axs = plt.subplots(nrows=2,ncols=1,figsize=(15,8))
    ax1,ax2 = axs.flatten()

    
    mean_real_vrad = df_results_significant.xs(('vrel_rad', 'Real'), level=['variable', 'filter'])['Mean']
    cosmo_significant = np.array(mean_real_vrad.index.get_level_values(0),dtype=str)
    ax1.scatter(cosmo_significant, mean_real_vrad, label='Realistic', marker='o',color='C0')

    ax1.fill_between([ax1.get_xlim()[0],ax1.get_xlim()[1]], np.mean(mean_trad_vrad) - np.std(mean_trad_vrad),
                            np.mean(mean_trad_vrad) + np.std(mean_trad_vrad),color='C4', 
                            alpha=0.5,label='Traditional standard deviation')
    ax1.axhline(y=np.mean(mean_trad_vrad), color='C4', linestyle='--',label='Traditional average mean')

    ax1.set_xlabel('Cosmologies with significant differences in $v_r$')
    ax1.set_ylabel('Mean $v_r$ [km/s]')
    ax1.tick_params(axis='x', rotation=45)
  
    mean_real_vtan = df_results_significant.xs(('vrel_tan', 'Real'), level=['variable', 'filter'])['Mean']
    cosmo_significant = np.array(mean_real_vtan.index.get_level_values(0),dtype=str)
    ax2.scatter(cosmo_significant, mean_real_vtan, marker='o')

    ax2.fill_between([ax2.get_xlim()[0],ax2.get_xlim()[1]], np.mean(mean_trad_vtan) - np.std(mean_trad_vtan),
                                np.mean(mean_trad_vtan) + np.std(mean_trad_vtan), color='C4',
                                alpha=0.5)
    ax2.axhline(y=np.mean(mean_trad_vtan),color='C4', linestyle='--')

    ax2.set_xlabel('Cosmologies with significant differences in $v_t$')
    ax2.set_ylabel('Mean $v_t$ [km/s]')

    ax1.set_xticklabels([])
    #ax2.set_xticklabels([])

    def mean2diff1(x):
        return (x - np.mean(mean_trad_vrad))/np.mean(mean_trad_vrad) * 100
    
    def diff2mean1(x):
        return x/100 * np.mean(mean_trad_vrad)
    
    def mean2diff2(x):
        return (x - np.mean(mean_trad_vtan))/np.mean(mean_trad_vtan) * 100
    
    def diff2mean2(x):
        return x/100 * np.mean(mean_trad_vtan)

    secax1 = ax1.secondary_yaxis('right', functions=(mean2diff1,diff2mean1))
    secax1.set_ylabel('Mean difference ($\%$)')

    secax2 = ax2.secondary_yaxis('right', functions=(mean2diff2,diff2mean2))
    secax2.set_ylabel('Mean difference ($\%$)')

    fig.legend(loc="center left", bbox_to_anchor=(0.1, 0.5))
    plt.tight_layout()
    plt.savefig(plot_directory + '/mean_velocities.pdf')


def plot_scatter_matrix(importances_df, X, y, labels, top_n, title, plot_directory, filename):
    top_features = importances_df['Feature'].head(top_n).tolist()
    
    # Construir DataFrame para graficar
    scatter_df = X[top_features].copy()
    scatter_df['Class'] = y

    # Mapeo de colores y etiquetas
    if len(labels) == 3:
        palette = {0: 'C0', 1: 'C1', 2: 'C2'}
        legend_patches = [mpatches.Patch(color=palette[i], label=labels[i]) for i in range(3)]
    else:
        palette = {0: 'black', 1: 'gray'}
        legend_patches = [mpatches.Patch(color=palette[i], label=labels[i]) for i in range(2)]

    scatter_df['Color'] = scatter_df['Class'].map(palette)


    pairplot = sns.pairplot(
        data=scatter_df,
        vars=top_features,
        hue='Class',
        palette=palette,
        diag_kind='kde',
        corner=True,  
        plot_kws={'alpha': 0.8, 's': 40, 'edgecolor': 'w'},
    )

    pairplot.figure.suptitle(title, y=0.98)
    pairplot.figure.subplots_adjust(top=0.95)  # adjust top space for the title
    pairplot._legend.remove()
    pairplot.figure.legend(handles=legend_patches, loc='upper right')

    os.makedirs(plot_directory, exist_ok=True)
    file_path = os.path.join(plot_directory, f'scatter_matrix_{filename}.pdf')
    pairplot.savefig(file_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_feature_importance(df,title,plot_directory,filename):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_title(title)
    sns.barplot(x='Mean Importance', y='Feature', data=df, hue='Mean Importance', palette='viridis', legend=False, ax=ax)
    plt.tight_layout()
    plt.savefig(plot_directory + '/feature_importance_' + filename + '.pdf', dpi=300)


def main():
    #suffix = input('Enter suffix for results: ')
    suffix = 'final'

    # Create a directory to save the plots
    plot_directory = 'figures/' + suffix
    os.makedirs(plot_directory, exist_ok=True)

    # Font size
    plt.rcParams.update({
        'figure.titlesize': 18,     # Figure title size
        'axes.labelsize': 18,       # Axis labels size
        'xtick.labelsize': 14,      # X-axis tick label size
        'ytick.labelsize': 14,      # Y-axis tick label size
        'legend.fontsize': 14,      # Legend font size
        'lines.linewidth': 1.5,     # Line width
        'font.size': 18,            # Font size
    })


    df_results = pd.read_pickle('results/cosmo_results_' + suffix + '.pkl')
    df_dists = pd.read_pickle('results/dists_' + suffix + '.pkl')
    df_results_significant = pd.read_pickle('results/cosmo_results_significant_' + suffix + '.pkl')

    cosmo_names = np.array(df_results.index.get_level_values(0).unique())
    
    labels = ['Traditional','Realisitic']

    obs_data = read_obs_data('results/montecarlo_results.csv')
    for key in obs_data.keys():
        try:
            obs_data[key] = obs_data[key].value
        except:
            pass

    
    # Dists base cosmology
    plot_cdf_kinematics(df_dists,obs_data,labels,plot_directory)
    
    # Cosmology analysis
    plot_pvalues(df_results,cosmo_names,plot_directory)

    plot_cdf_comparison(df_dists,'c004','c130',obs_data,plot_directory)

    plot_num_pairs(df_results,cosmo_names,plot_directory)

    plot_means(df_results,df_results_significant,plot_directory)

    # Feature importance
    df_importance_vrel_rad = pd.read_csv('results/feature_importance_vrel_rad.csv')
    df_importance_vrel_tan = pd.read_csv('results/feature_importance_vrel_tan.csv')

    plot_feature_importance(df_importance_vrel_rad,r'Feauture importance for $v_r$',plot_directory,'vrel_rad')
    plot_feature_importance(df_importance_vrel_tan,r'Feature importance for $v_t$',plot_directory,'vrel_tan')
    

    # Scatter matrix
    cosmo_params_df = pd.read_csv('cosmo/filtered_cosmologies.csv')

    X = cosmo_params_df.drop(columns=['root','notes'])

    variables = ['vrel_tan','vrel_rad']

    var_pvalues = [df_results.xs((variable,'Real'), level=('variable','filter'))['pvalue'].values for variable in variables]

    y_vtan = (var_pvalues[1] < 0.05).astype(int)
    y_vrad = (var_pvalues[2] < 0.05).astype(int)

    plot_scatter_matrix(df_importance_vrel_rad,X,y_vrad,['Not significant','Significant'],
                       5,r'Scatter matrix of top features for $v_r$',plot_directory,'vrel_rad')
    plot_scatter_matrix(df_importance_vrel_tan,X,y_vtan,['Not significant','Significant'],
                       5,r'Scatter matrix for top features for $v_t$',plot_directory,'vrel_tan')
    


main()