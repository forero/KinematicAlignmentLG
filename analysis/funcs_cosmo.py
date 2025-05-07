
import h5py 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt  
import astropy.units as u
from astropy.constants import G
import astropy.cosmology.units as cu
from astropy.cosmology import w0waCDM
import abacusnbody.metadata
from scipy import stats
import re
import os

G = G.to(u.km**2 * u.Mpc / (u.Msun * u.s**2))
plt.style.use('seaborn-v0_8-deep')


## ----------------------------------------------------------- Read data --------------------------------------------------------------------- ##

def read_files(directory_path):
    cosmo_names = []
    cosmo_tags = []
    
    file_names = [f for f in os.listdir(directory_path)
                  if os.path.isfile(os.path.join(directory_path, f)) and f.endswith('.hdf5')]
    
    for filename in file_names:
        match = re.search(r'pairs_(.+?)_z', filename)
        if match:
            full_name = match.group(1)
            cosmo_names.append(full_name)

            c_match = re.search(r'(c\d+)', full_name)
            if c_match:
                cosmo_tags.append(c_match.group(1))

    return file_names, cosmo_names, cosmo_tags


def create_cosmo(cosmo_names):
    '''Create astropy cosmology objects from the names'''
    cosmo_objects = []
    for name in cosmo_names:
        meta = abacusnbody.metadata.get_meta(name)
        cosmo = w0waCDM(H0=meta['H0'], Om0=meta['Omega_M'], Ode0=meta['Omega_DE'], Ob0=meta['omega_b'],
                w0=meta['w0'], wa=meta['wa'],Neff=meta['N_ur']+meta['N_ncdm'],Tcmb0=2.7255)
        cosmo_objects.append(cosmo)
    return cosmo_objects


def read_sim_data(file):
    '''Read the simulation data from the hdf5 file'''
    path = os.path.join('data', file)
    data = {}
    with h5py.File(path, 'r') as f:
        for k in f.keys():
            data[k] = f[k][...]
    return data


def read_obs_data(file):
    '''Read the observational data from the csv file'''
    obs_data = pd.read_csv(file)
    mu_obs = np.array(obs_data['mu'])
    v_cm_obs = np.array(obs_data['v_cm'])
    v_rad_obs = np.array(obs_data['v_rad'])
    v_tan_obs = np.array(obs_data['v_tan'])
    mass_LG_obs = np.array(obs_data['M_LG'])

    # Convert to physical units
    v_cm_obs = v_cm_obs * (u.km / u.s)
    v_rad_obs = v_rad_obs * (u.km / u.s)
    v_tan_obs = v_tan_obs * (u.km / u.s)
    mass_LG_obs = mass_LG_obs * u.Msun

    return {'mu':mu_obs, 'v_cm':v_cm_obs, 'v_rad':v_rad_obs, 'v_tan':v_tan_obs, 'mass_LG':mass_LG_obs}


def exchange_pairs_by_velocity(data):
    '''Change B to A for the pairs in which vmax_b is greater than vmax_a'''
    
    vmax_a = data['vmax_A']
    vmax_b = data['vmax_B']

    mask = vmax_a > vmax_b

    mask = ~mask
    
    data['vel_A'][mask], data['vel_B'][mask] = data['vel_B'][mask], data['vel_A'][mask]
    data['pos_A'][mask], data['pos_B'][mask] = data['pos_B'][mask], data['pos_A'][mask]
    data['vmax_A'][mask], data['vmax_B'][mask] = data['vmax_B'][mask], data['vmax_A'][mask]
    data['mass_A'][mask], data['mass_B'][mask] = data['mass_B'][mask], data['mass_A'][mask]
    data['halo_A_id'][mask], data['halo_B_id'][mask] = data['halo_B_id'][mask], data['halo_A_id'][mask]

    return data


def exchange_pairs_by_mass(data):
    '''Change B to A for the pairs in which mass_b is greater than mass_a'''
    
    mass_a = data['mass_A']
    mass_b = data['mass_B']

    mask = mass_a > mass_b

    mask = ~mask
    
    data['vel_A'][mask], data['vel_B'][mask] = data['vel_B'][mask], data['vel_A'][mask]
    data['pos_A'][mask], data['pos_B'][mask] = data['pos_B'][mask], data['pos_A'][mask]
    data['vmax_A'][mask], data['vmax_B'][mask] = data['vmax_B'][mask], data['vmax_A'][mask]
    data['mass_A'][mask], data['mass_B'][mask] = data['mass_B'][mask], data['mass_A'][mask]
    data['halo_A_id'][mask], data['halo_B_id'][mask] = data['halo_B_id'][mask], data['halo_A_id'][mask]

    return data

    
def apply_units(data,cosmo_model):
    '''Convert units'''
    
    H = cosmo_model.H(0.1)
    omega_m = cosmo_model.Om(0.1)

    data['vel_A'] = data['vel_A'] * u.km / u.s
    data['vel_B'] = data['vel_B'] * u.km / u.s

    data['pos_A'] = data['pos_A'] * (u.Mpc/cu.littleh)
    data['pos_B'] = data['pos_B'] * (u.Mpc/cu.littleh)
    data['pos_A'] = data['pos_A'].to(u.Mpc,cu.with_H0(H))
    data['pos_B'] = data['pos_B'].to(u.Mpc,cu.with_H0(H))

    data['vmax_A'] = data['vmax_A'] * u.km / u.s
    data['vmax_B'] = data['vmax_B'] * u.km / u.s

    # Mass units
    rho_c = 3 * H**2 / (8 * np.pi * G)
    rho_m = omega_m * rho_c

    L = (2 * u.Gpc/cu.littleh).to(u.Mpc,cu.with_H0(H))
    V = L**3
    N = 6912**3

    m_p = (rho_m * (V / N)).to(u.Msun)

    data['mass_A'] = data['mass_A'] * m_p
    data['mass_B'] = data['mass_B'] * m_p

    return data


## -------------------------------------------------- Compute distributions ------------------------------------------------------------------ ##
def get_vcm(data):
    '''Compute the center of mass velocity'''
    m_a = data['mass_A'].copy()
    m_b = data['mass_B'].copy()
    v_a = data['vel_A'].copy()
    v_b = data['vel_B'].copy()
    v_cm = (m_a[:, None]*v_a + m_b[:, None]*v_b)/(m_a[:, None]+m_b[:, None])

    return v_cm


def get_mu(v_cm,p_rel):
    '''Compute the cosine of the angle between the relative velocity and the center of mass velocity'''
    dot_products = np.einsum('ij,ij->i',v_cm,p_rel)
    mu = dot_products / (np.linalg.norm(v_cm,axis=1) * np.linalg.norm(p_rel,axis=1))
    
    return mu


def v_rad_tan(v_rel,r,correct_HubbleFlow = False,H=None):
    '''Decompose the relative velocity into radial and tangential components'''
    r_mag = np.linalg.norm(r,axis=1)[:,np.newaxis]
    r_hat = r/r_mag
    v_rel_rad_comp = np.einsum('ij,ij->i',v_rel,r_hat)[...,np.newaxis]
    if correct_HubbleFlow == True:
        v_rel_rad_comp = v_rel_rad_comp + H * r_mag

    v_rel_tan = v_rel - v_rel_rad_comp * r_hat
    v_rel_tan_comp = np.linalg.norm(v_rel_tan,axis=1)

    return v_rel_rad_comp.flatten(), v_rel_tan_comp.flatten()


## -------------------------------------------------------- Filter data ---------------------------------------------------------------------- ##
def filter_mass_pairs(data):
    '''Filter pairs with mass in [0.5 5] e12 Msun'''
    maskA = (data['mass_A'] > 0.5e12 * u.Msun) & (data['mass_A'] < 5e12 * u.Msun)
    maskB = (data['mass_B'] > 0.5e12 * u.Msun) & (data['mass_B'] < 5e12 * u.Msun)

    mask = maskA & maskB

    for key in data.keys():
        data[key] = data[key][mask]

    return data


def find_neg_pairs(v_rel_rad_comp,v_rad_max):
    ''' Find pairs with radial relative velocity < v_rad_max [km/s]'''

    mask = (v_rel_rad_comp < v_rad_max).flatten()

    return mask


def find_close_pairs(r,H,option = 'less'):
    ''' Find pairs with 0.5 Mpc/h < r < Mpc/h or r < 1 Mpc/h'''
    r_mag = np.linalg.norm(r,axis=1)

    if option == 'less':
        r_max = 1 * u.Mpc/cu.littleh
        r_max = r_max.to(u.Mpc,cu.with_H0(H))
        mask = r_mag < r_max
    elif option == 'within':
        r_max = 1 * u.Mpc/cu.littleh
        r_max = r_max.to(u.Mpc,cu.with_H0(H))

        r_min = 0.5 * u.Mpc/cu.littleh
        r_min = r_min.to(u.Mpc,cu.with_H0(H))

        mask = (r_mag > r_min) & (r_mag < r_max)

    return mask


def find_fast_pairs(v_cm,v_cm_obs,option='greater'):
    ''' Find pairs with v_cm > v_cm_obs'''
    if option == 'greater':
        mask = v_cm > v_cm_obs[0]
    elif option == 'within':
        mask = (v_cm > v_cm_obs[0] - v_cm_obs[1]) & (v_cm < v_cm_obs[0] + v_cm_obs[1])

    return mask


def find_aligned_pairs(mu,mu_obs,option):
    ''' Find pairs with mu < mu_obs or (mu > mu_obs - sigma_mu and mu < mu_obs + sigma_mu)'''
    if option == 'less':
        mask = mu < mu_obs[0]
    elif option == 'within':
        mask = (mu > (mu_obs[0] - mu_obs[1])) & (mu < (mu_obs[0] + mu_obs[1]))

    return mask


## -------------------------------------------------- Other calculations --------------------------------------------------------------------- ##
def shift_positions(data,cosmo,z=0.1):
    '''Shift positions to the present time and return the relative position'''
    
    pos_a = data['pos_A']
    pos_b = data['pos_B']
    v_a = data['vel_A']
    v_b = data['vel_B']

    t = cosmo.lookback_time(z)

    va = v_a.to(u.Mpc/u.Gyr)
    vb = v_b.to(u.Mpc/u.Gyr)

    pos_a_shifted = pos_a + va * t
    pos_b_shifted = pos_b + vb * t

    p_rel_shifted = pos_a_shifted - pos_b_shifted

    return p_rel_shifted


def cumulative_distribution(dist):
    '''Calculate the cumulative distribution'''
    
    data_sorted = np.sort(dist)
    cdf = np.arange(1, len(data_sorted) + 1) / len(data_sorted)
    
    return data_sorted, cdf


def ks_pvalue_statisitc(dist1,dist2):
    '''Perform the Kolmogorov-Smirnov test between two distributions and return the p-value'''
    result = stats.ks_2samp(dist1, dist2)
    p_value = result.pvalue
    statistic = result.statistic
    return p_value, statistic


def choose_conditions(list,conditions):
    ''''Choose the elementes of the list present in the array conditions'''
    chosen_elements = []
    for i in range(len(list)+1):
        if i in conditions:
            chosen_elements.append(list[i])
    return chosen_elements