#!/usr/bin/env python3
# -*- coding: utf-8 -*-


""" This script contains functions needed for the SSN model described in Millman et al. """

## Importing necessary libraries
import os
import numpy as np 
import matplotlib.pyplot as plt
import torch



def white_board():
    
    savepath = '/Users/danielm/Desktop/SSN/'
    save_format = 'svg'
    
    run_main_condition(savepath,save_format='png')
    
    W = weight_matrix()
    net = init_net()



## Function to run main condition
def run_main_condition(savepath, save_format='svg'):
    
    W = weight_matrix()
    
    net = init_net()
    stim_orients = [0, 30, 60, 90, -60, -30]

    Max_input = 80.0
    steps_per_input_strength = 10
    N_input_steps = int(steps_per_input_strength * Max_input)
    input_strengths = np.linspace(0.0, Max_input, N_input_steps + 1)
    
    rates,currents = single_run(net,
                            W,
                            input_strengths,
                            stimulus_orients=stim_orients)
    
    return rates,currents



## Function to initialise network
def init_net(biased_overrep=4, biased_direction=0):

    cell_types = ['PC', 'PV', 'SST', 'VIP']
    num_cells = [180, 40, 15, 15]

    net = []

    for i_celltype, celltype in enumerate(cell_types):

        layer = np.arange(0, 180, 180/num_cells[i_celltype]).astype(float)

        if celltype == 'PC' and biased_overrep > 0.0:
            layer = np.append(layer, biased_direction*np.ones((biased_overrep,)))
        if celltype == 'SST':
            layer[:] = 0.0
        if celltype == 'VIP':
            layer[:] = 0.0
        if celltype == 'PV':
            layer[:] = 0.0

        net.append(layer)

    return net



## Function to get the weight matrix needed for the simulation
def weight_matrix(pv_frac=0.5, vip_scale=1.0, pv_sst_sum = 2.5):

    N_PC = 184
    N_PV = 40
    N_SST = 15
    N_VIP = 15


    sigma_gaussian = 30

    x_PC = (torch.linspace(1, N_PC, N_PC) - (N_PC + 1) / 2)
    x_PC = (torch.reshape(x_PC, (N_PC,1)))

    x_PV = (torch.linspace(1, N_PV, N_PV) - (N_PV + 1) / 2)
    x_PV = (torch.reshape(x_PV, (N_PV,1)))

    x_SST = (torch.linspace(1, N_SST, N_SST) - (N_SST + 1) / 2)
    x_SST = (torch.reshape(x_SST, (N_SST,1)))

    x_VIP = (torch.linspace(1, N_VIP, N_VIP) - (N_VIP + 1) / 2)
    x_VIP = (torch.reshape(x_VIP, (N_VIP,1)))


    J_PcPc = 1.0                           # PC-PC
    J_PcPv = -pv_sst_sum*pv_frac           # PC-PV
    J_PcSst = -pv_sst_sum*(1.0 - pv_frac)  # PC-SST  
    J_PcVip = -0.0                         # PC-VIP

    J_PvPc = 4.0                           # PV-PC
    J_PvPv = -0.5                          # PV-PV
    J_PvSst = -0.3                         # PV-SST
    J_PvVip = 0.0                          # PV-VIP
   
    J_SstPc = 6.0                          # SST-PC
    J_SstPv = 0.0                          # SST-PV
    J_SstSst = 0.0                         # SST-SST
    J_SstVip = -0.22*vip_scale             # SST-VIP

    J_VipPc = 3.0                          # VIP-PC
    J_VipPv = -0.0                         # VIP-PV
    J_VipSst = -1.0                        # VIP-SST
    J_VipVip = 0.0                         # VIP-VIP


    W_PcPc = np.zeros((4,4))
    W_PcPv = np.zeros((4,4))
    W_PcSst = np.zeros((4,4))
    W_PcVip = np.zeros((4,4))

    W_PvPc = np.zeros((4,4))
    W_PvPv = np.zeros((4,4))
    W_PvSst = np.zeros((4,4))
    W_PvVip = np.zeros((4,4))

    W_SstPc = np.zeros((4,4))
    W_SstPv = np.zeros((4,4))
    W_SstSst = np.zeros((4,4))
    W_SstVip = np.zeros((4,4))
    
    W_VipPc = np.zeros((4,4))
    W_VipPv = np.zeros((4,4))
    W_VipSst = np.zeros((4,4))
    W_VipVip = np.zeros((4,4))


    W_PcPc = J_PcPc * gaussian(x_PC, x_PC.T, sigma_gaussian) 
    W_PcPv = J_PcPv * gaussian(x_PC, x_PV.T, sigma_gaussian) 
    W_PcSst = J_PcSst * gaussian(x_PC, x_SST.T, sigma_gaussian) 
    W_PcVip = J_PcVip * gaussian(x_PC, x_VIP.T, sigma_gaussian) 

    W_PvPc = J_PvPc * gaussian(x_PV, x_PC.T, sigma_gaussian) 
    W_PvPv = J_PvPv * gaussian(x_PV, x_PV.T, sigma_gaussian) 
    W_PvSst = J_PvSst * gaussian(x_PV, x_SST.T, sigma_gaussian)
    W_PvVip = J_PvVip * gaussian(x_PV, x_VIP.T, sigma_gaussian) 

    W_SstPc = J_SstPc * gaussian(x_SST, x_PC.T, sigma_gaussian) 
    W_SstPv = J_SstPv * gaussian(x_SST, x_PV.T, sigma_gaussian)
    W_SstSst = J_SstSst * gaussian(x_SST, x_SST.T, sigma_gaussian) 
    W_SstVip = J_SstVip * gaussian(x_SST, x_VIP.T, sigma_gaussian) 
    
    W_VipPc = J_VipPc * gaussian(x_VIP, x_PC.T, sigma_gaussian) 
    W_VipPv = J_VipPv * gaussian(x_VIP, x_PV.T, sigma_gaussian) 
    W_VipSst = J_VipSst * gaussian(x_VIP, x_SST.T, sigma_gaussian) 
    W_VipVip = J_VipVip * gaussian(x_VIP, x_VIP.T, sigma_gaussian) 


    W_PcPc *= 0.037
    W_PcPv *= 0.037
    W_PcSst *= 0.037
    W_PcVip *= 0.037

    W_PvPc *= 0.037
    W_PvPv *= 0.037
    W_PvSst *= 0.037
    W_PvVip *= 0.037

    W_SstPc *= 0.037
    W_SstPv *= 0.037
    W_SstSst *= 0.037
    W_SstVip *= 0.037
    
    W_VipPc *= 0.037
    W_VipPv *= 0.037
    W_VipSst *= 0.037
    W_VipVip *= 0.037

    return W_PcPc, W_PcPv, W_PcSst, W_PcVip, W_PvPc, W_PvPv, W_PvSst, W_PvVip, W_SstPc, W_SstPv, W_SstSst, W_SstVip, W_VipPc, W_VipPv, W_VipSst, W_VipVip 




## Function to produce single run of simulation
def single_run(net, W, input_strengths, stimulus_orients=[0, 45, 90], 
               sigma=30.0, sigma_in=30, 
               n_power=2.0, k=0.04, 
               spont_input=[2 ,2, 2, 10]):
    
    G = get_connectivity_matrix(net, sigma=sigma)

    rates = []
    currents = []

    for i_stim, stim_orient in enumerate(stimulus_orients):

        external_input = get_input_matrix(net, sigma_in, stim_orient=stim_orient)

        rates_over_inputs = []
        currents_over_inputs = []

        for i_input, input_strength in enumerate(input_strengths):
            print('input: ' + str(input_strength))
            
            effective_input = multiply_inputs(external_input, [input_strength, input_strength, 0, 0])
            effective_input = add_inputs(effective_input, spont_input)

            if i_input > 0: 
                r = euler_flexible_size(W, G, effective_input, initial_rates=rates_over_inputs[-1], 
                                        gain=k, power=n_power, tstop=10000)
                
            else:
                r = euler_flexible_size(W, G, effective_input, 
                                        gain=k, power=n_power, tstop=10000)
                
            c = build_current_list(W, G, r, effective_input)
                
            rates_over_inputs.append(r)
            currents_over_inputs.append(c)
    
        rates.append(rates_over_inputs)
        currents.append(currents_over_inputs)
    
    return rates, currents



## Function to evolve rates 
def evolve_rates(r, total_input, dt=0.1, 
                 gain=0.04, power=2.0, tol=0.00001):
    
    dt_over_tau = [dt/20.0, dt/10.0, dt/20.0, dt/20.0]
    
    r_stat = inputs_to_rates(total_input, gain=gain, power=power)
    minus_r = multiply_inputs(r,[-1, -1, -1, -1])
    delta_r = add_inputs(r_stat, minus_r)
    r_update = multiply_inputs(delta_r, dt_over_tau)
    
    return add_inputs(r,r_update), has_reached_tol(r_update,tol=tol)


## Function to evolve currents
def evolve_currents(W, G, r, external_input1):

    total_input = []

    for i_post, inputs_to_post in enumerate(external_input1):

        for i_pre, pre_rates in enumerate(r):

            if torch.any(W[i_post][i_pre]) != 0.0:

                conn_input = W[i_post][i_pre] * np.matmul(G[i_post][i_pre], pre_rates)
                inputs_to_post = inputs_to_post + conn_input

        total_input.append(inputs_to_post)
    
    return total_input



## Function euler calculation
def euler_flexible_size(W, G, external_input, initial_rates=None, 
                        gain=0.04, power=2.0, tstop=500, dt=0.1, tol=0.00001, warn_converge=True):
    
    T = int(tstop/dt)
    
    if initial_rates is None:
        r = inputs_to_rates(external_input, gain=gain, power=power)
    else:
        r = initial_rates

    for i in range(T):
        
        total_input = evolve_currents(W,G,r,external_input)

        r, reached_tol = evolve_rates(r, total_input)
        
        if reached_tol:
            break
        
    if warn_converge and i==(T-1):
        print('Did not reach steady state!')
        
    return r



## Function for building current lists
def build_current_list(W, G, r, external_input1):

    c = []

    for i_post, external_input in enumerate(external_input1):

        currents_to_post = []
        currents_to_post.append(external_input)

        for i_pre, pre_rates in enumerate(r):

            if W[i_post, i_pre] != 0.0:
                currents_to_post.append(W[i_post, i_pre] * np.matmul(G[i_post][i_pre],pre_rates))
            else:
                currents_to_post.append(np.zeros((len(external_input),)))

        c.append(currents_to_post)

    return c



## Function to multiply the inputs to create an effective input
def multiply_inputs(inputs, factors_by_celltype):

    product_inputs = []

    for i_celltype, mult_factor in enumerate(factors_by_celltype):

        product_inputs.append(inputs[i_celltype] * mult_factor)
        
    return product_inputs


## Funciton to sum inputs in effective input 
def add_inputs(inputs,inputs_to_celltype):

    summed_inputs = []

    for i_celltype, input_to_add in enumerate(inputs_to_celltype):

        summed_inputs.append(inputs[i_celltype] + input_to_add)
        
    return summed_inputs



## Function to convert input to firing rates
def inputs_to_rates(inputs, gain=0.04, power=2.0):
    
    rates = []

    for i_celltype, cell_inputs in enumerate(inputs):
        rates.append(phi(cell_inputs, gain, power))
        
    return rates


## Function to check for the tolerance 
def has_reached_tol(updates, tol=0.00001):

    for i_celltype,rate_updates in enumerate(updates):

        if np.any(np.abs(rate_updates)>tol):

            return False
         
    return True



## Function to get input matrix
def get_input_matrix(net, sigma_in, stim_orient=0.0, orient_max=180.0, bias_sigma=90.0):

    orient_med = orient_max / 2.0

    layer_weight = [1.0, 0.5, 0.0, 0.0]

    stim_orient = np.abs(stim_orient)

    orient_diff = np.arange(180).astype(float)
    orient_diff = np.where(orient_diff > orient_med, orient_max - orient_diff, orient_diff)
    sum_at_default = (np.exp(-0.5 * (orient_diff**2) / 30.0**2) / 30.0 * 30.0).sum()
    sum_at_sigma = (np.exp(-0.5 * (orient_diff**2) / sigma_in**2) / sigma_in * 30.0).sum()

    thalamic_bias = np.exp(-0.5 * (np.mod(stim_orient, int(orient_max))**2) / bias_sigma**2)
    thalamic_bias /= np.mean(np.exp(-0.5 * ((np.arange(0,180,180/6).astype(float))**2)/bias_sigma**2))

    external_input = []

    for i_celltype, cell_peak_oris in enumerate(net):

        orient_diff = np.abs(stim_orient - cell_peak_oris)
        orient_diff = np.where(orient_diff > orient_med, orient_max-orient_diff, orient_diff)
        layer_input = np.exp(-0.5 * (orient_diff**2) / sigma_in**2) / sigma_in * 30.0

        layer_input *= sum_at_default / sum_at_sigma

        if i_celltype == 1:

            cell_peak_oris = np.arange(0, 180, 180 / len(cell_peak_oris)).astype(float)

            orient_diff = np.abs(stim_orient - cell_peak_oris)
            orient_diff = np.where(orient_diff > orient_med, orient_max - orient_diff, orient_diff)
            layer_input = np.exp(-0.5 * (orient_diff**2) / sigma_in**2) / sigma_in * 30.0
        
            layer_input *= sum_at_default / sum_at_sigma
            
            layer_input = np.ones((len(cell_peak_oris),))*layer_input.mean()

        layer_input *= layer_weight[i_celltype]
        layer_input *= thalamic_bias

        external_input.append(layer_input)

    return external_input



## Function to create connectivity matrix
def get_connectivity_matrix(net, orient_max=180.0, sigma=30.0, sigma_broad=100.0, sigma_vip=30.0):

    orient_med = orient_max / 2.0

    orient_diff = np.arange(180).astype(float)
    orient_diff = np.where(orient_diff > orient_med, orient_max - orient_diff, orient_diff)
    normed_sum = (np.exp(-0.5 * (orient_diff**2) / 30.0**2) / 30.0 * 30.0).sum()

    connectivity_matrix = []

    for i_post, post_orients in enumerate(net):

        connectivity_to_post = []

        for i_pre, pre_orients in enumerate(net):

            orient_mesh1, orient_mesh2 = np.meshgrid(pre_orients, post_orients)
            orient_diff = np.abs(orient_mesh1 - orient_mesh2)
            orient_diff = np.where(orient_diff > orient_med, orient_max - orient_diff, orient_diff)
            
            pre_to_post = np.exp(-0.5 * ((orient_diff)**2) / (sigma**2)) / sigma * 30.0

            if i_post==1 or i_pre==1:
                pre_to_post = np.exp(-0.5 * ((orient_diff)**2) / (sigma_broad**2)) / sigma_broad * 30.0

            if i_post==2 or i_pre==2:
                pre_to_post = np.exp(-0.5 * ((orient_diff)**2) / (sigma_broad**2)) / sigma_broad * 30.0
                
            if i_post==3 or i_pre==3:
                pre_to_post = np.exp(-0.5 * ((orient_diff)**2) / (sigma_vip**2)) / sigma_vip * 30.0
                
            #conserve total input to each neuron
            pre_to_post *= normed_sum / (pre_to_post.sum(axis=1, keepdims=True))

            connectivity_to_post.append(pre_to_post)
        connectivity_matrix.append(connectivity_to_post)    
        
    return connectivity_matrix



## Function to produce phi
def phi(x, gain=1., power=2.):
    x[x < 0.] = 0.
    return gain * (x**power)



## Function to extract currents
def extract_currents(currents, which_neuron=0, num_presyn=5):
    
    num_input_steps = len(currents)
    
    PC_currents = np.zeros((num_input_steps,num_presyn))
    PV_currents = np.zeros((num_input_steps,num_presyn))
    SST_currents = np.zeros((num_input_steps,num_presyn))
    VIP_currents = np.zeros((num_input_steps,num_presyn))
    for i_input,currents_at_input in enumerate(currents):
        for i_pre in range(num_presyn):
            PC_currents[i_input,i_pre] = currents_at_input[0][i_pre][which_neuron]
            PV_currents[i_input,i_pre] = currents_at_input[1][i_pre][which_neuron]
            SST_currents[i_input,i_pre] = currents_at_input[2][i_pre][which_neuron]
            VIP_currents[i_input,i_pre] = currents_at_input[3][i_pre][which_neuron]
        
    return PC_currents, PV_currents, SST_currents, VIP_currents



## Function to extract population currents
def extract_population_currents(currents,num_presyn=5):
    
    num_input_steps = len(currents)
    
    PC_currents = np.zeros((num_input_steps,num_presyn))
    PV_currents = np.zeros((num_input_steps,num_presyn))
    SST_currents = np.zeros((num_input_steps,num_presyn))
    VIP_currents = np.zeros((num_input_steps,num_presyn))


    for i_input,currents_at_input in enumerate(currents):

        for i_pre in range(num_presyn):
            
            PC_currents[i_input,i_pre] = currents_at_input[0][i_pre].mean()
            PV_currents[i_input,i_pre] = currents_at_input[1][i_pre].mean()
            SST_currents[i_input,i_pre] = currents_at_input[2][i_pre].mean()
            VIP_currents[i_input,i_pre] = currents_at_input[3][i_pre].mean()
        
    return PC_currents, PV_currents, SST_currents, VIP_currents



## Function to extract rates
def extract_rates(rates):
    
    num_input_steps = len(rates)
    
    PC_rates = np.zeros((num_input_steps,))
    PV_rates = np.zeros((num_input_steps,))
    SST_rates = np.zeros((num_input_steps,))
    VIP_rates = np.zeros((num_input_steps,))

    for i_input,rates_at_input in enumerate(rates):
        PC_rates[i_input] = rates_at_input[0][0]
        PV_rates[i_input] = rates_at_input[1][0]
        SST_rates[i_input] = rates_at_input[2][0]
        VIP_rates[i_input] = rates_at_input[3][0]
        
    return PC_rates, PV_rates, SST_rates, VIP_rates



## Function to extract population rates
def extract_population_rates(rates):
    
    num_input_steps = len(rates)
    
    PC_rates = np.zeros((num_input_steps,))
    PV_rates = np.zeros((num_input_steps,))
    SST_rates = np.zeros((num_input_steps,))
    VIP_rates = np.zeros((num_input_steps,))

    for i_input,rates_at_input in enumerate(rates):
        PC_rates[i_input] = rates_at_input[0].mean()
        PV_rates[i_input] = rates_at_input[1].mean()
        SST_rates[i_input] = rates_at_input[2].mean()
        VIP_rates[i_input] = rates_at_input[3].mean()
        
    return PC_rates, PV_rates, SST_rates, VIP_rates


## Function for Gaussian calculation
@staticmethod
def gaussian(x, y, sigma):

    d = torch.abs(x - y)

    return torch.exp(-torch.pow(d / sigma, 2) / 2)

    
if __name__ == '__main__':
    white_board()

