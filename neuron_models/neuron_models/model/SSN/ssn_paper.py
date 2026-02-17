#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct 25 16:27:05 2019

@author: dan
"""
import os
import numpy as np
import matplotlib.pyplot as plt

def white_board():
    
    savepath = '/Users/danielm/Desktop/SSN/'
    save_format = 'svg'
    
    run_main_condition(savepath,save_format='png')
    
    W = get_W()
    net = init_net()

def run_main_condition(savepath,save_format='svg'):
    
    W = get_W()
    
    net = init_net()
    stim_oris = [0,30,60,90,-60,-30]

    Max_input = 80.0
    steps_per_input_strength = 10
    N_input_steps = int(steps_per_input_strength*Max_input)
    input_strengths = np.linspace(0., Max_input,N_input_steps+1)
    
    rates,currents = single_run(net,
                            W,
                            input_strengths,
                            stimulus_oris=stim_oris)
    return rates,currents

def init_net(biased_overrep=4,
             biased_direction=0):
    
    cell_types = ['Pyr','PV','Sst','Vip']
    num_cells = [180,40,15,15]
    
    net = []
    for i_celltype,celltype in enumerate(cell_types):
        layer = np.arange(0,180,180/num_cells[i_celltype]).astype(float)
        if celltype=='Pyr' and biased_overrep>0.0:
            layer = np.append(layer,biased_direction*np.ones((biased_overrep,)))
        if celltype=='Sst':
            layer[:] = 0.0
        if celltype=='Vip':
            layer[:] = 0.0
        if celltype=='PV':
            layer[:] = 0.0

            
        net.append(layer)
        
    return net

def get_W(pv_frac=0.5,
          vip_scale=1.0,
          pv_sst_sum=2.5):
    
    W = np.zeros((4, 4)) # pyramidal, pv, som, vip
    W[0, 0] = 1.0 # 1.0
    
    W[0, 2] = -pv_sst_sum*(1.0-pv_frac) # pyr-som 
    W[0, 1] = -pv_sst_sum*pv_frac # pyr-pv (post-pre) 
    
    W[1, 0] = 4.0 # pv-pyr
    W[2, 0] = 6.0# som-pyr 
    W[3, 0] = 3.0# vip-pyr
    
    W[1, 1] = -0.5 # pv-pv 
    W[1, 2] = -0.3 # pv-som 
    
    W[3, 2] = -1.0 # vip-som
    W[2, 3] = -0.22*vip_scale # som-vip
    
    W[3, 1] = -0.0 # vip-pv
    W[0, 3] = -0.0 # pyr-vip
    
    W *= 0.037
    
    return W

def single_run(net,
               W,
               input_strengths,
               stimulus_oris=[0,45,90],
               sigma = 30.,
               sigma_in = 30,
               n_power = 2.,
               k = 0.04,
               spont_input=[2,2,2,10]
               ):
    
    G = get_connection_matrix(net,sigma=sigma)
    
    rates = []
    currents = []
    for i_stim,stim_ori in enumerate(stimulus_oris):
        ext_input = get_input_matrix(net,sigma_in,stim_ori=stim_ori)
        
        rates_over_inputs = []
        currents_over_inputs = []
        for i_input, input_strength in enumerate(input_strengths):
            print('input: ' + str(input_strength))
            
            # calculate total input to all of the neurons
            eff_input = multiply_inputs(ext_input,[input_strength,input_strength,0,0])
            eff_input = add_inputs(eff_input,spont_input)

            # solve for steady state
            if i_input>0: 
                r = euler_flexible_size(W, 
                                        G,
                                        eff_input, 
                                        init_rates=rates_over_inputs[-1],
                                        gain=k, 
                                        power=n_power, 
                                        tstop=10000)
            else:
                r = euler_flexible_size(W, 
                                        G,
                                        eff_input, 
                                        gain=k, 
                                        power=n_power, 
                                        tstop=10000)  
        
            c = build_current_list(W,G,r,eff_input)
                
            rates_over_inputs.append(r)
            currents_over_inputs.append(c)
    
        rates.append(rates_over_inputs)
        currents.append(currents_over_inputs)
    
    return rates, currents

def evolve_rates(r,
                 total_input,
                 dt=.1,
                 gain=.04,
                 power=2.,
                 tol=0.00001
                 ):
    
    #r_update = (dt/tau) * (r_stat - r)
    dt_over_tau = [dt/20.,dt/10.,dt/20.,dt/20.]
    
    r_stat = inputs_to_rates(total_input,gain=gain,power=power)
    minus_r = multiply_inputs(r,[-1,-1,-1,-1])
    delta_r = add_inputs(r_stat,minus_r)
    r_update = multiply_inputs(delta_r,dt_over_tau)
    
    return add_inputs(r,r_update), has_reached_tol(r_update,tol=tol)

def evolve_currents(W,G,r,external_input):

    total_input = []
    for i_post,inputs_to_post in enumerate(external_input):
        for i_pre,pre_rates in enumerate(r):
            if W[i_post,i_pre] != 0.0:
                conn_input = W[i_post,i_pre]*np.matmul(G[i_post][i_pre],pre_rates)
                inputs_to_post = inputs_to_post + conn_input
        total_input.append(inputs_to_post)
    
    return total_input

def euler_flexible_size(W,
                        G,
                        ext_input, 
                        init_rates = None,
                        gain=.04, 
                        power=2., 
                        tstop=500, 
                        dt=.1, 
                        tol=0.00001,
                        warn_converge=True):
    
    T = int(tstop/dt)
    
    if init_rates is None:
        r = inputs_to_rates(ext_input,gain=gain,power=power)
    else:
        r = init_rates

    for i in range(T):
        
        total_input = evolve_currents(W,G,r,ext_input)
            
        r, reached_tol = evolve_rates(r,total_input)
        
        if reached_tol:
            break
        
    if warn_converge and i==(T-1):
        print('Did not reach steady state!')
        
    return r 

def build_current_list(W,G,r,external_input):

    c = []
    for i_post,ext_input in enumerate(external_input):
        currents_to_post = []
        currents_to_post.append(ext_input)
        for i_pre,pre_rates in enumerate(r):
            if W[i_post,i_pre] != 0.0:
                currents_to_post.append(W[i_post,i_pre]*np.matmul(G[i_post][i_pre],pre_rates))
            else:
                currents_to_post.append(np.zeros((len(ext_input),)))
        c.append(currents_to_post)

    return c

def multiply_inputs(inputs,factors_by_celltype):
    
    product_inputs = []
    for i_celltype, mult_factor in enumerate(factors_by_celltype):
        product_inputs.append(inputs[i_celltype] * mult_factor)
        
    return product_inputs

def add_inputs(inputs,inputs_to_celltype):

    summed_inputs = []
    for i_celltype, input_to_add in enumerate(inputs_to_celltype):
        summed_inputs.append(inputs[i_celltype] + input_to_add)
        
    return summed_inputs

def inputs_to_rates(inputs,gain=.04,power=2.):
    
    rates = []
    for i_celltype,cell_inputs in enumerate(inputs):
        rates.append(phi(cell_inputs, gain, power))
        
    return rates

def has_reached_tol(updates,tol=0.00001):
    for i_celltype,rate_updates in enumerate(updates):
        if np.any(np.abs(rate_updates)>tol):
            return False
    return True
    
def get_input_matrix(net,sigma_in,stim_ori=0.0,ori_max=180.0,bias_sigma=90.0):
    
    ori_med = ori_max/2.0
    
    layer_weight = [1.0,0.5,0.0,0.0]
    
    stim_ori = np.abs(stim_ori)
    
    ori_diff = np.arange(180).astype(float)
    ori_diff = np.where(ori_diff>ori_med,ori_max-ori_diff,ori_diff)
    sum_at_default = (np.exp(-.5 * (ori_diff**2) / 30.0**2) / 30. * 30.).sum()
    sum_at_sigma = (np.exp(-.5 * (ori_diff**2) / sigma_in**2) / sigma_in * 30.).sum()
    
    thalamic_bias = np.exp(-.5 * (np.mod(stim_ori,int(ori_max))**2) /bias_sigma**2)
    thalamic_bias /= np.mean(np.exp(-.5 * ((np.arange(0,180,180/6).astype(float))**2)/bias_sigma**2))
    
    ext_input = []
    for i_celltype, cell_peak_oris in enumerate(net):        
            
        ori_diff = np.abs(stim_ori - cell_peak_oris)
        ori_diff = np.where(ori_diff>ori_med,ori_max-ori_diff,ori_diff)
        layer_input = np.exp(-.5 * (ori_diff**2) / sigma_in**2) / sigma_in * 30.
        
        layer_input *= sum_at_default / sum_at_sigma
        
        if i_celltype==1:
            #calculate magnitude of thalamic inputs as if PV tuning is broad.
            cell_peak_oris = np.arange(0,180,180/len(cell_peak_oris)).astype(float)
            
            ori_diff = np.abs(stim_ori - cell_peak_oris)
            ori_diff = np.where(ori_diff>ori_med,ori_max-ori_diff,ori_diff)
            layer_input = np.exp(-.5 * (ori_diff**2) / sigma_in**2) / sigma_in * 30.
        
            layer_input *= sum_at_default / sum_at_sigma
            
            layer_input = np.ones((len(cell_peak_oris),))*layer_input.mean()
    
        layer_input *= layer_weight[i_celltype]
        layer_input *= thalamic_bias

        ext_input.append(layer_input)
    
    return ext_input

def get_connection_matrix(net,ori_max=180.0,sigma=30.,sigma_broad=100.,sigma_vip=30.):

    ori_med = ori_max / 2.0
    
    ori_diff = np.arange(180).astype(float)
    ori_diff = np.where(ori_diff>ori_med,ori_max-ori_diff,ori_diff)
    normed_sum = (np.exp(-.5 * (ori_diff**2) / 30.0**2) / 30. * 30.).sum()
    
    conn_mat = []
    for i_post,post_oris in enumerate(net):
        conn_to_post = []
        for i_pre,pre_oris in enumerate(net):
            
            #shortest distance between pre and post ori preferences
            ori_mesh1, ori_mesh2 = np.meshgrid(pre_oris,post_oris)
            ori_diff = np.abs(ori_mesh1 - ori_mesh2)
            ori_diff = np.where(ori_diff>ori_med,ori_max-ori_diff,ori_diff)
            
            pre_to_post = np.exp(-.5 * ((ori_diff)**2) / (sigma**2)) / sigma * 30.

            if i_post==1 or i_pre==1:
                pre_to_post = np.exp(-.5 * ((ori_diff)**2) / (sigma_broad**2)) / sigma_broad * 30.

            if i_post==2 or i_pre==2:
                pre_to_post = np.exp(-.5 * ((ori_diff)**2) / (sigma_broad**2)) / sigma_broad * 30.
                
            if i_post==3 or i_pre==3:
                pre_to_post = np.exp(-.5 * ((ori_diff)**2) / (sigma_vip**2)) / sigma_vip * 30.
                
            #conserve total input to each neuron
            pre_to_post *= normed_sum / (pre_to_post.sum(axis=1,keepdims=True))

            conn_to_post.append(pre_to_post)
        conn_mat.append(conn_to_post)    
        
    return conn_mat
           
def phi(x, gain=1., power=2.):
    x[x < 0.] = 0.
    return gain * (x**power)

def extract_currents(currents,which_neuron=0,num_presyn=5):
    
    num_input_steps = len(currents)
    
    Pyr_currents = np.zeros((num_input_steps,num_presyn))
    PV_currents = np.zeros((num_input_steps,num_presyn))
    Sst_currents = np.zeros((num_input_steps,num_presyn))
    Vip_currents = np.zeros((num_input_steps,num_presyn))
    for i_input,currents_at_input in enumerate(currents):
        for i_pre in range(num_presyn):
            Pyr_currents[i_input,i_pre] = currents_at_input[0][i_pre][which_neuron]
            PV_currents[i_input,i_pre] = currents_at_input[1][i_pre][which_neuron]
            Sst_currents[i_input,i_pre] = currents_at_input[2][i_pre][which_neuron]
            Vip_currents[i_input,i_pre] = currents_at_input[3][i_pre][which_neuron]
        
    return Pyr_currents, PV_currents, Sst_currents, Vip_currents

def extract_population_currents(currents,num_presyn=5):
    
    num_input_steps = len(currents)
    
    Pyr_currents = np.zeros((num_input_steps,num_presyn))
    PV_currents = np.zeros((num_input_steps,num_presyn))
    Sst_currents = np.zeros((num_input_steps,num_presyn))
    Vip_currents = np.zeros((num_input_steps,num_presyn))
    for i_input,currents_at_input in enumerate(currents):
        for i_pre in range(num_presyn):
            Pyr_currents[i_input,i_pre] = currents_at_input[0][i_pre].mean()
            PV_currents[i_input,i_pre] = currents_at_input[1][i_pre].mean()
            Sst_currents[i_input,i_pre] = currents_at_input[2][i_pre].mean()
            Vip_currents[i_input,i_pre] = currents_at_input[3][i_pre].mean()
        
    return Pyr_currents, PV_currents, Sst_currents, Vip_currents

def extract_rates(rates):
    
    num_input_steps = len(rates)
    
    Pyr_rates = np.zeros((num_input_steps,))
    PV_rates = np.zeros((num_input_steps,))
    Sst_rates = np.zeros((num_input_steps,))
    Vip_rates = np.zeros((num_input_steps,))
    for i_input,rates_at_input in enumerate(rates):
        Pyr_rates[i_input] = rates_at_input[0][0]
        PV_rates[i_input] = rates_at_input[1][0]
        Sst_rates[i_input] = rates_at_input[2][0]
        Vip_rates[i_input] = rates_at_input[3][0]
        
    return Pyr_rates, PV_rates, Sst_rates, Vip_rates

def extract_population_rates(rates):
    
    num_input_steps = len(rates)
    
    Pyr_rates = np.zeros((num_input_steps,))
    PV_rates = np.zeros((num_input_steps,))
    Sst_rates = np.zeros((num_input_steps,))
    Vip_rates = np.zeros((num_input_steps,))
    for i_input,rates_at_input in enumerate(rates):
        Pyr_rates[i_input] = rates_at_input[0].mean()
        PV_rates[i_input] = rates_at_input[1].mean()
        Sst_rates[i_input] = rates_at_input[2].mean()
        Vip_rates[i_input] = rates_at_input[3].mean()
        
    return Pyr_rates, PV_rates, Sst_rates, Vip_rates

    
if __name__ == '__main__':
    white_board()