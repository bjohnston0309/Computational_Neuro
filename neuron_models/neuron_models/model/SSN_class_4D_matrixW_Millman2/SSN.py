""" This script defines a class for simulating the SSN model for 4 populations of neuron types as described in Millman et al. """

## Importing necessary libraries
import numpy as np
import torch
import torch.nn.functional as F
import math
import matplotlib.pyplot as plt
import os 
import neuron_models.model.SSN_class_4D_scalarW_Millman1 as ssn_Millman
from neuron_models.utils.util_funs import dynm_fun
from neuron_models.model._my_dyn_models import _my_dyn_models


## Setting up environment to run
os.environ['KMP_DUPLICATE_LIB_OK']='True'
device = torch.device("cpu")


class SSN(_my_dyn_models):

    ## Initialising function for the class
    def __init__(self, params):
        super().__init__()

        # Neuron parameters
        self.N = [184, 40, 15, 15]
        self.dim = sum(self.N)
        self.eta = 0.001
        self.tau_PC = params['tau_PC']
        self.tau_PV = params['tau_PV']
        self.tau_SST = params['tau_SST']
        self.tau_VIP = params['tau_VIP']


        # Getting weight matrix
        self.W = ssn_Millman.weight_matrix()


        # Initialising the network
        self.net = ssn_Millman.init_net()


        # Making the input stimulus
        input_strength = params['input_strength']
        sigma_in = params['sigma_in']                 # standard deviation of input stimulus
        sigma = params['sigma']                       # standard deviation of neuron tuning 
        stim_orient = params['stim_orient']           # stimulus orientation
        spont_input = [2, 2, 2, 10]                   # spontaneous input to neuron populations
        external_input = ssn_Millman.get_input_matrix(self.net, sigma_in, stim_orient=stim_orient)
        effective_input = ssn_Millman.multiply_inputs(external_input, [input_strength, input_strength, 0, 0])
        effective_input = ssn_Millman.add_inputs(effective_input, spont_input)

        for i in range(len(effective_input)):

            effective_input[i] = torch.tensor(effective_input[i])

        self._input = torch.cat(tuple(effective_input))


        # Making connectivity matrix
        G = ssn_Millman.get_connectivity_matrix(self.net, sigma=sigma)
        
        for i in range(len(G)):
            for j in range(len(G[0])):
                G[i][j][:][:] = self.W[i, j, :, :] * torch.tensor(G[i][j][:][:])

        concat = lambda x: torch.cat(x, dim=x[0].dim() - 1)
        self.Gw = torch.cat(tuple(list(map(concat, G))))


        # System parameters
        self.k = 0.04                      # Supralinear gain
        self.n = 2                         # Supralinear activation exponent
        self.noise_type = 'additive'       # Noise type
        self.time = 10                     # Time to simulate the model


        # Initialising the circuit
        self.initialise_circuit()
        self.noise_matrices()

    

    ## Property for the input of the simulation
    @property
    def input(self):
        return self._input



    ## Setter for input of the simulation
    @input.setter
    def input(self, input):
        self._input = input
        self.initialise_circuit()

    

    ## Function to get instance variables
    def instance_variables(self):

        return (self.N, self.eta, self.tau_PC, self.tau_PV, self.tau_SST, self.tau_VIP)
    


    ## Function to initialise the circuit 
    def initialise_circuit(self):

        time = self.tau_PC / 0.02
        points = 50000

        _ = self.jacobian_calc(time=time, points=points)

        return
    


    ## Function to create Ly noise matrix 
    def make_Ly(self, t, x):

        return self.eta * torch.eye(self.dim)
    


    ## Function to create D noise matrix 
    def make_D(self):
        
        D = torch.zeros(self.dim)

        D[0:self.N[0]] = 1/self.tau_PC
        D[self.N[0] : self.N[0] + self.N[1]] = 1/self.tau_PV
        D[self.N[0] + self.N[1] : self.N[0] + self.N[1] + self.N[2]] = 1/self.tau_SST
        D[self.N[0] + self.N[1] + self.N[2] : self.N[0] + self.N[1] + self.N[2] + self.N[3]] = 1/self.tau_VIP

        return torch.diag(D)
    
    
    
    ## Function ro create the dynamical function for the system 
    @dynm_fun
    def _dynamical_function(self, t, x):

        x = x.squeeze(0)
        PC = x[0 : self.N[0]]
        PV = x[self.N[0] : self.N[0] + self.N[1]]
        SST = x[self.N[0] + self.N[1] : self.N[0] + self.N[1] + self.N[2]]
        VIP = x[self.N[0] + self.N[1] + self.N[2] : self.N[0] + self.N[1] + self.N[2] + self.N[3]]

        I = self.input + self.Gw @ x
        I_rectified = self.k * F.relu(I) ** self.n

        dPCdt = (1 / self.tau_PC) * (-PC + I_rectified[0 : self.N[0]])
        dPVdt = (1 / self.tau_PV) * (-PV + I_rectified[self.N[0] : self.N[0] + self.N[1]])
        dSSTdt = (1 / self.tau_SST) * (-SST + I_rectified[self.N[0] + self.N[1] : self.N[0] + self.N[1] + self.N[2]])
        dVIPdt = (1 / self.tau_VIP) * (-VIP + I_rectified[self.N[0] + self.N[1] + self.N[2] : self.N[0] + self.N[1] + self.N[2] + self.N[3]])
        
        return torch.cat((dPCdt, dPVdt, dSSTdt, dVIPdt))

    
if __name__ == '__main__':
    pass