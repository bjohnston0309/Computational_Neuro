""" This script defines a class for simulating the SSN model for 4 populations of neuron types as described in Millman et al. """

## Importing necessary libraries 
import numpy as np
import torch 
import torch.nn.functional as F
import math 
import matplotlib.pyplot as plt
import os
from neuron_models.utils.util_funs import dynm_fun
from neuron_models.model._my_dyn_models import _my_dyn_models
import pandas as pd


## Setting up environment to run
os.environ['KMP_DUPLICATE_LIB_OK']='True'
device = torch.device("cpu")


class SSN_4D_scalarW(_my_dyn_models):


    ## Initialising function for the class 
    def __init__(self, params):
        super().__init__()

        """
        This function allows the class to initialise the attributes of the class.

        """


        # Neuron parameters
        self.N = [params['N_PC'], params['N_PV'], params['N_SST'], params['N_VIP']]
        self.dim = sum(self.N)
        self.eta = 0.001
        self.tau_PC = params['tau_PC']
        self.tau_PV = params['tau_PV']
        self.tau_SST = params['tau_SST']
        self.tau_VIP = params['tau_VIP']


        # System parameters
        self.k = 0.04                      # Supralinear gain
        self.n = 2                         # Supralinear activation exponent
        self.noise_type = 'additive'       # Noise type 
        self.time = params['time']         # Time to simulate the model 


        # Getting weight matrix 
        self.W = weight_matrix()


        # Initialising network
        self.net = init_net()


        # Making the input stimulus
        input_strength = params['input_strength']
        sigma_in = params['sigma_in']
        sigma = params['sigma']
        stim_orient = params['stim_orient']
        contrast = params['contrast']
        spont_input = [2, 2, 2, 10]

        external_input = get_input_matrix(self.net, sigma_in, contrast, stim_orient=stim_orient)
        effective_input = multiply_inputs(external_input, [input_strength, input_strength, 0, 0])
        effective_input = add_inputs(effective_input, spont_input)

        self._input = torch.cat(tuple(effective_input))


        # Making connectivity matrix
        G = get_connectivity_matrix(self.net) # a list

        for i in range(len(self.net)):

            for j in range(len(self.net)):

                G[i][j] = self.W[i][j] * G[i][j]

        concat = lambda x: torch.cat(x, dim=x[0].dim() - 1)
        self.Gw = torch.cat(tuple(list(map(concat, G))))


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



    ## Function to initialise the circuit
    def initialise_circuit(self, method="euler"):

        """
        This function initialises the circuit by performing the calculation to generate
        the Jacobian of the system.

        """


        # Defining time and number of points of Jacobian calculation
        tau_min = min(self.tau_PC, self.tau_PV, self.tau_SST, self.tau_VIP)
        tau_max = max(self.tau_PC, self.tau_PV, self.tau_SST, self.tau_VIP)
        time = tau_max * 1000 
        dt = 0.01 * tau_min
        points = int(time / dt)


        # Calling the function to calculate the Jacobian
        _ = self.jacobian_calc(time=time, points=points, method=method)


        return



    ## Function to get the instance variables
    def instance_variables(self):

        """
        This function returns the key variables needed for the simulation.

        """


        return (tuple(self.N), self.eta, self.tau_PC, self.tau_PV, self.tau_SST, self.tau_VIP, self.noise_type)
    


    ## Function to create Ly noise matrix 
    def make_Ly(self, t, x):

        """
        This function creates the Ly noise matrix for the calculation. It is a diaganal
        matrix. 

        The matrix has dimensions of the total number of neurons in the system. 

        """


        return self.eta * torch.eye(self.dim)


    
    ## Function to create D noise matrix
    def make_D(self):

        """
        This function creates the D noise matrix for the calculation. It is a matrix
        with the values of 1 / time constat for each of the neuron populations.

        The matrix has dimensions of the total number of neurons in the system. 

        """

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



## Function to initialise the network and the and locations of the neurons
def init_net(biased_overrep=4, biased_direction=0):

    """
    This function initialises the network and the various locations of the 
    neurons based on 180 degrees of orientation (direction).

    biased_overrep: number of extra PC neurons not defined in the function with 
                    peak direction of 0 degrees to capture the slight bias of PC 
                    neurons.
    
    net_orient: this defines the degree of orientation (direction) of the network.
      
    The number of neurons in each population can be adjusted as required using 
    the following:
    
    N_PC = number of PC neurons

    N_PV = number of PV neurons

    N_SST = number of SST neurons

    N_VIP = number of VIP neurons 
    
    """

    net = []

    # Defining the network degree (direction) of orientation
    net_orient = 180

    # Defining number of neurons to be arranged in the circuit 
    N_PC = 180
    N_PV = 40 
    N_SST = 15
    N_VIP = 15 

    # Getting layers for the different neurons
    layer_PC = torch.arange(0, net_orient, net_orient/N_PC)
    layer_PC = torch.cat((layer_PC, biased_direction*torch.ones((biased_overrep,))))

    layer_PV = torch.arange(0, net_orient, net_orient/N_PV)
    layer_PV[:] = 0.0

    layer_SST = torch.arange(0, net_orient, net_orient/N_SST)
    layer_SST[:] = 0.0

    layer_VIP = torch.arange(0, net_orient, net_orient/N_VIP)
    layer_VIP[:] = 0.0

    # Settting up the layers 
    net.append(layer_PC)
    net.append(layer_PV)
    net.append(layer_SST)
    net.append(layer_VIP)

    return net



## Function to get the weight matrix needed for the simulation
def weight_matrix(pv_frac=0.5, vip_scale=1.0, pv_sst_sum = 2.5):

    """
    This function defines the weight matrix for the scalar weight parameters
    that will be used to produce the connectivity matrix.

    The weight parameters can easily be changed as required for your specific 
    calculations.
    """

    W = torch.zeros((4,4))  # PC, PC, SST, VIP

    W[0,0] = 1.0                           # PC-PC
    W[0,1] = -pv_sst_sum*pv_frac           # PC-PV
    W[0,2] = -pv_sst_sum*(1.0 - pv_frac)   # PC-SST  
    W[0,3] = -0.0                          # PC-VIP

    W[1,0] = 4.0                           # PV-PC
    W[1,1] = -0.5                          # PV-PV
    W[1,2] = -0.3                          # PV-SST
    W[1,3] = 0.0                           # PV-VIP
   
    W[2,0] = 6.0                           # SST-PC
    W[2,1] = 0.0                           # SST-PV
    W[2,2] = 0.0                           # SST-SST
    W[2,3] = -0.22*vip_scale               # SST-VIP

    W[3,0] = 3.0                           # VIP-PC
    W[3,1] = -0.0                          # VIP-PV
    W[3,2] = -1.0                          # VIP-SST
    W[3,3] = 0.0                           # VIP-VIP

    W *= 0.037

    return W



## Function to create the connectivity matrix for neuronal connections 
def get_connectivity_matrix(net, orient_max=180.0, sigma_PC=30.0, sigma_PV=100.0, 
                            sigma_SST=100., sigma_VIP=30.):
    
    """
    This function creates the connectivity matrix that defines the connections between each of
    the different neurons in each popoulation. Connections between neurons have Gaussian tuning
    that depends on the difference between the orientation of the pre- and post-synaptic neurons.

    This network is wrapped in such a way that a ring structure is imposed, i.e. for PC neurons
    neuron 1 is equivalent to the max number of PC neurons.

    orient_max = maximum orientation of neurons, which is defined by net_orient in init_net()

    sigma_PC = standard deviation of Gaussian tuning for PC neuron connections

    sigma_PV = standard deviation of Gaussian tuning for PV neuron connections

    sigma_SST = standard deviation of Gaussian tuning for SST neuron connections

    sigma_VIP = standard deviation of Gaussian tuning for VIP neuron connections
    """
    

    # Finding median orientation in order to calculate orientation differences between neurons
    orient_med = orient_max / 2.0


    # Calculating orientation difference between PC neuron in position 0 and other PC neurons
    orient_diff_for_norm = torch.arange(180)
    orient_diff_for_norm = torch.where(orient_diff_for_norm > orient_med, orient_max - orient_diff_for_norm, orient_diff_for_norm)
    normed_sum = ((torch.exp(-0.5 * (orient_diff_for_norm**2) / 30.0**2) / 30.0) * 30.0).sum()


    # Initialising the full connectivity matrix 
    connectivity_matrix = []

    
    # This runs through each of the 4 neuron populations for post-synaptic neuronal connections
    for i in range(len(net)):

        # Initialising the individual connectivity matrices between individual neuron populations 
        connection_to_post = []


        # This runs through each of the 4 neuron populations for pre-synaptic neuronal connections
        for j in range(len(net)):
            
            # Meshing grids to get orientation differences between all populations i and j
            mesh1, mesh2 = torch.meshgrid(net[i], net[j], indexing="ij")
            orient_diff = torch.abs(mesh1 - mesh2)
            orient_diff = torch.where(orient_diff > orient_med, orient_max - orient_diff, orient_diff)


            # This is for PC neurons with a Gaussian connectivity
            if i==0 or j==0:    
            
                pre_to_post = torch.exp(-0.5 * ((orient_diff)**2) / (sigma_PC**2)) / sigma_PC * 30.0


            # This is for PV neurons with a Gaussian connectivity 
            if i==1 or j==1:

                pre_to_post = torch.exp(-0.5 * ((orient_diff)**2) / (sigma_PV**2)) / sigma_PV * 30.0


            # This is for SST neurons with a Gaussian connectivity 
            if i==2 or j==2:

                pre_to_post = torch.exp(-0.5 * ((orient_diff)**2) / (sigma_SST**2)) / sigma_SST * 30.0


            # This is for VIP neurons with a Gaussian connectivity 
            if i==3 or j==3:

                pre_to_post = torch.exp(-0.5 * ((orient_diff)**2) / (sigma_VIP**2)) / sigma_VIP * 30.0


            # Ensuring total input to each neuron is conserved 
            pre_to_post *= normed_sum / (pre_to_post.sum(axis=1, keepdims=True))


            connection_to_post.append(pre_to_post)

        
        connectivity_matrix.append(connection_to_post)


    return connectivity_matrix



## Function to create the input matrix for the external stimulus
def get_input_matrix(net, sigma_in, contrast, stim_orient=0.0, orient_max=180.0, sigma_bias=90.0):

    """
    This function creates the external input matrix that defines the external input to
    each of the 4 neuron populations. The input here has Gaussian tuning with standard 
    deviation of 30 degrees and a mean corresponding to the neuron's position on the
    ring. 

    PC neurons receieve an excitatory input. PV neurons receieve input that is not 
    tuned. SST and VIP neurons do not receieve input (as seen by weights of 0.0). 
    
    This function is however set up in a way to be able to change the weights to in 
    fact give SST and VIP neurons input just by changing the weights. 

    sigma_in = standard deviation of the input stimulus 

    stim_orient = orientation of the stimulus 

    orient_max = maximum orientation of neurons, which is defined by net_orient in init_net()

    sigma_bias = standard deviation of the thalamic bias 

    """


    # Finding median orientation in order to calculate orientation differences between neurons
    orient_med = orient_max / 2.0


    # Getting the weights for the inputs
    weight_PC = 1.0
    weight_PV = 0.5
    weight_SST = 0.0
    weight_VIP = 0.0


    # Absolute value of the stimulus orientation
    stim_orient = torch.abs(torch.tensor(stim_orient))


    # Calculating orientation difference between PC neuron in position 0 and other PC neurons
    orient_diff_for_sum = torch.arange(180)
    orient_diff_for_sum = torch.where(orient_diff_for_sum > orient_med, orient_max - orient_diff_for_sum, orient_diff_for_sum)
    default_sum = ((torch.exp(-0.5 * (orient_diff_for_sum**2) / 30.0**2) / 30.0) * 30.0).sum()
    sigma_sum = ((torch.exp(-0.5 * (orient_diff_for_sum**2) / sigma_in**2) / sigma_in) * 30.0).sum()


    # Setting up the thalamic bias
    thalamic_bias = torch.exp(-0.5 * (torch.remainder(stim_orient, int(orient_max))**2) / sigma_bias**2)
    thalamic_bias /= torch.mean(torch.exp(-0.5 * ((torch.arange(0, 180, 180/6))**2) / sigma_bias**2))

    
    # Setting up external input matrix 
    external_input = []


    # Producing external input for each neuron population
    for i in range(len(net)):

        orient_diff = torch.abs(stim_orient - net[i])
        orient_diff = torch.where(orient_diff > orient_med, orient_max - orient_diff, orient_diff)

        # Input for PC neurons
        if i == 0:

            PC_input = torch.exp(-0.5 * orient_diff**2 / sigma_in**2) / sigma_in * 30.0
            PC_input *= default_sum / sigma_sum
            PC_input *= weight_PC
            PC_input *= thalamic_bias

            external_input.append(PC_input)

        
        # Input for PV neurons
        if i == 1:

            orients = torch.arange(0, 180, 180 / len(net[i]))

            orient_diff = torch.abs(stim_orient - orients)
            orient_diff = torch.where(orient_diff > orient_med, orient_max - orient_diff, orient_diff)

            PV_input = torch.exp(-0.5 * orient_diff**2 / sigma_in**2) / sigma_in * 30.0
            PV_input *= default_sum / sigma_sum
            PV_input = torch.ones((len(orients),))*PV_input.mean()
            PV_input *= weight_PV
            PV_input *= thalamic_bias

            external_input.append(PV_input)


        # Input for SST neurons
        if i == 2:

            SST_input = torch.exp(-0.5 * orient_diff**2 / sigma_in**2) / sigma_in * 30.0
            SST_input *= default_sum / sigma_sum
            SST_input *= weight_SST
            SST_input *= thalamic_bias

            external_input.append(SST_input)


        # Input for VIP neurons
        if i == 3:

            VIP_input = torch.exp(-0.5 * orient_diff**2 / sigma_in**2) / sigma_in * 30.0
            VIP_input *= default_sum / sigma_sum
            VIP_input *= weight_VIP
            VIP_input *= thalamic_bias

            external_input.append(VIP_input)


    # Multiplying external input by the input contrast 
    external_input = [i * contrast for i in external_input]


    return external_input



## Function to multiply the external input to each neuron type by the input strength
def multiply_inputs(inputs, neuron_type_factor):

    """
    This function multiplies the external input to each neuron type by the input 
    strength to each different neuron type. 

    inputs = the external input matrix 

    neuron_type_factor = an array [w, x, y, z] corresponding to input strengths of 
                         each neuron type 

    """


    # Initialising the matrix for the multiplied inputs 
    product_inputs = []


    # Multiplying each external input by the input strength and appending it to matrix
    for i in range(len(neuron_type_factor)):

        product_inputs.append(inputs[i] * neuron_type_factor[i])

    
    return product_inputs



## Function to add the spontaneous input to the effective input of each neuron type
def add_inputs(inputs, neuron_type_spont_input):

    """
    This function adds the spontaneous input to the multiplied inputs for each neuron 
    type. 

    inputs = effective input from the function multiply_inputs()

    neuron_type_spont_input = an array [w, x, y, z] corresponding to the spontaneous
                              input to each neuron type

    """


    # Initialising the matrix for the summed inputs
    sum_inputs = []


    # Adding the spontaneous input to each neuron type
    for i in range(len(neuron_type_spont_input)):

        sum_inputs.append(inputs[i] + neuron_type_spont_input[i])

    
    return sum_inputs




if __name__ == '__main__':
    pass