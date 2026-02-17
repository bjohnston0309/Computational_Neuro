"""We define the class for simulating the Stabilized-supralinear-network (SSN) model."""
import numpy as np
import torch
import torch.nn.functional as F
import math
import neuron_models.model.SSN as ssn_paper
from neuron_models.utils.util_funs import dynm_fun
import matplotlib.pyplot as plt
from neuron_models.model._my_dyn_models import _my_dyn_models
import os

os.environ['KMP_DUPLICATE_LIB_OK']='True'

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device("cpu")


class SSN(_my_dyn_models):
    def __init__(self, params):
        super().__init__()
        """
        This function initializes the various parameters of the SSN model. See 
        supplementary material for details.
        """

        self.N = [184, 40, 15, 15]
        self.dim = sum(self.N)
        self.eta = 0.001
        self.tau1 = params['tau1']
        self.tau2 = params['tau2']
        self.tau3 = params['tau3']
        self.tau4 = params['tau4']

        self.W = ssn_paper.get_W()
        # self.W = 2 * np.ones((4, 4))
        # self.W = np.abs(np.random.randn(4, 4))

        self.net = ssn_paper.init_net()

        """Make the input stimulus"""
        i_strength = params['i_strength']
        sigma_in = params['sigma_in']
        sigma = params['sigma']
        stim_ori = params['stim_ori']
        spont_input = [2, 2, 2, 10]
        ext_input = ssn_paper.get_input_matrix(self.net, sigma_in, stim_ori=stim_ori)
        eff_input = ssn_paper.multiply_inputs(ext_input,[i_strength, i_strength, 0, 0])
        eff_input = ssn_paper.add_inputs(eff_input, spont_input)

        for i in range(len(eff_input)):
            eff_input[i] = torch.tensor(eff_input[i])
        self._input = torch.cat(tuple(eff_input))

        """Make connectivty matrix"""
        G = ssn_paper.get_connection_matrix(self.net, sigma=sigma)
        for i in range(len(G)):
            for j in range(len(G[0])):
                G[i][j] = self.W[i, j] * torch.tensor(G[i][j])

        # combine the entries in the list
        concat = lambda x: torch.cat(x, dim=x[0].dim() - 1)
        self.Gw = torch.cat(tuple(list(map(concat, G))))

        """Supralinear activation parameters"""
        self.k = 0.04
        self.n = 2

        """Type of noise"""
        self.noise_type = 'additive'

        """Time to simulate the model"""
        self.time = 10

        """Initialize the circuit"""
        self.initialise_circuit()
        self.noise_matrices()
    
    @property
    def input(self):
        return self._input

    @input.setter
    def input(self, input):
        self._input = input
        self.initialise_circuit()


    def instance_variables(self):
        return (self.N, self.eta, self.tau1, self.tau2, self.tau3, self.tau4)

    def initialise_circuit(self):
        """
        This function makes the input stimulus, the weight matrices and the jacobian
        corresponding to the system.
        :return: None
        """
        """Make the jacobian"""
        time = self.tau1 / 0.02
        points = 50000
        _ = self.jacobian_calc(time=time, points=points)
        return

    def make_Ly(self, t, x):
        """
        This function defines the most general form of the noise matrix.
        :param N: The number of units in the network.
        :param eta: The strength (coefficient) of the noise.
        :return: The N x N noise matrix.
        """
        return self.eta * torch.eye(self.dim)

    def make_D(self):
        """
        This function creates the D matrix for the noise.
        :return: The D matrix
        """
        D = torch.zeros(self.dim)
        D[0:self.N[0]] = 1/self.tau1
        D[self.N[0]:self.N[0]+self.N[1]] = 1/self.tau2
        D[self.N[0]+self.N[1]:self.N[0]+self.N[1]+self.N[2]] = 1/self.tau3
        D[self.N[0]+self.N[1]+self.N[2]:self.N[0]+self.N[1]+self.N[2]+self.N[3]] = 1/self.tau4
        return torch.diag(D)

    @dynm_fun
    def _dynamical_function(self, t, x):
        """
        This function defines the dynamics of the SSN model.
        :param x: The state of the network.
        :return: The derivative of the network at the current time-step.
        """
        x = x.squeeze(0) # Remove the extra dimension during sde simulation
        Pyr = x[0:self.N[0]]
        Pv = x[self.N[0]:self.N[0]+self.N[1]]
        Sst = x[self.N[0]+self.N[1]:self.N[0]+self.N[1]+self.N[2]]
        Vip = x[self.N[0]+self.N[1]+self.N[2]:self.N[0]+self.N[1]+self.N[2]+self.N[3]]

        # the total input
        I = self.input + self.Gw @ x
        I_rectified = self.k * F.relu(I) ** self.n

        # the dynamical system
        dPyrdt = (1 / self.tau1) * (-Pyr + I_rectified[0:self.N[0]])
        dPvdt = (1 / self.tau2) * (-Pv + I_rectified[self.N[0]:self.N[0]+self.N[1]])
        dSstdt = (1 / self.tau3) * (-Sst + I_rectified[self.N[0]+self.N[1]:self.N[0]+self.N[1]+self.N[2]])
        dVipdt = (1 / self.tau4) * (-Vip + I_rectified[self.N[0]+self.N[1]+self.N[2]:self.N[0]+self.N[1]+self.N[2]+self.N[3]])
        return torch.cat((dPyrdt, dPvdt, dSstdt, dVipdt))


if __name__ == '__main__':
    pass