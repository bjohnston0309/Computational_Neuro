"""" This script defines a class simunlating a Sr=tabilized- supralinear network (SSN) model for three neuron types (SST, PV, VIP) """

import torch
import torch.nn.functional as F
from ._my_dyn_models import _my_dyn_models
from neuron_models.utils.util_funs import dynm_fun


class SSN_3D(_my_dyn_models):

    ## Initialising function for class
    def __init__(self,  N=20, length=9, c=50, eta=0.01, method="euler", run_jacobian=True):

        super(SSN_3D, self).__init__()

        # Neuron parameters
        self._N = N                        # Number of units in the network 
        self.dim = 3 * self._N             # Dimension of the network 
        self._eta = eta                    # Strength of the noise 
        self._tau_SST = 0.006              # SST neuron time constant (inhibitory)
        self._tau_PV = 0.004               # PV neuron time constant (inhibitory)
        self._tau_PC = 24.3e-3             # VIP neuron time constant (excitatory)
        self._delta_x = 3.0                # Separation between units
        self._sigma_EE = 4                 # E-E spatial extent of connections
        self._sigma_IE = 8                 # I-E spatial extent of connections
        self._k = 0.01                     # Supralinear gain to prevent overflow
        self._n = 2.2                      # Exponent for supralinear activation

        # Weight parameters
        self._J_SS = 0.5                   # I-I
        self._J_SP = 0.5                   # I-I
        self._J_SPy = 2.25                 # I-E
        self._J_PS = 0.5                   # I-I
        self._J_PP = 0.5                   # I-I
        self._J_PPy = 2.25                 # I-E
        self._J_PyS = 0.9                  # E-I
        self._J_PyP = 0.9                  # E-I
        self._J_PyPy = 2.0                  # E-E

        # Input parameters
        self.sigma_RF = None               # Spread of the edges of the input 
        self._l = length                   # Length of input 
        self._c = c                        # Contrast of stimulus 
        self.input = None                  # Input stimulus 
        self._noise_type = "additive"      # Noise type

        # Weight matrices
        self.W_SS = None
        self.W_SP = None
        self.W_SPy = None
        self.W_PS = None
        self.W_PP = None
        self.W_PPy = None
        self.W_PyS = None
        self.W_PyP = None
        self.W_PyPy = None

        # Initialising the circuit 
        self.method= method
        self.run_jacobian = run_jacobian
        self.initialise_circuit(method=method, run_jacobian=run_jacobian)
        self.noise_matrices()


    ## Function to get instance variables for the network
    def instance_variables(self):

        return (self._N, self._eta, self._tau_SST, self._tau_PV, self._tau_PC, self._delta_x, self._sigma_EE, self._sigma_IE,
                self._J_SS, self._J_SP, self._J_SPy, self._J_PS, self._J_PP, self._J_PPy, self._J_PyS, self._J_PyP, self._J_PyPy,
                self._c, self._l, self._k, self._n)
    

    ## Function to calculate the dimension of the network
    def calculate_dim(self):

        return self._N * 3
    

    ## Function for the weight matrix calculation
    @staticmethod
    def weight_matrix(N, J, delta_x, sigma):

        x = delta_x * torch.linspace(1, N, N) - (N + 1) / 2
        x = torch.reshape(x, (N,1))
        W = J * SSN_3D.gaussian(x, x.T, sigma)

        return W
    

    ## Function to make input
    def input_stimulus(self):

        N = self._N
        delta_x = self._delta_x
        sigma = self.sigma_RF
        l = self._l
        c = self._c
        x = (torch.linspace(1, N, N) - (N + 1) / 2) * delta_x

        input = (c * (1 / (1 + torch.exp(-(x + l/2) / sigma))) * (1 - 1 / (1 + torch.exp(-(x - l/2) / sigma))))

        return input
    

    ## Function for Gaussian calculation
    @staticmethod
    def gaussian(x, y, sigma):

        d = torch.abs(x - y)

        return torch.exp(-torch.pow(d / sigma, 2) / 2)
    

    ## Function to check whether eigenvalues of a matrix have a real part ie stable dynamical system 
    @staticmethod
    def check_eig(mat):

        return torch.all(torch.real(torch.linalg.eigvals(mat)) < 0)
    

    ## Function to intialise circuit by creating input stimulus, weight matrices and Jacobian
    def initialise_circuit(self, method="euler", run_jacobian=True):

        # Spread of input
        self.sigma_RF = 0.125 * self._delta_x

        # Making input
        self.input = self.input_stimulus()

        # Making the weight matrices
        self.W_SS = self._J_SS * torch.eye(self._N)
        self.W_SP = self._J_SP * torch.eye(self._N)
        self.W_SPy = self.weight_matrix(self._N, self._J_SPy, self._delta_x, self._sigma_IE)
        self.W_PS = self._J_PS * torch.eye(self._N)
        self.W_PP = self._J_PP * torch.eye(self._N)
        self.W_PPy = self.weight_matrix(self._N, self._J_PPy, self._delta_x, self._sigma_IE)
        self.W_PyS = self._J_PyS * torch.eye(self._N)
        self.W_PyP = self._J_PyP * torch.eye(self._N)
        self.W_PyPy = self.weight_matrix(self._N, self._J_PyPy, self._delta_x, self._sigma_EE)


        # Making the Jacobian
        if run_jacobian:

            tau_min = min(self._tau_PV, self._tau_SST, self._tau_PC)
            tau_max = max(self._tau_PV, self._tau_SST, self._tau_PC)
            time = tau_max * 200
            dt = 0.05 * tau_min
            points = int(time / dt)
            _ = self.jacobian_calc(time=time, points=points, method=method)

        return
        

    ## Function for most general form of noise matrix
    def make_Ly(self, t, x):

        return self._eta * torch.eye(self.dim)
    

    ## Function to make D matrix for the noise
    def make_D(self):

        D = torch.zeros(self.dim)
        D[0 : self._N] = 1/self._tau_SST
        D[self._N : 2 * self._N] = 1/self._tau_PV
        D[2 * self._N :] = 1/self._tau_PC

        return torch.diag(D)
    

    ## Function to create the dynamical function
    @dynm_fun
    def _dynamical_function(self, t, x):
        
        x = x.squeeze(0)
        SST = x[0 : self._N]
        PV = x[self._N : 2 * self._N]
        PC = x[2 * self._N : 3 * self._N]

        SST_in = self.input - torch.matmul(self.W_SS, SST) - torch.matmul(self.W_SP, PV) - torch.matmul(self.W_SPy, PC)
        PV_in = self.input - torch.matmul(self.W_PP, PV) - torch.matmul(self.W_PS, SST) - torch.matmul(self.W_PPy, PC)
        PC_in = self.input + torch.matmul(self.W_PyPy, PC) - torch.matmul(self.W_PyS, SST) - torch.matmul(self.W_PyP, PV)

        SST_ss = self._k * (F.relu(SST_in) ** self._n)
        PV_ss = self._k * (F.relu(PV_in) ** self._n)
        PC_ss = self._k * (F.relu(PC_in) ** self._n)

        dSSTdt = (1/self._tau_SST) * (-SST + SST_ss)
        dPVdt = (1/self._tau_PV) * (-PV + PV_ss)
        dPCdt = (1/self._tau_PC) * (-PC + PC_ss)

        return torch.cat((dSSTdt, dPVdt, dPCdt))
    

    if __name__ == "__main__":
        pass
