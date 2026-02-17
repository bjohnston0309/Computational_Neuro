"""" This script defines a class simunlating a Stabilized- supralinear network (SSN) model for three neuron types (SST, PV, VIP) """

import torch
import torch.nn.functional as F
from ._my_dyn_models import _my_dyn_models
from neuron_models.utils.util_funs import dynm_fun


class SSN_3D_scalarW(_my_dyn_models):

    ## Initialising function for class
    def __init__(self,  N_PC=4000, N_PV=500, N_SST=500, length=9, c=50, eta=0.01, method="euler", run_jacobian=True):

        super(SSN_3D_scalarW, self).__init__()

        # Neuron parameters
        self._N_PC = N_PC                                     # Number of PC cells 
        self._N_PV = N_PV                                     # Number of PV cells
        self._N_SST = N_SST                                   # Number of SST cells 
        self.dim = self._N_PC + self._N_PV + self._N_SST      # Dimension of the network 
        self._eta = eta                                       # Strength of the noise 
        self._tau_SST = 5.4e-4                                # SST neuron time constant (inhibitory)
        self._tau_PV = 5.4e-4                                 # PV neuron time constant (inhibitory)
        self._tau_PC = 5.4e-4                                 # VIP neuron time constant (excitatory)
        self._delta_x = 3.0                                   # Separation between units
        self._sigma_EE = 4                                    # E-E spatial extent of connections
        self._sigma_IE = 8                                    # I-E spatial extent of connections
        self._k = 0.01                                        # Supralinear gain to prevent overflow
        self._n = 2.2                                         # Exponent for supralinear activation
        self._g = 4                                           # Amplification of inhibitory connecitons

        # Weight parameters
        self._J_SS = 4 * 0.48e-6           # I-I
        self._J_SP = 4 * 0.48e-6           # I-I
        self._J_SPy = 0.48e-6              # I-E
        self._J_PS = 4 * 0.48e-6           # I-I
        self._J_PP = 4 * 0.48e-6           # I-I
        self._J_PPy = 0.48e-6              # I-E
        self._J_PyS = 4 * 0.48e-6          # E-I
        self._J_PyP = 4 * 0.48e-6          # E-I
        self._J_PyPy = 0.48e-6             # E-E

        # Probabilities of connecitons
        self._pSS = 0.0
        self._pSP = 0.0
        self._pSPy = 0.1
        self._pPS = 0.1
        self._pPP = 0.1
        self._pPPy = 0.05
        self._pPyS = 0.1
        self._pPyP = 0.15
        self._pPyPy = 0.07

        # Input parameters
        self.sigma_RF = None               # Spread of the edges of the input 
        self._l = length                   # Length of input 
        self._c = c                        # Contrast of stimulus 
        self.input_PC = None               # Input stimulus for PC
        self.input_PV = None               # Input stimulus for PV
        self.input_SST = None              # Input stimulus for SST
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

        return (self._N_PC, self._N_PV, self._N_SST, self._eta, self._tau_SST, self._tau_PV, self._tau_PC, self._delta_x, self._sigma_EE, self._sigma_IE,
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
        W = J * SSN_3D_scalarW.gaussian(x, x.T, sigma)

        return W
    

    ## Function to make input
    def input_stimulus(self, N):

        N = N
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
        self.input_PC = self.input_stimulus(N=self._N_PC)
        self.input_PV = self.input_stimulus(N=self._N_PV)
        self.input_SST = self.input_stimulus(N=self._N_SST)

        # Making the weight matrices
        self.W_SS = self._J_SS * self._pSS * self._N_SST
        self.W_SP = self._J_SP * self._pSP * self._N_SST
        self.W_SPy = self._J_SPy * self._pSPy * self._N_SST
        self.W_PS = self._J_PS * self._pPS * self._N_PV
        self.W_PP = self._J_PP * self._pPP * self._N_PV
        self.W_PPy = self._J_PPy * self._pPPy * self._N_PV
        self.W_PyS = self._J_PyS * self._pPyS * self._N_PC
        self.W_PyP = self._J_PyP * self._pPyP * self._N_PC
        self.W_PyPy = self._J_PyPy * self._pPyPy * self._N_PC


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
        D[0 : self._N_SST] = 1/self._tau_SST
        D[self._N_SST : self._N_SST + self._N_PV] = 1/self._tau_PV
        D[self._N_SST + self._N_PV :] = 1/self._tau_PC

        return torch.diag(D)
    

    ## Function to create the dynamical function
    @dynm_fun
    def _dynamical_function(self, t, x):
        
        x = x.squeeze(0)
        SST = x[0 : self._N_SST]
        PV = x[self._N_SST : self._N_SST + self._N_PV]
        PC = x[self._N_SST + self._N_PV :]

        SST_in = self.input_SST - self.W_SS*SST - self.W_SP*PV - self.W_SPy*PC
        PV_in = self.input_PV - self.W_PP*PV - self.W_PS*SST - self.W_PPy*PC
        PC_in = self.input_PC + self.W_PyPy*PC - self.W_PyS*SST - self.W_PyP*PV

        SST_ss = self._k * (F.relu(SST_in) ** self._n)
        PV_ss = self._k * (F.relu(PV_in) ** self._n)
        PC_ss = self._k * (F.relu(PC_in) ** self._n)

        dSSTdt = (1/self._tau_SST) * (-SST + SST_ss)
        dPVdt = (1/self._tau_PV) * (-PV + PV_ss)
        dPCdt = (1/self._tau_PC) * (-PC + PC_ss)

        return torch.cat((dSSTdt, dPVdt, dPCdt))
    

    if __name__ == "__main__":
        pass
