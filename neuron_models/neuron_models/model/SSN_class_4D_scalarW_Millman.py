""" This script defines a class simulating a stabilised supralinear network for four neuron types (PC, PV, SST, VIP) """

import torch
import torch.nn.functional as F
from ._my_dyn_models import _my_dyn_models
from neuron_models.utils.util_funs import dynm_fun


class SSN_4D_scalarW_Millman(_my_dyn_models):

    ## Initialising function for class
    def __init__(self, N_PC=184, N_PV=40, N_SST=15, N_VIP=15, eta=0.001, length=9, c=50, method='euler', run_jacobian=True):

        super(SSN_4D_scalarW_Millman, self).__init__()

        # Neuron parameters
        self._N = [N_PC, N_PV, N_SST, N_VIP]
        self._N_PC = self._N[0]
        self._N_PV = self._N[1]
        self._N_SST = self._N[2]
        self._N_VIP = self._N[3]
        self.dim = sum(self._N)
        self._eta = eta
        self.factor = 7
        self._delta_x = 3.0
        self._tau_PC = 0.02 * self.factor
        self._tau_PV = 0.01 * self.factor
        self._tau_SST = 0.02 * self.factor
        self._tau_VIP = 0.02 * self.factor

        # Supralinear activation parameters
        self._k = 0.04
        self._n = 2

        # Input parameters
        self._l = length
        self._c = c
        self._sigma_EE = 30
        self._sigma_IE = 30
        self.input = None
        self._noise_type = "additive"

        # Weight parameters (Py=PC P=PV V=VIP S=SST)
        self.W_PyPy = 0.037
        self.W_PyP = -0.04625
        self.W_PyS = -0.04625 
        self.W_PyV = -0.0
        self.W_PPy = 4.0*0.037
        self.W_PP = -0.5*0.037 
        self.W_PS = -0.3*0.037
        self.W_PV = 0.0
        self.W_SPy = 6.0*0.037 
        self.W_SP = 0.0 
        self.W_SS = 0.0 
        self.W_SV = -0.00814
        self.W_VPy = 3.0*0.037 
        self.W_VP = -0.0
        self.W_VS = -1.0*0.037
        self.W_VV = 0.0

        # Initialising the circuit
        self.method = method 
        self.run_jacobian = run_jacobian
        self.initialise_circuit(method=method, run_jacobian=run_jacobian)
        self.noise_matrices()


    ## Function to get instance variables
    def instance_variables(self):

        return(self._N_PC, self._N_PV, self._N_SST, self._N_VIP, self._eta, self._tau_PC, self._tau_PC, self._tau_PV, self._tau_SST, self._tau_VIP, self._delta_x,
               self._sigma_EE, self._sigma_IE, self.W_PyPy, self.W_PyP,self.W_PyS, self.W_PyV, self.W_PPy, self.W_PP, self.W_PS, self.W_PV, self.W_SPy,
               self.W_SP, self.W_SS, self.W_SV, self.W_VPy, self.W_VP, self.W_VS, self.W_VV, self._c, self._l, self._k, self._n)
    
    
    ## Function to make input for PC neurons
    def input_stimulus_PC(self, N_PC):

        N_PC = self._N_PC
        delta_x = self._delta_x
        sigma = self.sigma_RF
        l = self._l
        c = self._c
        x = (torch.linspace(1, N_PC, N_PC) - (N_PC + 1) / 2) * delta_x

        input_PC = (c * (1 / (1 + torch.exp(-(x + l/2) / sigma))) * (1 - 1 / (1 + torch.exp(-(x - l/2) / sigma))))

        return input_PC
    

    ## Function to make input for PV neurons
    def input_stimulus_PV(self, N_PV):

        N_PV = self._N_PV
        delta_x = self._delta_x
        sigma = self.sigma_RF
        l = self._l
        c = self._c
        x = (torch.linspace(1, N_PV, N_PV) - (N_PV + 1) / 2) * delta_x

        input_PV = (c * (1 / (1 + torch.exp(-(x + l/2) / sigma))) * (1 - 1 / (1 + torch.exp(-(x - l/2) / sigma))))

        return input_PV
    

    ## Function to make input for SST neurons
    def input_stimulus_SST(self, N_SST):

        N_SST = self._N_SST
        delta_x = self._delta_x
        sigma = self.sigma_RF
        l = self._l
        c = self._c
        x = (torch.linspace(1, N_SST, N_SST) - (N_SST + 1) / 2) * delta_x

        input_SST = (c * (1 / (1 + torch.exp(-(x + l/2) / sigma))) * (1 - 1 / (1 + torch.exp(-(x - l/2) / sigma))))

        return input_SST
    

    ## Function to make input for VIP neurons
    def input_stimulus_VIP(self, N_VIP):

        N_VIP = self._N_VIP
        delta_x = self._delta_x
        sigma = self.sigma_RF
        l = self._l
        c = self._c
        x = (torch.linspace(1, N_VIP, N_VIP) - (N_VIP + 1) / 2) * delta_x

        input_VIP = (c * (1 / (1 + torch.exp(-(x + l/2) / sigma))) * (1 - 1 / (1 + torch.exp(-(x - l/2) / sigma))))

        return input_VIP
    

    ## Function to initialise circuit by creating input stimulus, weight matrices and Jacobian
    def initialise_circuit(self, method="euler", run_jacobian=True):

        # Spread of input
        self.sigma_RF = 0.125 * self._delta_x

        # Making inputs
        self.input_PC = self.input_stimulus_PC(N_PC=self._N_PC)
        self.input_PV = self.input_stimulus_PV(N_PV=self._N_PV)
        self.input_SST = self.input_stimulus_SST(N_SST=self._N_SST)
        self.input_VIP = self.input_stimulus_VIP(N_VIP=self._N_VIP)

        # Making the Jacobian
        if run_jacobian:

            tau_min = min(self._tau_PV, self._tau_SST, self._tau_PC, self._tau_VIP)
            tau_max = max(self._tau_PV, self._tau_SST, self._tau_PC, self._tau_VIP)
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
        D[0 : self._N_PC] = 1/self._tau_PC
        D[self._N_PC : self._N_PC + self._N_PV] = 1/self._tau_PV
        D[self._N_PC + self._N_PV : self._N_PC + self._N_PV + self._N_SST] = 1/self._tau_SST
        D[self._N_PC + self._N_PV + self._N_SST :] = self._tau_VIP

        return torch.diag(D)
    

    ## Function to create the dynamical function
    @dynm_fun
    def _dynamical_function(self, t, x):
        
        x = x.squeeze(0)
        PC = x[0 : self._N_PC]
        PV = x[self._N_PC : self._N_PC + self._N_PV]
        SST = x[self._N_PC + self._N_PV : self._N_PC + self._N_PV + self._N_SST]
        VIP = x[self._N_PC + self._N_PV + self._N_SST : self._N_PC + self._N_PV + self._N_SST + self._N_VIP]

        PC_in = self.input_PC + self.W_PyPy*PC - self.W_PyS*SST - self.W_PyP*PV + self.W_PyV*VIP
        PV_in = self.input_PV - self.W_PP*PV - self.W_PS*SST - self.W_PPy*PC + self.W_PV*VIP
        SST_in = self.input_SST - self.W_SS*SST - self.W_SP*PV - self.W_SPy*PC + self.W_SV*VIP
        VIP_in = self.input_VIP + self.W_VV*VIP + self.W_VPy*PC + self.W_VP*PV + self.W_VS*SST

        PC_ss = self._k * (F.relu(PC_in) ** self._n)
        PV_ss = self._k * (F.relu(PV_in) ** self._n)
        SST_ss = self._k * (F.relu(SST_in) ** self._n)
        VIP_ss = self._k * (F.relu(VIP_in) ** self._n)

        dPCdt = (1/self._tau_PC) * (-PC + PC_ss)
        dPVdt = (1/self._tau_PV) * (-PV + PV_ss)
        dSSTdt = (1/self._tau_SST) * (-SST + SST_ss)
        dVIPdt = (1/self._tau_VIP) * (-VIP + VIP_ss)

        return torch.cat((dPCdt, dPVdt, dSSTdt, dVIPdt))


    if __name__ == "__main__":
        pass