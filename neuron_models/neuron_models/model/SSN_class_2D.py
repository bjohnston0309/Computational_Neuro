import torch 
import torch.nn.functional as F
from ._my_dyn_models import _my_dyn_models
from neuron_models.utils.util_funs import dynm_fun

class SSN_2D(_my_dyn_models):

    ## Initialising function for class
    def __init__(self, N=20, length=9, c=50, eta=0.01, method="euler", run_jacobian=True):

        super(SSN_2D, self).__init__()

        # Neuron parameters
        self._N = N                       # Number of units in network
        self.dim = 2  *self._N            # Dimension of the network 
        self._eta = eta                   # Strength of the noise 
        self._tau_E = 0.006               # Excitory neuron time constant 
        self._tau_I = 0.004               # Inhibotory neuron time constant 
        self._delta_x = 3.0               # Separation between units 
        self._sigma_EE = 4                # E-E spatial extent of connections
        self._sigma_IE = 8                # I-E spatial extent of connections
        self._k = 0.01                    # Supralinear gain to prevent overflow 
        self._n = 2.2                     # Exponent for supralinear activation 

        # Weight parameters
        self._J_EE = 2.0
        self._J_IE = 2.25
        self._J_EI = 0.9
        self._J_II = 0.5

        # Input parameters
        self.sigma_RF = None              # Spread of the edges of the input 
        self._l = length                  # Length of input 
        self._c = c                       # Contrast of stimulus 
        self.input = None                 # Input stimulus 
        self._noise_type = "additive"     # Noise type 

        # Weight matrices
        self.W_EE = None
        self.W_IE = None
        self.W_EI = None
        self.W_II = None

        # Initialising circuit 
        self.method = method
        self.run_jacobian = run_jacobian
        self.initialise_circuit(method=method, run_jacobian=run_jacobian)
        self.noise_matrices()


    ## Function to get instance variables for the network
    def instance_variables(self):

        return (self._N, self._eta, self._tau_E, self._tau_I, self._delta_x, self._J_EE, self._J_IE, 
                self._J_EI, self._J_II, self._sigma_EE, self._sigma_IE, self._l, self._c, self._k, self._n)
    

    ## Function to calculate dimension of the network
    def calculate_dim(self):

        return self._N * 2
    

    ## Function for the weight matrix calculation
    @staticmethod
    def weight_matrix(N, J, delta_x, sigma):

        x = delta_x * torch.linspace(1, N, N) - (N +1) / 2
        x = torch.reshape(x, (N,1))
        W = J * SSN_2D.gaussian(x, x.T, sigma)

        return W
    

    ## Function to make input 
    def input_stimulus(self):

        N = self._N
        delta_x = self._delta_x
        sigma = self.sigma_RF
        l = self._l
        c = self._c
        x = (torch.linspace(1, N, N) - (N +1)/2) * delta_x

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
    

    ## Function to initialise circuit by creating input stimulus, weight matrices and Jacobian
    def initialise_circuit(self, method="euler", run_jacobian=True):

        # Spread of input
        self.sigma_RF = 0.125 * self._delta_x

        # Making input
        self.input = self.input_stimulus()

        # Making the weight matrices
        self.W_EI = self._J_EI * torch.eye(self._N)
        self.W_II = self._J_II * torch.eye(self._N)
        self.W_EE = self.weight_matrix(self._N, self._J_EE, self._delta_x, self._sigma_EE)
        self.W_IE = self.weight_matrix(self._N, self._J_IE, self._delta_x, self._sigma_IE)

        # Making the Jacobian
        if run_jacobian:

            tau_min = min(self._tau_E, self._tau_I)
            tau_max = max(self._tau_E, self._tau_I)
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
        D[0 : self._N] = 1/self._tau_E
        D[self._N :] = 1/self._tau_I
        
        return torch.diag(D)
    

    ## Function to create the dynamical function
    @dynm_fun
    def _dynamical_function(self, t, x):

        x = x.squeeze(0)
        E = x[0 : self._N]
        I = x[self._N : 2 * self._N]

        E_in = self.input + torch.matmul(self.W_EE, E) - torch.matmul(self.W_EI, I)
        I_in = self.input + torch.matmul(self.W_IE, E) - torch.matmul(self.W_II, I) 

        E_ss = self._k * (F.relu(E_in) ** self._n)
        I_ss = self._k * (F.relu(I_in) ** self._n)

        dEdt = (1/self._tau_E) * (-E + E_ss)
        dIdt = (1/self._tau_I) * (-I + I_ss)

        return torch.cat((dEdt, dIdt))
    

    if __name__ == "__main__":
        pass


