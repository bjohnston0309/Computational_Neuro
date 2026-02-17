from abc import ABC, abstractmethod
import torch 
from scipy import linalg
from torch.func import jacrev 
from ..spectrum_general.my_sim_spectrum import my_sim_solution


class _my_dyn_models(ABC):

    ## Initialising the object for the model 
    def __init__(self, device=None):

        # Dimensions of the system
        self.dim = None

        # Defining Jacobian
        self.J = None

        # Noise matrices
        self.L = None 
        self.S = None
        self.D = None

        # Type of noise
        self._noise_type = None

        # Dictionary to store simulation
        self.simulation = {}

        # Device to run simulation on 
        self.device = device if device is not None else torch.device("cpu")

        # Steady state solution
        self.ss = None 


    ## Abstract method for getting variables 
    @abstractmethod
    def instance_variables(self):
        pass


    ## Abstract method for inialising the circuit
    @abstractmethod
    def initialise_circuit(self):
        pass


    ## Function to create noise matrices
    def noise_matrices(self):

        self.L = self.make_L()
        self.D = self.make_D()
        self.S = torch.sqrt(self.D)


    ## Abstract method for Ly noise matrices
    @abstractmethod
    def make_Ly(self, t, x):
        pass


    ## Function for L noise matrix
    def make_L(self, time=1, points=10000, method="euler"):

        ss = self.ss

        if ss is None:
            if not self._noise_type == "additive":
                sim_obj = my_sim_solution(self)
                ss = sim_obj.steady_state(time=time, points=points, method=method)

        return self.make_Ly(0, ss)
    

    ## Abstract method for D noise matrix
    @abstractmethod
    def make_D(self):
        pass


    ## Abstract method for dynamical function
    @abstractmethod
    def _dynamical_function(self, t, x):
        pass 


    ## Function for Jacobian calculation
    def jacobian_calc(self, time=1, points=10000, method="euler", ss=None):

        if ss is None:

            sim_obj = my_sim_solution(self)
            ss = sim_obj.steady_state(time=time, points=points, method=method)

        J = jacrev(self._dynamical_function, argnums=1)(torch.tensor([0]), ss)
        self.J = J
        self.ss = ss

        return J, ss
    
