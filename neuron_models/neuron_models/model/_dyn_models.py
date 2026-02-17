from abc import ABC, abstractmethod
import torch
from scipy import linalg
from torch.func import jacrev
from neuron_models.spectrum_general.my_sim_spectrum import my_sim_solution


class _dyn_models(ABC):
    def __init__(self):
        """Dimensionality of the system"""
        self.dim = None

        """Define the Jacobian matrix"""
        self.J = None

        """Make the noise matrix"""
        self.L = None
        self.D = None
        self.S = None

        """Type of noise"""
        self._noise_type = None       # Creates object for noise type 

        """Dictionary to store the simulation"""
        self.simulation = {}

    @abstractmethod
    def instance_variables(self):
        pass

    @abstractmethod
    def initialise_circuit(self):
        pass

    def noise_matrices(self):
        """
        This function creates the noise matrices for the SDE simulation.
        :return: None
        """
        self.L = self.make_L()
        self.D = self.make_D()
        self.S = torch.sqrt(self.D)
        return

    @abstractmethod
    def make_Ly(self, t, x):
        pass

    def make_L(self, time=1, points=10000):
        """
        Calculates the steady-state noise matrix.
        :param time: Time to simulate the circuit.
        :param points: How many points to discretize the simulation.
        :return: The steady-state noise matrix.
        """
        ss = 0
        if not self._noise_type == "additive":
            sim_obj = my_sim_solution(self)
            ss = sim_obj.steady_state(time=time, points=points)      # function in sim_spectrum
        return self.make_Ly(0, ss)

    @abstractmethod
    def make_D(self):
        pass

    @abstractmethod
    def _dynamical_function(self, t, x):
        pass

    def jacobian_calc(self, time=1, points=10000):
        """
        Calculates the Jacobian of the dynamical system using torch autograd.
        """
        sim_obj = my_sim_solution(self)
        ss = sim_obj.steady_state(time=time, points=points)
        J = jacrev(self._dynamical_function, argnums=1)(0, ss)
        self.J = J
        return J

