import numpy as np
import torch
import matplotlib.pyplot as plt
from torchdiffeq import odeint
from torchsde import sdeint
from ..utils.sde_simulation_class import SDE
import scipy.signal


class my_sim_solution1:

    ## Initialising non linear dynamical function and noise matrices for SDE simulation
    def __init__(self, obj=None, sde_sim_method="euler"):

        self.obj = obj
        self.noise_type = obj.noise_type
        self.sde_sim_method = sde_sim_method


    ## Function calculating the steady state of  the function
    def steady_state(self, time=1, points=10000, tol=5e-4, atol=5e-4, rtol=5e-4, y0=None, method='euler'):

        t = torch.linspace(0, time, points)
        sim = self.simulate(t, atol, rtol, y0=y0, method=method)

        # Raising some exceptions if steady state is not reached
        if torch.any(torch.isnan(sim[-1, :])):
            raise Exception("The simulation has NaNs")
        
        if torch.all(torch.abs(sim[-1, :] - sim[-2, :]) < tol):
            return sim[-1, :]
        else:
            raise Exception("The simulation did not converge")


    ## Function to simulate circuit dynamics over time
    def simulate(self, t, atol=1e-5, rtol=1e-5, y0=None, method='euler'):

        if y0 is None:

            y0 = torch.zeros(self.obj.dim) + 1e-2

        return odeint(self.obj._dynamical_function, y0, t, method=method, atol=atol, rtol=rtol)
    

    ## Function simulating dynamical function using the SDE solver
    def simulate_sde(self, t, n_points=int(1e5), time=10, dt=1e-4, save=True):

        key = self.obj.instance_variables() + (n_points, time, dt, self.noise_type, save)

        if key not in self.obj.simulation:
            if hasattr(self.obj, "steady_state"):
                x0 = self.obj.steady_state().unsqueeze(0)

            else:
                x0 = self.steady_state(time = time / 10, points = n_points // 10).unsqueeze(0)

            # Performing SDE solver for specific type of noise - can add more here if we change noise type 
            if self.noise_type == "additive":
                sde = SDE(self.obj)
            else:
                raise ValueError(f"Unsupported noise type: {self.noise_type}")

            with torch.no_grad():
                sol = sdeint(sde, x0, t, dt=dt, method='euler')
        
            solution = sol.squeeze(1)

            if save:
                self.obj.simulation[key] = solution

            return solution

        else: 
            solution = self.obj.simulation[key]
        
        return solution
    

    ## Function to simulate the power spectral density of the dynamical system
    def simulation_spectrum(self, i=None, j=None, ndivs=15, n_points=int(1e5), time=10, dt=1e-4):

        i = 0 if i is None else i
        t = torch.linspace(0, time, n_points)

        sol_sde = self.simulate_sde(t, n_points, time, dt)

        nperseg = n_points // ndivs
        sammpling_freq = 1 / (t[1] - t[0])

        S, f = self.spectrum(i=i, j=j, sol_sde=sol_sde, nperseg=nperseg, sampling_freq=sammpling_freq)

        return S, f
    

    ## Static method function to determine psd
    @staticmethod
    def spectrum(i=None, j=None, nperseg=1000, sampling_freq=torch.tensor([1e4]), sol_sde=None):

        sol_sde = sol_sde - torch.mean(sol_sde, dim=0)
        sol_i = sol_sde[:, i]

        # Power spectral density 
        if j is None:
            freq, S = scipy.signal.welch(sol_i.numpy(), sampling_freq.numpy(), nperseg=nperseg, scaling="density", return_onesided=False)

        # Cross spectral density 
        else:
            sol_j = sol_sde[:, j]
            freq, S = scipy.signal.csd(sol_i.numpy(), sol_j.numpy(), sampling_freq.numpy(), nperseg=nperseg, scaling="density", return_onesided=False)

        f = freq[freq >= 0]
        S = S[freq >= 0]

        return torch.from_numpy(S), torch.from_numpy(f)
    


    ## Static method function to determine coherence
    @staticmethod
    def coherence_spectrum(i=None, j=None, nperseg=1000, sampling_freq=1e4, sol_sde=None):

        sol_sde = sol_sde - torch.mean(sol_sde, dim=0)
        sol_i = sol_sde[:, i]
        sol_j = sol_sde[:, j]

        freq,  S = scipy.signal.coherence(sol_i.numpy(), sol_j.numpy(), sampling_freq.numpy(), nperseg=nperseg, return_onesided=False)

        f = freq[freq >= 0]
        S = S[freq >= 0]

        return torch.from_numpy(S), torch.from_numpy(f)
    

    ## Function to simulate the coherence
    def simulation_coherence(self, i=None, j=None, ndivs=15, n_points=int(1e5), time=10, dt=1e-4):

        i = 0 if i is None else i
        j = 1 if j is None else j

        Sxy, f = self.simulation_spectrum(i=i, j=j, ndivs=ndivs, n_points=n_points, time=time, dt=dt)
        Sxx, _ = self.simulation_spectrum(i=i, j=None, ndivs=ndivs, n_points=n_points, time=time, dt=dt)
        Syy, _ = self.simulation_spectrum(i=j, j=None, ndivs=ndivs, n_points=n_points, time=time, dt=dt)

        coherence = (torch.abs(Sxy)**2) / (Sxx * Syy)

        return coherence, f
    

    if __name__ == "__main__":
        pass



