import numpy as np
import torch 
import matplotlib.pyplot as plt 
import scipy.linalg
import control
import math 
import mpmath
import sympy as sp
import os 
import timeit 
from functools import lru_cache


class my_matrix_solution:

    ## Function initialising the matrices required for the solution
    def __init__(self, J=None, L=None, S=None, device=None, is_spd=False, is_spd_diagonal=False):

        # Device to run simulation on
        self.device = device if device is not None else torch.device("cpu")

        # Initialising variables here 
        self.N = None
        self.J = J.to(self.device)
        self.is_spd = is_spd
        self.is_spd_diagonal = is_spd_diagonal

        # Dictionary for spectral matrices
        self.spectral_mat = {}

        # Inverse for noise covariance matrix
        if self.is_spd_diagonal:
            ls = torch.diag(L) * torch.diag(S)
            self.noise_matrix = torch.diag(ls**2).to(self.device)
            self.A2 = torch.diag(1 / ls**2).to(self.device)           # Inverse of diag matrix is just reciprocal of the original
        elif self.is_spd:
            LS = L @ S
            self.noise_matrix = (LS @ LS.T).to(self.device)
            self.A2 = torch.cholesky_inverse(torch.linalg.cholesky(self.noise_matrix)).to(self.device)
        else:
            LS = L @ S 
            self.noise_matrix = (LS @ LS.T).to(self.device)
            self.A2 = None


    ## Property and setter for Jacobian
    @property
    def J(self):
        return self._J

    @J.setter
    def J(self, J):
        if torch.any(torch.real(torch.linalg.eigvals(J)) > 0):
            raise ValueError(
                "The eigenvalues of the Jacobian matrix are not less than 0"
            )
        self._J = J
        self.N = J.shape[0]

    
    ## Function to return inverse of a complex matrix by using Cholesky decompositon
    @staticmethod
    def cholesky_inverse(J, A2, omega):

        A1 = J.T @ A2 @ J
        A3 = J.T @ A2 - A2 @ J
        mat = A1 + (omega**2) * A2 + 1j * omega * A3

        return torch.cholesky_inverse(torch.linalg.cholesky(mat))
    

    ## Function to calculate psd matrix for the system 
    def spectral_matrix(self, freq=None, J=None):

        freq = (torch.logspace(np.log10(1), np.log(1000), 100) if freq is None else freq)

        if J is None:
            J = self.J
        if J is None:
            raise ValueError("Jacobian is not defined")
        
        om = (2 * np.pi * freq).to(self.device)          # Frequency
        m = freq.size(0)
        n = self.N
        S = []                                           # PSD matrix

        with torch.no_grad():
            for i in range(m):
                if self.is_spd or self.is_spd_diagonal:
                    S.append(self.cholesky_inverse(J, self.A2, om[i]))
                else:
                    Left_inv = torch.linalg.inv(J + 1j * om[i] *torch.eye(n, device=self.device))

                    S.append(Left_inv @ self.noise_matrix.to(Left_inv.dtype) @ torch.conj(Left_inv).T)

        self.spectral_mat[tuple(freq.tolist())] = S

        return S
    

    ## Function to calculate psd
    def auto_spectrum(self, i=None, freq=None, J=None):

        i = self.N //2 if i is None else i

        freq = (torch.logspace(np.log10(0.001), np.log10(1000), 100) if freq is None else freq)
        J = self.J if J is None else J 

        if tuple(freq.tolist()) in self.spectral_mat:
            S = self.spectral_mat[tuple(freq.tolist())]
        else:
            S = self.spectral_matrix(freq, J)

        m = freq.size(0)

        Sxx = torch.zeros(m, device=self.device)

        for j in range(m):
            Sxx[j] = torch.squeeze(torch.real(S[j][i, i]))

        return Sxx, freq
    

    ## Function to calculate cross psd 
    def cross_spectrum(self, i=None, j=None, freq=None, J=None):

        i = self.N // 2 if i is None else i 
        j = self.N // 2 + 1 if j is None else j 

        freq = (torch.logspace(np.log10(0.001), np.log(1000), 100) if freq is None else freq)
        J = self.J if J is None else J

        if tuple(freq.tolist()) in self.spectral_mat:
            S = self.spectral_mat[tuple(freq.tolist())]
        else:
            S = self.spectral_matrix(freq, J)

        m = freq.size(0)

        Sxy = torch.zeros(m, device=self.device, dtype=torch.cdouble)

        for k in range(m):
            Sxy[k] = torch.squeeze(S[k][i, j])

        return Sxy, freq
    

    ## Function to calculate the coherence
    def coherence(self, i=None, j=None, freq=None, J=None):

        i = self.N // 2 if i is None else i
        j = self.N // 2 + 1 if j is None else j

        freq = (torch.logspace(np.log10(0.001), np.log(1000), 100) if freq is None else freq)

        if tuple(freq.tolist()) in self.spectral_mat:
            S = self.spectral_mat[tuple(freq.tolist())]
        else:
            S = self.spectral_matrix(freq, J)

        m = freq.size(0)

        coh = torch.zeros(m, device=self.device)

        for k in range(m):

            coh[k] = torch.squeeze(torch.abs(S[k][i, j]) **2 / (torch.real(S[k][i, i]) * torch.real(S[k][j, j])))

        return coh, freq
    

    ## Function for spectral density matrix at zero frequency
    def S0(self, J=None):
        
        if J is None:
            J = self.J
        
        with torch.no_grad():
            S = torch.inverse(J) @ self.noise_mat @ torch.inverse(torch.transpose(J, 0, 1))

        return S
    

    ## Function to find steady state covariance matrix by solving the Lyapunov equation
    def lyap_solution(self, J=None, verify=True, tol=1e-8):

        if J is None:
            J = self.J

        P = control.lyap(J.numpy(), self.noise_mat.numpy())
        P = torch.from_numpy(P)

        if verify:
            assert self.lyap_verify(P=P) < tol
        return P   


    ## Function to verify the solution of the Lyapunov equation
    def lyap_verify(self, P=None, J=None):

        if J is None:
            J = self.J

        if P is None:
            P = self.lyap_solution(J, verify=False)

        return torch.norm(J @ P + P @ J.T + self.noise_mat)


if __name__ == "__main__":
    pass