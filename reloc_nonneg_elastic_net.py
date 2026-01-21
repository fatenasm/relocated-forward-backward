# -*- coding: utf-8 -*-
"""
Created on Thu Nov 20 15:31:54 2025

@author: felipe-ate
"""

print("\014")

import numpy as np
import matplotlib.pyplot as plt

def soft_threshold(x, threshold):
    """
    Soft thresholding operator (proximal operator of l1 norm).

    Parameters:
    -----------
    x : ndarray
        Input vector
    threshold : float
        Threshold value

    Returns:
    --------
    ndarray
        Soft-thresholded vector
    """
    return np.sign(x) * np.maximum(np.abs(x) - threshold, 0)

def proj_nonneg(x):
    return np.maximum(x, 0)

def prox_l1_nonneg(v, lam):
    """
    Proximal operator for lambda * ||x||_1 + I_{x >= 0}
    
    Parameters:
    -----------
    v : array_like
        Input vector
    lam : float
        Regularization parameter (must be >= 0)
    
    Returns:
    --------
    x : ndarray
        The result of the proximal operation
    """
    return np.maximum(0, v - lam)

def objective_elastic_net(x, A, b, lambda1, lambda2):
    """
    Compute Elastic Net objective: 1/2||Ax - b||^2 + lambda1||x||_1 + lambda2/2||x||_2^2

    Parameters:
    -----------
    x : ndarray
        Current solution
    A : ndarray
        Design matrix
    b : ndarray
        Observation vector
    lambda1 : float
        L1 regularization parameter
    lambda2 : float
        L2 regularization parameter

    Returns:
    --------
    float
        Objective value
    """
    residual = A @ x - b
    data_fit = 0.5 * np.sum(residual**2)
    l1_reg = lambda1 * np.sum(np.abs(x))
    l2_reg = 0.5 * lambda2 * np.sum(x**2)
    return data_fit + l1_reg + l2_reg

def Lipshitz_constant(A):
    L = np.linalg.norm(A.T @ A, 2)
    return L

#%%

def inward(A, L, mu, b, lambda1, lambda2, gamma_relax, gamma=None, max_iter=1000,
                          tol=1e-4, x_init=None, verbose=True):
    
    m, n = A.shape

    relax = 1 #lambda_k from KM iteration and thus the operator is averaged in (0,1)

    # Initialize
    if x_init is None:
        x_1 = np.zeros(n)
    else:
        x_1 = x_init.copy()

    x_2 = x_1.copy()
    x_3 = x_1.copy()
    
    # Compute step size if not provided
    if gamma is None:
        # Lipschitz constant of gradient of f(x) = 1/2||Ax - b||^2
        #L = np.linalg.norm(A.T @ A, 2) + L_error
        gamma = 1 / mu #gamma_relax * 0.99 / mu

    objectives_1 = []
    objectives_2 = []
    objectives_3 = []
    RE = []
    OBJ = [objective_elastic_net(x_1, A, b, lambda1, lambda2)]

    z_1 = 2.0 * x_1 #+ gamma * np.sign(x)
    grad_B_1 = A.T @ (A @ x_1 - b)
    z_2 = -2.0 * x_1 + gamma * grad_B_1 + 2.0 * x_2 + gamma * np.sign(x_2)

    for k in range(max_iter):

        grad_B_2 = lambda2 * x_2
        x_3_next = soft_threshold(x_1 - 0.5 * z_1 + x_2 - 0.5 * z_2 - 0.5 * gamma * grad_B_2, 0.5 * gamma * 0.5 * lambda1)

        obj_3 = objective_elastic_net(x_3_next, A, b, lambda1, lambda2)
        objectives_3.append(obj_3)

        theta = 0.99 * (1.0 - 0.5 * gamma * mu)

        w_1 = z_1 - relax * theta * (x_1 - x_3_next)
        w_2 = z_2 - relax * theta * (x_2 - x_3_next)

        x_1_next = proj_nonneg(0.5 * w_1)

        obj_1 = objective_elastic_net(x_1_next, A, b, lambda1, lambda2)
        objectives_1.append(obj_1)

        #gamma_next = (1 - 1/(k+1)**2)*gamma + (1/(k+1)**2)*np.clip(np.linalg.norm(x_1_next)/np.linalg.norm(x_1_next-w_1), 0.01, gamma_relax * 2.0 / mu)

        z_1_next = w_1 
        z_2_next = w_2

        grad_B_1 = A.T @ (A @ x_1_next - b)
        x_2_next = soft_threshold(x_1_next - 0.5 * gamma * grad_B_1 + 0.5 * z_2_next, 0.5 * gamma * 0.5 * lambda1)

        obj_2 = objective_elastic_net(x_2_next, A, b, lambda1, lambda2)
        objectives_2.append(obj_2)
        
        # Check convergence
        rel_change = np.sqrt(np.linalg.norm(x_1_next - x_1)**2 / (np.linalg.norm(x_1) + 1e-10)**2 + np.linalg.norm(x_2_next - x_2)**2 / (np.linalg.norm(x_2) + 1e-10)**2 + np.linalg.norm(x_3_next - x_3)**2 / (np.linalg.norm(x_3) + 1e-10)**2) # + np.linalg.norm(x_2_next - x_2) / (np.linalg.norm(x_2) + 1e-10) + np.linalg.norm(x_3_next - x_3) / (np.linalg.norm(x_3) + 1e-10))/3
        RE.append(rel_change)

        x_1 = x_1_next.copy()
        x_2 = x_2_next.copy()
        x_3 = x_3_next.copy()
        z_1 = z_1_next.copy()
        z_2 = z_2_next.copy()
        #gamma = gamma_next.copy()

        obj = (obj_1 + obj_2 + obj_3)/3
        OBJ.append(obj)

        if verbose and (k % 25 == 0 or k < 10):
            print(f"Iter {k:4d}: obj = {obj:.6e}, rel_change = {rel_change:.6e}")

        if rel_change < tol:
            if verbose:
                print(f"\nConverged after {k+1} iterations")
                print(f"obj = {obj:.6e}, rel_change = {rel_change:.6e}")
            return {
                'x_1': x_1_next,
                'x_2': x_2_next,
                'x_3': x_3_next,
                'rel_err': RE,
                'objectives': OBJ,
                #'objectives_2': objectives_2,
                #'objectives_3': objectives_3,
                'iterations': k + 1,
                'converged': True
            }

    if verbose:
        print(f"\nReached maximum iterations ({max_iter})")
        print(f"obj = {obj:.6e}, rel_change = {rel_change:.6e}")

    return {
        'x_1': x_1,
        'x_2': x_2,
        'x_3': x_3,
        'rel_err': RE,
        'objectives': OBJ,
        #'objectives_2': objectives_2,
        #'objectives_3': objectives_3,
        'iterations': max_iter,
        'converged': False
    }

def reloc_inward(A, L, mu, b, lambda1, lambda2, gamma_relax, gamma=None, max_iter=1000,
                          tol=1e-4, x_init=None, verbose=True):
    
    #mu = np.max([L,lambda2])*np.linalg.norm(np.array([[-1, 1], [0, 1]]), ord=2)**2
    
    m, n = A.shape

    relax = 1 #lambda_k from KM iteration and thus the operator is averaged in (0,1)

    # Initialize
    if x_init is None:
        x_1 = np.zeros(n)
    else:
        x_1 = x_init.copy()

    x_2 = x_1.copy()
    x_3 = x_1.copy()
    
    # Compute step size if not provided
    if gamma is None:
        # Lipschitz constant of gradient of f(x) = 1/2||Ax - b||^2
        #L = np.linalg.norm(A.T @ A, 2) + L_error
        gamma = 1.0 / mu #gamma_relax * 0.99 / mu

    objectives_1 = []
    objectives_2 = []
    objectives_3 = []
    RE = []
    OBJ = [objective_elastic_net(x_1, A, b, lambda1, lambda2)]
    stepsize = [gamma]
    
    z_1 = 2.0 * x_1 #+ gamma * np.sign(x)
    grad_B_1 = A.T @ (A @ x_1 - b)
    z_2 = -2.0 * x_1 + gamma * grad_B_1 + 2.0 * x_2 + gamma * np.sign(x_2)

    for k in range(max_iter):

        # l2^2 gradient step
        grad_B_2 = lambda2 * x_2
        # 1st l1 proximal step
        x_3_next = soft_threshold(x_1 - 0.5 * z_1 + x_2 - 0.5 * z_2 - 0.5 * gamma * grad_B_2, 0.5 * gamma * 0.5 * lambda1)

        obj_3 = objective_elastic_net(x_3_next, A, b, lambda1, lambda2)
        objectives_3.append(obj_3)

        theta = 0.99 * (1.0 - 0.5 * gamma * mu)

        w_1 = z_1 - relax * theta * (x_1 - x_3_next)
        w_2 = z_2 - relax * theta * (x_2 - x_3_next)

        # nonneg proximal step
        x_1_next = proj_nonneg(0.5 * w_1)

        obj_1 = objective_elastic_net(x_1_next, A, b, lambda1, lambda2)
        objectives_1.append(obj_1)

        #gamma_next = (1 - 2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip(np.linalg.norm(x_1_next)/(np.linalg.norm(x_1_next-w_1)+ 1e-10), 0.001, gamma_relax * 2.0 / mu))*gamma
        #gamma_hat = 0.5 * ( 1.0 + np.sqrt( 1.0 + 4/gamma**2 ) )
        #gamma_next = (1 - 2**(-(k+1)/100))*gamma + 2**(-(k+1)/100) * np.clip( gamma_hat * (1 - gamma) , 0.001, 2.0 / mu)
        #gamma_next = (1 - 2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip( np.linalg.norm(x_1_next)/np.linalg.norm(x_1_next-w_1), 0.001 * 2.0 / mu, 2.0 / mu))*gamma
        
        #s = x_1_next - x_1
        #r = A.T @ (A @ (x_1_next - x_1))
        
        # loss gradient step
        grad_B_1 = A.T @ (A @ x_1_next - b)
        
        #grad_B_1_z = A.T @ (0.5 * A @ w_1 - b)
        
        #if np.linalg.norm(grad_B_1) > 1e-3:
        #    gamma_next = (1 - 2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip( np.linalg.norm(s)**2 / np.dot(s,r), 0.001 * 2.0 / mu, 2.0 / mu))*gamma
        #else:
        #    gamma_next = (1 - 2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip( np.abs(np.dot(s,r))/np.linalg.norm(r)**2, 0.001 * 2.0 / mu, 2.0 / mu))*gamma
        
        #aux = np.linalg.norm*(x_1_next)/np.sqrt(np.linalg.norm(grad_B_1)**2 + 2.0 * np.dot(grad_B_1,x_1_next)) 
        
        aux = np.linalg.norm(x_1_next)/np.linalg.norm(x_1_next-w_1)
        
        gamma_next = (1 - 0.1/(k+1)**1.5)*gamma + 0.1/(k+1)**1.5 * np.clip( aux , 0.01/mu, 1.99/mu)
        #gamma_next = (1 - 2**(-(k+1)/100)*gamma + 2**(-(k+1)/100) * np.clip( (gamma*np.dot(grad_B_1_z, 0.5 * w_1) + np.dot(0.5*w_1 - ) )/()  , 0.001 * 2.0 / mu, 2.0 / mu))*gamma
        stepsize.append(gamma_next)    
        
        z_1_next = (gamma_next/gamma) * w_1 + 2.0 * (1.0 - gamma_next/gamma) * x_1_next
        z_2_next = (gamma_next/gamma) * w_2

        
        # 2nd l2 proximal step
        x_2_next = soft_threshold(x_1_next - 0.5 * gamma * grad_B_1 + 0.5 * z_2_next, 0.5 * gamma * 0.5 * lambda1)

        obj_2 = objective_elastic_net(x_2_next, A, b, lambda1, lambda2)
        objectives_2.append(obj_2)
        
        # Check convergence
        rel_change = (np.linalg.norm(x_1_next - x_1) / (np.linalg.norm(x_1) + 1e-10) + np.linalg.norm(x_2_next - x_2) / (np.linalg.norm(x_2) + 1e-10) + np.linalg.norm(x_3_next - x_3) / (np.linalg.norm(x_3) + 1e-10))/3 # + np.linalg.norm(x_2_next - x_2) / (np.linalg.norm(x_2) + 1e-10) + np.linalg.norm(x_3_next - x_3) / (np.linalg.norm(x_3) + 1e-10))/3
        RE.append(rel_change)
        
        x_1 = x_1_next.copy()
        x_2 = x_2_next.copy()
        x_3 = x_3_next.copy()
        z_1 = z_1_next.copy()
        z_2 = z_2_next.copy()
        gamma = stepsize[-1]

        obj = (obj_1 + obj_2 + obj_3)/3
        OBJ.append(obj)

        if verbose and (k % 25 == 0 or k < 10):
            print(f"Iter {k:4d}: obj = {obj:.6e}, rel_change = {rel_change:.6e}")

        if rel_change < tol:
            if verbose:
                print(f"\nConverged after {k+1} iterations")
                print(f"obj = {obj:.6e}, rel_change = {rel_change:.6e}")
            return {
                'x_1': x_1_next,
                'x_2': x_2_next,
                'x_3': x_3_next,
                'rel_err': RE,
                'objectives': OBJ,
                'stepsize': stepsize,
                #'objectives_2': objectives_2,
                #'objectives_3': objectives_3,
                'iterations': k + 1,
                'converged': True
            }

    if verbose:
        print(f"\nReached maximum iterations ({max_iter})")
        print(f"obj = {obj:.6e}, rel_change = {rel_change:.6e}")

    return {
        'x_1': x_1,
        'x_2': x_2,
        'x_3': x_3,
        'rel_err': RE,
        'objectives': OBJ,
        'stepsize': stepsize,
        #'objectives_2': objectives_2,
        #'objectives_3': objectives_3,
        'iterations': max_iter,
        'converged': False
    }

def reloc_inward2(A, L, mu, b, lambda1, lambda2, gamma_relax, gamma=None, max_iter=1000,
                          tol=1e-4, x_init=None, verbose=True):
    
    #mu = np.max([L,lambda2])*np.linalg.norm(np.array([[-1, 1], [0, 1]]), ord=2)**2
    
    m, n = A.shape

    relax = 1 #lambda_k from KM iteration and thus the operator is averaged in (0,1)

    # Initialize
    if x_init is None:
        x_1 = np.zeros(n)
    else:
        x_1 = x_init.copy()

    x_2 = x_1.copy()
    x_3 = x_1.copy()
    
    # Compute step size if not provided
    if gamma is None:
        # Lipschitz constant of gradient of f(x) = 1/2||Ax - b||^2
        #L = np.linalg.norm(A.T @ A, 2) + L_error
        gamma = 1.0 / mu #gamma_relax * 0.99 / mu

    objectives_1 = []
    objectives_2 = []
    objectives_3 = []
    RE = []
    OBJ = [objective_elastic_net(x_1, A, b, lambda1, lambda2)]
    stepsize = [gamma]
    
    z_1 = 2.0 * x_1 #+ gamma * np.sign(x)
    grad_B_1 = A.T @ (A @ x_1 - b)
    z_2 = -2.0 * x_1 + gamma * grad_B_1 + 2.0 * x_2 + gamma * np.sign(x_2)

    for k in range(max_iter):

        # l2^2 gradient step
        grad_B_2 = lambda2 * x_2
        # 1st l1 proximal step
        x_3_next = soft_threshold(x_1 - 0.5 * z_1 + x_2 - 0.5 * z_2 - 0.5 * gamma * grad_B_2, 0.5 * gamma * 0.5 * lambda1)

        obj_3 = objective_elastic_net(x_3_next, A, b, lambda1, lambda2)
        objectives_3.append(obj_3)

        theta = 0.99 * (1.0 - 0.5 * gamma * mu)

        w_1 = z_1 - relax * theta * (x_1 - x_3_next)
        w_2 = z_2 - relax * theta * (x_2 - x_3_next)

        # nonneg proximal step
        x_1_next = proj_nonneg(0.5 * w_1)

        obj_1 = objective_elastic_net(x_1_next, A, b, lambda1, lambda2)
        objectives_1.append(obj_1)

        #gamma_next = (1 - 2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip(np.linalg.norm(x_1_next)/(np.linalg.norm(x_1_next-w_1)+ 1e-10), 0.001, gamma_relax * 2.0 / mu))*gamma
        #gamma_hat = 0.5 * ( 1.0 + np.sqrt( 1.0 + 4/gamma**2 ) )
        #gamma_next = (1 - 2**(-(k+1)/100))*gamma + 2**(-(k+1)/100) * np.clip( gamma_hat * (1 - gamma) , 0.001, 2.0 / mu)
        #gamma_next = (1 - 2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip( np.linalg.norm(x_1_next)/np.linalg.norm(x_1_next-w_1), 0.001 * 2.0 / mu, 2.0 / mu))*gamma
        
        #s = x_1_next - x_1
        #r = A.T @ (A @ (x_1_next - x_1))
        
        # loss gradient step
        grad_B_1 = A.T @ (A @ x_1_next - b)
        
        #grad_B_1_z = A.T @ (0.5 * A @ w_1 - b)
        
        #if np.linalg.norm(grad_B_1) > 1e-3:
        #    gamma_next = (1 - 2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip( np.linalg.norm(s)**2 / np.dot(s,r), 0.001 * 2.0 / mu, 2.0 / mu))*gamma
        #else:
        #    gamma_next = (1 - 2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip( np.abs(np.dot(s,r))/np.linalg.norm(r)**2, 0.001 * 2.0 / mu, 2.0 / mu))*gamma
        
        #aux = np.linalg.norm*(x_1_next)/np.sqrt(np.linalg.norm(grad_B_1)**2 + 2.0 * np.dot(grad_B_1,x_1_next)) 
        
        aux = 1.0/(k+2)
        
        gamma_next = (1 - 0.1/(k+1)**1.5)*gamma + 0.1/(k+1)**1.5 * np.clip( aux , 0.01/mu, 1.99/mu)
        #gamma_next = (1 - 2**(-(k+1)/100)*gamma + 2**(-(k+1)/100) * np.clip( (gamma*np.dot(grad_B_1_z, 0.5 * w_1) + np.dot(0.5*w_1 - ) )/()  , 0.001 * 2.0 / mu, 2.0 / mu))*gamma
        stepsize.append(gamma_next)    
        
        z_1_next = (gamma_next/gamma) * w_1 + 2.0 * (1.0 - gamma_next/gamma) * x_1_next
        z_2_next = (gamma_next/gamma) * w_2

        
        # 2nd l2 proximal step
        x_2_next = soft_threshold(x_1_next - 0.5 * gamma * grad_B_1 + 0.5 * z_2_next, 0.5 * gamma * 0.5 * lambda1)

        obj_2 = objective_elastic_net(x_2_next, A, b, lambda1, lambda2)
        objectives_2.append(obj_2)
        
        # Check convergence
        rel_change = (np.linalg.norm(x_1_next - x_1) / (np.linalg.norm(x_1) + 1e-10) + np.linalg.norm(x_2_next - x_2) / (np.linalg.norm(x_2) + 1e-10) + np.linalg.norm(x_3_next - x_3) / (np.linalg.norm(x_3) + 1e-10))/3 # + np.linalg.norm(x_2_next - x_2) / (np.linalg.norm(x_2) + 1e-10) + np.linalg.norm(x_3_next - x_3) / (np.linalg.norm(x_3) + 1e-10))/3
        RE.append(rel_change)
        
        x_1 = x_1_next.copy()
        x_2 = x_2_next.copy()
        x_3 = x_3_next.copy()
        z_1 = z_1_next.copy()
        z_2 = z_2_next.copy()
        gamma = stepsize[-1]

        obj = (obj_1 + obj_2 + obj_3)/3
        OBJ.append(obj)

        if verbose and (k % 25 == 0 or k < 10):
            print(f"Iter {k:4d}: obj = {obj:.6e}, rel_change = {rel_change:.6e}")

        if rel_change < tol:
            if verbose:
                print(f"\nConverged after {k+1} iterations")
                print(f"obj = {obj:.6e}, rel_change = {rel_change:.6e}")
            return {
                'x_1': x_1_next,
                'x_2': x_2_next,
                'x_3': x_3_next,
                'rel_err': RE,
                'objectives': OBJ,
                'stepsize': stepsize,
                #'objectives_2': objectives_2,
                #'objectives_3': objectives_3,
                'iterations': k + 1,
                'converged': True
            }

    if verbose:
        print(f"\nReached maximum iterations ({max_iter})")
        print(f"obj = {obj:.6e}, rel_change = {rel_change:.6e}")

    return {
        'x_1': x_1,
        'x_2': x_2,
        'x_3': x_3,
        'rel_err': RE,
        'objectives': OBJ,
        'stepsize': stepsize,
        #'objectives_2': objectives_2,
        #'objectives_3': objectives_3,
        'iterations': max_iter,
        'converged': False
    }

#%%

def outward(A, L, mu, b, lambda1, lambda2, gamma_relax, gamma=None, max_iter=1000,
                          tol=1e-4, x_init=None, verbose=True):
    
    m, n = A.shape

    relax = 1 #lambda_k from KM iteration and thus the operator is averaged in (0,1)

    # Initialize
    if x_init is None:
        x_1 = np.zeros(n)
    else:
        x_1 = x_init.copy()

    x_2 = x_1.copy()
    x_3 = x_1.copy()
    
    # Compute step size if not provided
    if gamma is None:
        # Lipschitz constant of gradient of f(x) = 1/2||Ax - b||^2
        #L = np.linalg.norm(A.T @ A, 2) + L_error
        gamma = 1 / mu #gamma_relax * 0.99 / mu

    objectives_1 = []
    objectives_2 = []
    objectives_3 = []
    RE = []
    OBJ = [objective_elastic_net(x_1, A, b, lambda1, lambda2)]

    z_1 = x_1.copy() #+ gamma * np.sign(x)
    z_2 = x_1.copy()
    grad_B_1 = A.T @ (A @ x_1 - b)
    #z_2 = -2.0 * x_1 + gamma * grad_B_1 + 2.0 * x_2 + 0.5 * gamma * np.sign(x_2)

    for k in range(max_iter):

        grad_B_2 = lambda2 * x_2
        x_3_next = soft_threshold(x_1 + x_2 - 0.5 * gamma * grad_B_2 - 0.5 * z_2, 0.5 * gamma * 0.5 * lambda1)

        obj_3 = objective_elastic_net(x_3_next, A, b, lambda1, lambda2)
        objectives_3.append(obj_3)

        theta = 0.99 * (1.0 - 0.5 * gamma * mu)

        w_1 = z_1 - relax * theta * (x_1 - x_2)
        w_2 = z_2 - relax * theta * (x_1 - x_3_next)

        x_1_next = proj_nonneg(0.5 * (w_1+w_2))

        obj_1 = objective_elastic_net(x_1_next, A, b, lambda1, lambda2)
        objectives_1.append(obj_1)

        #gamma_next = (1 - 1/(k+1)**2)*gamma + (1/(k+1)**2)*np.clip(np.linalg.norm(x_1_next)/np.linalg.norm(x_1_next-w_1), 0.01, gamma_relax * 2.0 / mu)

        z_1_next = w_1 
        z_2_next = w_2

        grad_B_1 = A.T @ (A @ x_1_next - b)
        x_2_next = soft_threshold(x_1_next - 0.5 * gamma * grad_B_1 - 0.5 * z_1_next, 0.5 * gamma * 0.5 * lambda1)

        obj_2 = objective_elastic_net(x_2_next, A, b, lambda1, lambda2)
        objectives_2.append(obj_2)
        
        # Check convergence
        rel_change = np.sqrt(np.linalg.norm(x_1_next - x_1)**2 / (np.linalg.norm(x_1) + 1e-10)**2 + np.linalg.norm(x_2_next - x_2)**2 / (np.linalg.norm(x_2) + 1e-10)**2 + np.linalg.norm(x_3_next - x_3)**2 / (np.linalg.norm(x_3) + 1e-10)**2) # + np.linalg.norm(x_2_next - x_2) / (np.linalg.norm(x_2) + 1e-10) + np.linalg.norm(x_3_next - x_3) / (np.linalg.norm(x_3) + 1e-10))/3
        RE.append(rel_change)

        x_1 = x_1_next.copy()
        x_2 = x_2_next.copy()
        x_3 = x_3_next.copy()
        z_1 = z_1_next.copy()
        z_2 = z_2_next.copy()
        #gamma = gamma_next.copy()

        obj = (obj_1 + obj_2 + obj_3)/3
        OBJ.append(obj)

        if verbose and (k % 25 == 0 or k < 10):
            print(f"Iter {k:4d}: obj = {obj:.6e}, rel_change = {rel_change:.6e}")

        if rel_change < tol:
            if verbose:
                print(f"\nConverged after {k+1} iterations")
                print(f"obj = {obj:.6e}, rel_change = {rel_change:.6e}")
            return {
                'x_1': x_1_next,
                'x_2': x_2_next,
                'x_3': x_3_next,
                'rel_err': RE,
                'objectives': OBJ,
                #'objectives_2': objectives_2,
                #'objectives_3': objectives_3,
                'iterations': k + 1,
                'converged': True
            }

    if verbose:
        print(f"\nReached maximum iterations ({max_iter})")
        print(f"obj = {obj:.6e}, rel_change = {rel_change:.6e}")

    return {
        'x_1': x_1,
        'x_2': x_2,
        'x_3': x_3,
        'rel_err': RE,
        'objectives': OBJ,
        #'objectives_2': objectives_2,
        #'objectives_3': objectives_3,
        'iterations': max_iter,
        'converged': False
    }

def reloc_outward(A, L, mu, b, lambda1, lambda2, gamma_relax, gamma=None, max_iter=1000,
                          tol=1e-4, x_init=None, verbose=True):
    
    #mu = np.max([L,lambda2])*np.linalg.norm(np.array([[-1, 1], [0, 1]]), ord=2)**2
    
    m, n = A.shape

    relax = 1 #lambda_k from KM iteration and thus the operator is averaged in (0,1)

    # Initialize
    if x_init is None:
        x_1 = np.zeros(n)
    else:
        x_1 = x_init.copy()

    x_2 = x_1.copy()
    x_3 = x_1.copy()
    
    # Compute step size if not provided
    if gamma is None:
        # Lipschitz constant of gradient of f(x) = 1/2||Ax - b||^2
        #L = np.linalg.norm(A.T @ A, 2) + L_error
        gamma = 1.0 / mu #gamma_relax * 0.99 / mu

    objectives_1 = []
    objectives_2 = []
    objectives_3 = []
    RE = []
    OBJ = [objective_elastic_net(x_1, A, b, lambda1, lambda2)]
    stepsize = [gamma]
    
    grad_B_1 = A.T @ (A @ x_1 - b)
    z_1 = 2.0 * x_1 - gamma * grad_B_1 - 2.0 * x_2 - gamma * np.sign(x_2)  #+ gamma * np.sign(x)
    z_2 = 2.0 * x_1 - z_1#-2.0 * x_1 + gamma * grad_B_1 + 2.0 * x_2 + 0.5 * gamma * np.sign(x_2)

    for k in range(max_iter):

        # l2^2 gradient step
        grad_B_2 = lambda2 * x_2
        # 1st l1 proximal step
        x_3_next = soft_threshold(x_1 + x_2 - 0.5 * gamma * grad_B_2 - 0.5 * z_2, 0.5 * gamma * 0.5 * lambda1)

        obj_3 = objective_elastic_net(x_3_next, A, b, lambda1, lambda2)
        objectives_3.append(obj_3)

        theta = 0.99 * (1.0 - 0.5 * gamma * mu)

        w_1 = z_1 - relax * theta * (x_1 - x_2)
        w_2 = z_2 - relax * theta * (x_1 - x_3_next)

        # nonneg proximal step
        x_1_next = proj_nonneg(0.5 * (w_1+w_2))

        obj_1 = objective_elastic_net(x_1_next, A, b, lambda1, lambda2)
        objectives_1.append(obj_1)

        #gamma_next = (1 - 2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip(np.linalg.norm(x_1_next)/(np.linalg.norm(x_1_next-w_1)+ 1e-10), 0.001, gamma_relax * 2.0 / mu))*gamma
        #gamma_hat = 0.5 * ( 1.0 + np.sqrt( 1.0 + 4/gamma**2 ) )
        #gamma_next = (1 - 2**(-(k+1)/100))*gamma + 2**(-(k+1)/100) * np.clip( gamma_hat * (1 - gamma) , 0.001, 2.0 / mu)
        #gamma_next = (1 - 2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip( np.linalg.norm(x_1_next)/np.linalg.norm(x_1_next-w_1), 0.001 * 2.0 / mu, 2.0 / mu))*gamma
        
        #s = x_1_next - x_1
        #r = A.T @ (A @ (x_1_next - x_1))
        
        # loss gradient step
        grad_B_1 = A.T @ (A @ x_1_next - b)
        
        #grad_B_1_z = A.T @ (0.5 * A @ w_1 - b)
        
        #if np.linalg.norm(grad_B_1) > 1e-3:
        #    gamma_next = (1 - 2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip( np.linalg.norm(s)**2 / np.dot(s,r), 0.001 * 2.0 / mu, 2.0 / mu))*gamma
        #else:
        #    gamma_next = (1 - 2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip( np.abs(np.dot(s,r))/np.linalg.norm(r)**2, 0.001 * 2.0 / mu, 2.0 / mu))*gamma
        
        #aux = np.linalg.norm*(x_1_next)/np.sqrt(np.linalg.norm(grad_B_1)**2 + 2.0 * np.dot(grad_B_1,x_1_next)) 
        
        aux = np.linalg.norm(x_1_next)/np.linalg.norm(x_1_next-w_1)
        
        gamma_next = (1 - 0.1/(k+1)**1.5)*gamma + 0.1/(k+1)**1.5 * np.clip( aux , 0.01/mu, 1.99/mu)
        #gamma_next = (1 - 2**(-(k+1)/100)*gamma + 2**(-(k+1)/100) * np.clip( (gamma*np.dot(grad_B_1_z, 0.5 * w_1) + np.dot(0.5*w_1 - ) )/()  , 0.001 * 2.0 / mu, 2.0 / mu))*gamma
        stepsize.append(gamma_next)    
        
        z_1_next = (gamma_next/gamma) * w_1 
        z_2_next = (gamma_next/gamma) * w_2 + 2.0 * (1.0 - gamma_next/gamma) * x_1_next

        
        # 2nd l2 proximal step
        x_2_next = soft_threshold(x_1_next - 0.5 * gamma * grad_B_1 - 0.5 * z_1_next, 0.5 * gamma * 0.5 * lambda1)

        obj_2 = objective_elastic_net(x_2_next, A, b, lambda1, lambda2)
        objectives_2.append(obj_2)
        
        # Check convergence
        rel_change = (np.linalg.norm(x_1_next - x_1) / (np.linalg.norm(x_1) + 1e-10) + np.linalg.norm(x_2_next - x_2) / (np.linalg.norm(x_2) + 1e-10) + np.linalg.norm(x_3_next - x_3) / (np.linalg.norm(x_3) + 1e-10))/3 # + np.linalg.norm(x_2_next - x_2) / (np.linalg.norm(x_2) + 1e-10) + np.linalg.norm(x_3_next - x_3) / (np.linalg.norm(x_3) + 1e-10))/3
        RE.append(rel_change)
        
        x_1 = x_1_next.copy()
        x_2 = x_2_next.copy()
        x_3 = x_3_next.copy()
        z_1 = z_1_next.copy()
        z_2 = z_2_next.copy()
        gamma = stepsize[-1]

        obj = (obj_1 + obj_2 + obj_3)/3
        OBJ.append(obj)

        if verbose and (k % 25 == 0 or k < 10):
            print(f"Iter {k:4d}: obj = {obj:.6e}, rel_change = {rel_change:.6e}")

        if rel_change < tol:
            if verbose:
                print(f"\nConverged after {k+1} iterations")
                print(f"obj = {obj:.6e}, rel_change = {rel_change:.6e}")
            return {
                'x_1': x_1_next,
                'x_2': x_2_next,
                'x_3': x_3_next,
                'rel_err': RE,
                'objectives': OBJ,
                'stepsize': stepsize,
                #'objectives_2': objectives_2,
                #'objectives_3': objectives_3,
                'iterations': k + 1,
                'converged': True
            }

    if verbose:
        print(f"\nReached maximum iterations ({max_iter})")
        print(f"obj = {obj:.6e}, rel_change = {rel_change:.6e}")

    return {
        'x_1': x_1,
        'x_2': x_2,
        'x_3': x_3,
        'rel_err': RE,
        'objectives': OBJ,
        'stepsize': stepsize,
        #'objectives_2': objectives_2,
        #'objectives_3': objectives_3,
        'iterations': max_iter,
        'converged': False
    }

def reloc_outward2(A, L, mu, b, lambda1, lambda2, gamma_relax, gamma=None, max_iter=1000,
                          tol=1e-4, x_init=None, verbose=True):
    
    #mu = np.max([L,lambda2])*np.linalg.norm(np.array([[-1, 1], [0, 1]]), ord=2)**2
    
    m, n = A.shape

    relax = 1 #lambda_k from KM iteration and thus the operator is averaged in (0,1)

    # Initialize
    if x_init is None:
        x_1 = np.zeros(n)
    else:
        x_1 = x_init.copy()

    x_2 = x_1.copy()
    x_3 = x_1.copy()
    
    # Compute step size if not provided
    if gamma is None:
        # Lipschitz constant of gradient of f(x) = 1/2||Ax - b||^2
        #L = np.linalg.norm(A.T @ A, 2) + L_error
        gamma = 1.0 / mu #gamma_relax * 0.99 / mu

    objectives_1 = []
    objectives_2 = []
    objectives_3 = []
    RE = []
    OBJ = [objective_elastic_net(x_1, A, b, lambda1, lambda2)]
    stepsize = [gamma]
    
    grad_B_1 = A.T @ (A @ x_1 - b)
    z_1 = 2.0 * x_1 - gamma * grad_B_1 - 2.0 * x_2 - gamma * np.sign(x_2)  #+ gamma * np.sign(x)
    z_2 = 2.0 * x_1 - z_1#-2.0 * x_1 + gamma * grad_B_1 + 2.0 * x_2 + 0.5 * gamma * np.sign(x_2)

    for k in range(max_iter):

        # l2^2 gradient step
        grad_B_2 = lambda2 * x_2
        # 1st l1 proximal step
        x_3_next = soft_threshold(x_1 + x_2 - 0.5 * gamma * grad_B_2 - 0.5 * z_2, 0.5 * gamma * 0.5 * lambda1)

        obj_3 = objective_elastic_net(x_3_next, A, b, lambda1, lambda2)
        objectives_3.append(obj_3)

        theta = 0.99 * (1.0 - 0.5 * gamma * mu)

        w_1 = z_1 - relax * theta * (x_1 - x_2)
        w_2 = z_2 - relax * theta * (x_1 - x_3_next)

        # nonneg proximal step
        x_1_next = proj_nonneg(0.5 * (w_1+w_2))

        obj_1 = objective_elastic_net(x_1_next, A, b, lambda1, lambda2)
        objectives_1.append(obj_1)

        #gamma_next = (1 - 2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip(np.linalg.norm(x_1_next)/(np.linalg.norm(x_1_next-w_1)+ 1e-10), 0.001, gamma_relax * 2.0 / mu))*gamma
        #gamma_hat = 0.5 * ( 1.0 + np.sqrt( 1.0 + 4/gamma**2 ) )
        #gamma_next = (1 - 2**(-(k+1)/100))*gamma + 2**(-(k+1)/100) * np.clip( gamma_hat * (1 - gamma) , 0.001, 2.0 / mu)
        #gamma_next = (1 - 2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip( np.linalg.norm(x_1_next)/np.linalg.norm(x_1_next-w_1), 0.001 * 2.0 / mu, 2.0 / mu))*gamma
        
        #s = x_1_next - x_1
        #r = A.T @ (A @ (x_1_next - x_1))
        
        # loss gradient step
        grad_B_1 = A.T @ (A @ x_1_next - b)
        
        #grad_B_1_z = A.T @ (0.5 * A @ w_1 - b)
        
        #if np.linalg.norm(grad_B_1) > 1e-3:
        #    gamma_next = (1 - 2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip( np.linalg.norm(s)**2 / np.dot(s,r), 0.001 * 2.0 / mu, 2.0 / mu))*gamma
        #else:
        #    gamma_next = (1 - 2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip( np.abs(np.dot(s,r))/np.linalg.norm(r)**2, 0.001 * 2.0 / mu, 2.0 / mu))*gamma
        
        #aux = np.linalg.norm*(x_1_next)/np.sqrt(np.linalg.norm(grad_B_1)**2 + 2.0 * np.dot(grad_B_1,x_1_next)) 
        
        aux = 1/(k+2)#np.linalg.norm(x_1_next)/np.linalg.norm(x_1_next-w_1)
        
        gamma_next = (1 - 0.1/(k+1)**1.5)*gamma + 0.1/(k+1)**1.5 * np.clip( aux , 0.01/mu, 1.99/mu)
        #gamma_next = (1 - 2**(-(k+1)/100)*gamma + 2**(-(k+1)/100) * np.clip( (gamma*np.dot(grad_B_1_z, 0.5 * w_1) + np.dot(0.5*w_1 - ) )/()  , 0.001 * 2.0 / mu, 2.0 / mu))*gamma
        stepsize.append(gamma_next)    
        
        z_1_next = (gamma_next/gamma) * w_1 
        z_2_next = (gamma_next/gamma) * w_2 + 2.0 * (1.0 - gamma_next/gamma) * x_1_next

        
        # 2nd l2 proximal step
        x_2_next = soft_threshold(x_1_next - 0.5 * gamma * grad_B_1 - 0.5 * z_1_next, 0.5 * gamma * 0.5 * lambda1)

        obj_2 = objective_elastic_net(x_2_next, A, b, lambda1, lambda2)
        objectives_2.append(obj_2)
        
        # Check convergence
        rel_change = (np.linalg.norm(x_1_next - x_1) / (np.linalg.norm(x_1) + 1e-10) + np.linalg.norm(x_2_next - x_2) / (np.linalg.norm(x_2) + 1e-10) + np.linalg.norm(x_3_next - x_3) / (np.linalg.norm(x_3) + 1e-10))/3 # + np.linalg.norm(x_2_next - x_2) / (np.linalg.norm(x_2) + 1e-10) + np.linalg.norm(x_3_next - x_3) / (np.linalg.norm(x_3) + 1e-10))/3
        RE.append(rel_change)
        
        x_1 = x_1_next.copy()
        x_2 = x_2_next.copy()
        x_3 = x_3_next.copy()
        z_1 = z_1_next.copy()
        z_2 = z_2_next.copy()
        gamma = stepsize[-1]

        obj = (obj_1 + obj_2 + obj_3)/3
        OBJ.append(obj)

        if verbose and (k % 25 == 0 or k < 10):
            print(f"Iter {k:4d}: obj = {obj:.6e}, rel_change = {rel_change:.6e}")

        if rel_change < tol:
            if verbose:
                print(f"\nConverged after {k+1} iterations")
                print(f"obj = {obj:.6e}, rel_change = {rel_change:.6e}")
            return {
                'x_1': x_1_next,
                'x_2': x_2_next,
                'x_3': x_3_next,
                'rel_err': RE,
                'objectives': OBJ,
                'stepsize': stepsize,
                #'objectives_2': objectives_2,
                #'objectives_3': objectives_3,
                'iterations': k + 1,
                'converged': True
            }

    if verbose:
        print(f"\nReached maximum iterations ({max_iter})")
        print(f"obj = {obj:.6e}, rel_change = {rel_change:.6e}")

    return {
        'x_1': x_1,
        'x_2': x_2,
        'x_3': x_3,
        'rel_err': RE,
        'objectives': OBJ,
        'stepsize': stepsize,
        #'objectives_2': objectives_2,
        #'objectives_3': objectives_3,
        'iterations': max_iter,
        'converged': False
    }

#%%

def sequential(A, L, mu, b, lambda1, lambda2, gamma_relax, gamma=None, max_iter=1000,
                          tol=1e-4, x_init=None, verbose=True):
    
    m, n = A.shape

    relax = 1 #lambda_k from KM iteration and thus the operator is averaged in (0,1)

    # Initialize
    if x_init is None:
        x_1 = np.zeros(n)
    else:
        x_1 = x_init.copy()

    x_2 = x_1.copy()
    x_3 = x_1.copy()
    
    # Compute step size if not provided
    if gamma is None:
        # Lipschitz constant of gradient of f(x) = 1/2||Ax - b||^2
        #L = np.linalg.norm(A.T @ A, 2) + L_error
        gamma = 1 / mu #gamma_relax * 0.99 / mu

    objectives_1 = []
    objectives_2 = []
    objectives_3 = []
    RE = []
    OBJ = [objective_elastic_net(x_1, A, b, lambda1, lambda2)]

    z_1 = 2.0 * x_1 #+ gamma * np.sign(x)
    grad_B_1 = A.T @ (A @ x_1 - b)
    z_2 = -2.0 * x_1 + gamma * grad_B_1 + z_1 + 2.0 * x_2 + gamma * np.sign(x_2)

    for k in range(max_iter):

        grad_B_2 = lambda2 * x_2
        x_3_next = soft_threshold(x_1 + x_2 - 0.5 * z_2 - 0.5 * gamma * grad_B_2, 0.5 * gamma * 0.5 * lambda1)

        obj_3 = objective_elastic_net(x_3_next, A, b, lambda1, lambda2)
        objectives_3.append(obj_3)

        theta = 0.99 * (1.0 - 0.5 * gamma * mu)

        w_1 = z_1 - relax * theta * (x_1 - x_2)
        w_2 = z_2 - relax * theta * (x_2 - x_3_next)

        x_1_next = proj_nonneg(0.5 * w_1)

        obj_1 = objective_elastic_net(x_1_next, A, b, lambda1, lambda2)
        objectives_1.append(obj_1)

        #gamma_next = (1 - 1/(k+1)**2)*gamma + (1/(k+1)**2)*np.clip(np.linalg.norm(x_1_next)/np.linalg.norm(x_1_next-w_1), 0.01, gamma_relax * 2.0 / mu)

        z_1_next = w_1 
        z_2_next = w_2

        grad_B_1 = A.T @ (A @ x_1_next - b)
        x_2_next = soft_threshold(x_1_next - 0.5 * gamma * grad_B_1 + 0.5 * (-z_1_next + z_2_next), 0.5 * gamma * 0.5 * lambda1)

        obj_2 = objective_elastic_net(x_2_next, A, b, lambda1, lambda2)
        objectives_2.append(obj_2)
        
        # Check convergence
        rel_change = np.sqrt(np.linalg.norm(x_1_next - x_1)**2 / (np.linalg.norm(x_1) + 1e-10)**2 + np.linalg.norm(x_2_next - x_2)**2 / (np.linalg.norm(x_2) + 1e-10)**2 + np.linalg.norm(x_3_next - x_3)**2 / (np.linalg.norm(x_3) + 1e-10)**2) # + np.linalg.norm(x_2_next - x_2) / (np.linalg.norm(x_2) + 1e-10) + np.linalg.norm(x_3_next - x_3) / (np.linalg.norm(x_3) + 1e-10))/3
        RE.append(rel_change)

        x_1 = x_1_next.copy()
        x_2 = x_2_next.copy()
        x_3 = x_3_next.copy()
        z_1 = z_1_next.copy()
        z_2 = z_2_next.copy()
        #gamma = gamma_next.copy()

        obj = (obj_1 + obj_2 + obj_3)/3
        OBJ.append(obj)

        if verbose and (k % 25 == 0 or k < 10):
            print(f"Iter {k:4d}: obj = {obj:.6e}, rel_change = {rel_change:.6e}")

        if rel_change < tol:
            if verbose:
                print(f"\nConverged after {k+1} iterations")
                print(f"obj = {obj:.6e}, rel_change = {rel_change:.6e}")
            return {
                'x_1': x_1_next,
                'x_2': x_2_next,
                'x_3': x_3_next,
                'rel_err': RE,
                'objectives': OBJ,
                #'objectives_2': objectives_2,
                #'objectives_3': objectives_3,
                'iterations': k + 1,
                'converged': True
            }

    if verbose:
        print(f"\nReached maximum iterations ({max_iter})")
        print(f"obj = {obj:.6e}, rel_change = {rel_change:.6e}")

    return {
        'x_1': x_1,
        'x_2': x_2,
        'x_3': x_3,
        'rel_err': RE,
        'objectives': OBJ,
        #'objectives_2': objectives_2,
        #'objectives_3': objectives_3,
        'iterations': max_iter,
        'converged': False
    }

def reloc_sequential(A, L, mu, b, lambda1, lambda2, gamma_relax, gamma=None, max_iter=1000,
                          tol=1e-4, x_init=None, verbose=True):
    
    #mu = np.max([L,lambda2])*np.linalg.norm(np.array([[-1, 1], [0, 1]]), ord=2)**2
    
    m, n = A.shape

    relax = 1 #lambda_k from KM iteration and thus the operator is averaged in (0,1)

    # Initialize
    if x_init is None:
        x_1 = np.zeros(n)
    else:
        x_1 = x_init.copy()

    x_2 = x_1.copy()
    x_3 = x_1.copy()
    
    # Compute step size if not provided
    if gamma is None:
        # Lipschitz constant of gradient of f(x) = 1/2||Ax - b||^2
        #L = np.linalg.norm(A.T @ A, 2) + L_error
        gamma = 1.0 / mu #gamma_relax * 0.99 / mu

    objectives_1 = []
    objectives_2 = []
    objectives_3 = []
    RE = []
    OBJ = [objective_elastic_net(x_1, A, b, lambda1, lambda2)]
    stepsize = [gamma]
    
    z_1 = 2.0 * x_1 #+ gamma * np.sign(x)
    grad_B_1 = A.T @ (A @ x_1 - b)
    z_2 = -2.0 * x_1 + gamma * grad_B_1 + z_1 + 2.0 * x_2 + gamma * np.sign(x_2)

    for k in range(max_iter):

        # l2^2 gradient step
        grad_B_2 = lambda2 * x_2
        # 1st l1 proximal step
        x_3_next = soft_threshold(x_1 + x_2 - 0.5 * z_2 - 0.5 * gamma * grad_B_2, 0.5 * gamma * 0.5 * lambda1)

        obj_3 = objective_elastic_net(x_3_next, A, b, lambda1, lambda2)
        objectives_3.append(obj_3)

        theta = 0.99 * (1.0 - 0.5 * gamma * mu)

        w_1 = z_1 - relax * theta * (x_1 - x_2)
        w_2 = z_2 - relax * theta * (x_2 - x_3_next)

        # nonneg proximal step
        x_1_next = proj_nonneg(0.5 * w_1)

        obj_1 = objective_elastic_net(x_1_next, A, b, lambda1, lambda2)
        objectives_1.append(obj_1)

        #gamma_next = (1 - 2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip(np.linalg.norm(x_1_next)/(np.linalg.norm(x_1_next-w_1)+ 1e-10), 0.001, gamma_relax * 2.0 / mu))*gamma
        #gamma_hat = 0.5 * ( 1.0 + np.sqrt( 1.0 + 4/gamma**2 ) )
        #gamma_next = (1 - 2**(-(k+1)/100))*gamma + 2**(-(k+1)/100) * np.clip( gamma_hat * (1 - gamma) , 0.001, 2.0 / mu)
        #gamma_next = (1 - 2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip( np.linalg.norm(x_1_next)/np.linalg.norm(x_1_next-w_1), 0.001 * 2.0 / mu, 2.0 / mu))*gamma
        
        #s = x_1_next - x_1
        #r = A.T @ (A @ (x_1_next - x_1))
        
        # loss gradient step
        grad_B_1 = A.T @ (A @ x_1_next - b)
        
        #grad_B_1_z = A.T @ (0.5 * A @ w_1 - b)
        
        #if np.linalg.norm(grad_B_1) > 1e-3:
        #    gamma_next = (1 - 2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip( np.linalg.norm(s)**2 / np.dot(s,r), 0.001 * 2.0 / mu, 2.0 / mu))*gamma
        #else:
        #    gamma_next = (1 - 2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip( np.abs(np.dot(s,r))/np.linalg.norm(r)**2, 0.001 * 2.0 / mu, 2.0 / mu))*gamma
        
        #aux = np.linalg.norm*(x_1_next)/np.sqrt(np.linalg.norm(grad_B_1)**2 + 2.0 * np.dot(grad_B_1,x_1_next)) 
        
        aux = np.linalg.norm(x_1_next)/np.linalg.norm(x_1_next-w_1)
        
        gamma_next = (1 - 0.1/(k+1)**1.5)*gamma + 0.1/(k+1)**1.5 * np.clip( aux , 0.01/mu, 1.99/mu)
        #gamma_next = (1 - 2**(-(k+1)/100)*gamma + 2**(-(k+1)/100) * np.clip( (gamma*np.dot(grad_B_1_z, 0.5 * w_1) + np.dot(0.5*w_1 - ) )/()  , 0.001 * 2.0 / mu, 2.0 / mu))*gamma
        stepsize.append(gamma_next)    
        
        z_1_next = (gamma_next/gamma) * w_1 + 2.0 * (1.0 - gamma_next/gamma) * x_1_next
        z_2_next =  z_1_next + (gamma_next/gamma) * (w_2-w_1) - 2.0 * (1.0 - gamma_next/gamma) * x_1_next

        
        # 2nd l2 proximal step
        x_2_next = soft_threshold(x_1_next - 0.5 * gamma * grad_B_1 + 0.5 * (-z_1_next+z_2_next), 0.5 * gamma * 0.5 * lambda1)

        obj_2 = objective_elastic_net(x_2_next, A, b, lambda1, lambda2)
        objectives_2.append(obj_2)
        
        # Check convergence
        rel_change = (np.linalg.norm(x_1_next - x_1) / (np.linalg.norm(x_1) + 1e-10) + np.linalg.norm(x_2_next - x_2) / (np.linalg.norm(x_2) + 1e-10) + np.linalg.norm(x_3_next - x_3) / (np.linalg.norm(x_3) + 1e-10))/3 # + np.linalg.norm(x_2_next - x_2) / (np.linalg.norm(x_2) + 1e-10) + np.linalg.norm(x_3_next - x_3) / (np.linalg.norm(x_3) + 1e-10))/3
        RE.append(rel_change)
        
        x_1 = x_1_next.copy()
        x_2 = x_2_next.copy()
        x_3 = x_3_next.copy()
        z_1 = z_1_next.copy()
        z_2 = z_2_next.copy()
        gamma = stepsize[-1]

        obj = (obj_1 + obj_2 + obj_3)/3
        OBJ.append(obj)

        if verbose and (k % 25 == 0 or k < 10):
            print(f"Iter {k:4d}: obj = {obj:.6e}, rel_change = {rel_change:.6e}")

        if rel_change < tol:
            if verbose:
                print(f"\nConverged after {k+1} iterations")
                print(f"obj = {obj:.6e}, rel_change = {rel_change:.6e}")
            return {
                'x_1': x_1_next,
                'x_2': x_2_next,
                'x_3': x_3_next,
                'rel_err': RE,
                'objectives': OBJ,
                'stepsize': stepsize,
                #'objectives_2': objectives_2,
                #'objectives_3': objectives_3,
                'iterations': k + 1,
                'converged': True
            }

    if verbose:
        print(f"\nReached maximum iterations ({max_iter})")
        print(f"obj = {obj:.6e}, rel_change = {rel_change:.6e}")

    return {
        'x_1': x_1,
        'x_2': x_2,
        'x_3': x_3,
        'rel_err': RE,
        'objectives': OBJ,
        'stepsize': stepsize,
        #'objectives_2': objectives_2,
        #'objectives_3': objectives_3,
        'iterations': max_iter,
        'converged': False
    }

def reloc_sequential2(A, L, mu, b, lambda1, lambda2, gamma_relax, gamma=None, max_iter=1000,
                          tol=1e-4, x_init=None, verbose=True):
    
    #mu = np.max([L,lambda2])*np.linalg.norm(np.array([[-1, 1], [0, 1]]), ord=2)**2
    
    m, n = A.shape

    relax = 1 #lambda_k from KM iteration and thus the operator is averaged in (0,1)

    # Initialize
    if x_init is None:
        x_1 = np.zeros(n)
    else:
        x_1 = x_init.copy()

    x_2 = x_1.copy()
    x_3 = x_1.copy()
    
    # Compute step size if not provided
    if gamma is None:
        # Lipschitz constant of gradient of f(x) = 1/2||Ax - b||^2
        #L = np.linalg.norm(A.T @ A, 2) + L_error
        gamma = 1.0 / mu #gamma_relax * 0.99 / mu

    objectives_1 = []
    objectives_2 = []
    objectives_3 = []
    RE = []
    OBJ = [objective_elastic_net(x_1, A, b, lambda1, lambda2)]
    stepsize = [gamma]
    
    z_1 = 2.0 * x_1 #+ gamma * np.sign(x)
    grad_B_1 = A.T @ (A @ x_1 - b)
    z_2 = -2.0 * x_1 + gamma * grad_B_1 + z_1 + 2.0 * x_2 + gamma * np.sign(x_2)

    for k in range(max_iter):

        # l2^2 gradient step
        grad_B_2 = lambda2 * x_2
        # 1st l1 proximal step
        x_3_next = soft_threshold(x_1 + x_2 - 0.5 * z_2 - 0.5 * gamma * grad_B_2, 0.5 * gamma * 0.5 * lambda1)

        obj_3 = objective_elastic_net(x_3_next, A, b, lambda1, lambda2)
        objectives_3.append(obj_3)

        theta = 0.99 * (1.0 - 0.5 * gamma * mu)

        w_1 = z_1 - relax * theta * (x_1 - x_2)
        w_2 = z_2 - relax * theta * (x_2 - x_3_next)

        # nonneg proximal step
        x_1_next = proj_nonneg(0.5 * w_1)

        obj_1 = objective_elastic_net(x_1_next, A, b, lambda1, lambda2)
        objectives_1.append(obj_1)

        #gamma_next = (1 - 2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip(np.linalg.norm(x_1_next)/(np.linalg.norm(x_1_next-w_1)+ 1e-10), 0.001, gamma_relax * 2.0 / mu))*gamma
        #gamma_hat = 0.5 * ( 1.0 + np.sqrt( 1.0 + 4/gamma**2 ) )
        #gamma_next = (1 - 2**(-(k+1)/100))*gamma + 2**(-(k+1)/100) * np.clip( gamma_hat * (1 - gamma) , 0.001, 2.0 / mu)
        #gamma_next = (1 - 2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip( np.linalg.norm(x_1_next)/np.linalg.norm(x_1_next-w_1), 0.001 * 2.0 / mu, 2.0 / mu))*gamma
        
        #s = x_1_next - x_1
        #r = A.T @ (A @ (x_1_next - x_1))
        
        # loss gradient step
        grad_B_1 = A.T @ (A @ x_1_next - b)
        
        #grad_B_1_z = A.T @ (0.5 * A @ w_1 - b)
        
        #if np.linalg.norm(grad_B_1) > 1e-3:
        #    gamma_next = (1 - 2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip( np.linalg.norm(s)**2 / np.dot(s,r), 0.001 * 2.0 / mu, 2.0 / mu))*gamma
        #else:
        #    gamma_next = (1 - 2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip( np.abs(np.dot(s,r))/np.linalg.norm(r)**2, 0.001 * 2.0 / mu, 2.0 / mu))*gamma
        
        #aux = np.linalg.norm*(x_1_next)/np.sqrt(np.linalg.norm(grad_B_1)**2 + 2.0 * np.dot(grad_B_1,x_1_next)) 
        
        aux = 1/(k+2) #np.linalg.norm(x_1_next)/np.linalg.norm(x_1_next-w_1)
        
        gamma_next = (1 - 0.1/(k+1)**1.5)*gamma + 0.1/(k+1)**1.5 * np.clip( aux , 0.01/mu, 1.99/mu)
        #gamma_next = (1 - 2**(-(k+1)/100)*gamma + 2**(-(k+1)/100) * np.clip( (gamma*np.dot(grad_B_1_z, 0.5 * w_1) + np.dot(0.5*w_1 - ) )/()  , 0.001 * 2.0 / mu, 2.0 / mu))*gamma
        stepsize.append(gamma_next)    
        
        z_1_next = (gamma_next/gamma) * w_1 + 2.0 * (1.0 - gamma_next/gamma) * x_1_next
        z_2_next =  z_1_next + (gamma_next/gamma) * (w_2-w_1) - 2.0 * (1.0 - gamma_next/gamma) * x_1_next

        
        # 2nd l2 proximal step
        x_2_next = soft_threshold(x_1_next - 0.5 * gamma * grad_B_1 + 0.5 * (-z_1_next+z_2_next), 0.5 * gamma * 0.5 * lambda1)

        obj_2 = objective_elastic_net(x_2_next, A, b, lambda1, lambda2)
        objectives_2.append(obj_2)
        
        # Check convergence
        rel_change = (np.linalg.norm(x_1_next - x_1) / (np.linalg.norm(x_1) + 1e-10) + np.linalg.norm(x_2_next - x_2) / (np.linalg.norm(x_2) + 1e-10) + np.linalg.norm(x_3_next - x_3) / (np.linalg.norm(x_3) + 1e-10))/3 # + np.linalg.norm(x_2_next - x_2) / (np.linalg.norm(x_2) + 1e-10) + np.linalg.norm(x_3_next - x_3) / (np.linalg.norm(x_3) + 1e-10))/3
        RE.append(rel_change)
        
        x_1 = x_1_next.copy()
        x_2 = x_2_next.copy()
        x_3 = x_3_next.copy()
        z_1 = z_1_next.copy()
        z_2 = z_2_next.copy()
        gamma = stepsize[-1]

        obj = (obj_1 + obj_2 + obj_3)/3
        OBJ.append(obj)

        if verbose and (k % 25 == 0 or k < 10):
            print(f"Iter {k:4d}: obj = {obj:.6e}, rel_change = {rel_change:.6e}")

        if rel_change < tol:
            if verbose:
                print(f"\nConverged after {k+1} iterations")
                print(f"obj = {obj:.6e}, rel_change = {rel_change:.6e}")
            return {
                'x_1': x_1_next,
                'x_2': x_2_next,
                'x_3': x_3_next,
                'rel_err': RE,
                'objectives': OBJ,
                'stepsize': stepsize,
                #'objectives_2': objectives_2,
                #'objectives_3': objectives_3,
                'iterations': k + 1,
                'converged': True
            }

    if verbose:
        print(f"\nReached maximum iterations ({max_iter})")
        print(f"obj = {obj:.6e}, rel_change = {rel_change:.6e}")

    return {
        'x_1': x_1,
        'x_2': x_2,
        'x_3': x_3,
        'rel_err': RE,
        'objectives': OBJ,
        'stepsize': stepsize,
        #'objectives_2': objectives_2,
        #'objectives_3': objectives_3,
        'iterations': max_iter,
        'converged': False
    }

#%%


def generate_synthetic_air_quality_data(n_samples, n_features, n_informative, noise_level):
    """
    Generate synthetic data similar to air quality dataset.
    
    Parameters:
    -----------
    n_samples : int
        Number of samples (hourly measurements)
    n_features : int
        Number of features (sensor readings)
    n_informative : int
        Number of features that actually influence the target
    noise_level : float
        Standard deviation of Gaussian noise
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    X : ndarray of shape (n_samples, n_features)
        Design matrix with nonnegative sensor readings
    y : ndarray of shape (n_samples,)
        Target vector (pollutant concentration)
    w_true : ndarray of shape (n_features,)
        True coefficients used to generate y
    """
    np.random.seed(31)
    
    # Generate nonnegative features (sensor readings are always >= 0)
    X = np.random.exponential(scale=2.0, size=(n_samples, n_features))
    
    # Add some correlation between features (sensors measuring related phenomena)
    for i in range(1, min(5, n_features)):
        X[:, i] = 0.7 * X[:, 0] + 0.3 * np.random.exponential(scale=2.0, size=n_samples)
    
    for i in range(n_features):
        X[:,i] = X[:,i]/np.linalg.norm(X[:,i]) 
    
    # True sparse nonnegative coefficients
    w_true = np.zeros(n_features)
    informative_idx = np.random.choice(n_features, n_informative, replace=False)
    w_true[informative_idx] = np.random.exponential(scale=1.0, size=n_informative)
    
    # Generate target with noise
    y = X @ w_true + noise_level * np.random.randn(n_samples)
    y = np.maximum(y, 0)  # Ensure nonnegative target
    
    return X, y, w_true

A, b, x_true = generate_synthetic_air_quality_data(n_samples=10000, n_features=25, n_informative=15, noise_level=0.1)

L = Lipshitz_constant(A)

def run_nonneg_elastic_net(A, L, mu_in, b, lambda1, lambda2,gamma_relax,x_tru):

  m, n = A.shape
  
  np.random.seed(31)
  x0 = x_true + np.random.rand(len(x_true),)

  print(f"\nProblem size: m={m}, n={n}")
  print(f"Regularization: lambda1={lambda1}, lambda2={lambda2}")
  print(f"True solution sparsity: {np.sum(x_tru != 0)}/{n}")

  # Solve using Davis-Yin
  print("\n" + "="*60)
  print("Running Four Operator Splitting: inward (gamma = 0.1/mu")
  print("="*60)
  result_1 = inward(A, L, mu_in, b, lambda1, lambda2,gamma_relax, gamma = 1.0/mu_in, max_iter=1000, tol=1e-8, x_init = x0 ,verbose=True)
  
  print("\n" + "="*60)
  print("Running Four Operator Splitting: inward (gamma = 1.0/mu")
  print("="*60)
  result_01 = inward(A, L, mu_in, b, lambda1, lambda2,gamma_relax, gamma = 0.1/mu_in, max_iter=1000, tol=1e-8, x_init = x0 ,verbose=True)
  
  print("\n" + "="*60)
  print("Running Four Operator Splitting: inward (gamma = 1.99/mu")
  print("="*60)
  result_199 = inward(A, L, mu_in, b, lambda1, lambda2,gamma_relax, gamma = 1.99/mu_in, max_iter=1000, tol=1e-8, x_init = x0 ,verbose=True)

  # Solve using relocated Davis-Yin: inward
  print("\n" + "="*60)
  print("Running Relocated Four Operator Splitting: inward (non-stat)")
  print("="*60)
  result_reloc = reloc_inward(A, L, mu_in, b, lambda1, lambda2,gamma_relax, max_iter=1000, tol=1e-8, x_init = x0 ,verbose=True)
  
  print("\n" + "="*60)
  print("Running Relocated Four Operator Splitting: inward (non-stat)")
  print("="*60)
  result_reloc2 = reloc_inward2(A, L, mu_in, b, lambda1, lambda2,gamma_relax, max_iter=1000, tol=1e-8, x_init = x0 ,verbose=True)
  
  return result_01, result_1, result_199, result_reloc, result_reloc2

def run_nonneg_elastic_net_out(A, L, mu_out, b, lambda1, lambda2,gamma_relax,x_tru):

  m, n = A.shape

  np.random.seed(31)
  x0 = x_true + np.random.rand(len(x_true),)

  print(f"\nProblem size: m={m}, n={n}")
  print(f"Regularization: lambda1={lambda1}, lambda2={lambda2}")
  print(f"True solution sparsity: {np.sum(x_tru != 0)}/{n}")

  # Solve using Davis-Yin
  print("\n" + "="*60)
  print("Running Four Operator Splitting: inward (gamma = 0.1/mu")
  print("="*60)
  result_1 = outward(A, L, mu_out, b, lambda1, lambda2,gamma_relax, gamma = 1.0/mu_out, max_iter=1000, tol=1e-8, x_init = x0 ,verbose=True)
  
  print("\n" + "="*60)
  print("Running Four Operator Splitting: inward (gamma = 1.0/mu")
  print("="*60)
  result_01 = outward(A, L, mu_out, b, lambda1, lambda2,gamma_relax, gamma = 0.1/mu_out, max_iter=1000, tol=1e-8, x_init = x0 ,verbose=True)
  
  print("\n" + "="*60)
  print("Running Four Operator Splitting: inward (gamma = 1.99/mu")
  print("="*60)
  result_199 = outward(A, L, mu_out, b, lambda1, lambda2,gamma_relax, gamma = 1.99/mu_out, max_iter=1000, tol=1e-8, x_init = x0 ,verbose=True)

  # Solve using relocated Davis-Yin: inward
  print("\n" + "="*60)
  print("Running Relocated Four Operator Splitting: inward (non-stat)")
  print("="*60)
  result_reloc = reloc_outward(A, L, mu_out, b, lambda1, lambda2,gamma_relax, max_iter=1000, tol=1e-8, x_init = x0 ,verbose=True)
  
  print("\n" + "="*60)
  print("Running Relocated Four Operator Splitting: inward (non-stat)")
  print("="*60)
  result_reloc2 = reloc_outward2(A, L, mu_out, b, lambda1, lambda2,gamma_relax, max_iter=1000, tol=1e-8, x_init = x0 ,verbose=True)
  
  return result_01, result_1, result_199, result_reloc, result_reloc2

def run_nonneg_elastic_net_seq(A, L, mu_seq, b, lambda1, lambda2,gamma_relax,x_tru):

  m, n = A.shape

  np.random.seed(31)
  x0 = x_true + np.random.rand(len(x_true),)

  print(f"\nProblem size: m={m}, n={n}")
  print(f"Regularization: lambda1={lambda1}, lambda2={lambda2}")
  print(f"True solution sparsity: {np.sum(x_tru != 0)}/{n}")

  # Solve using Davis-Yin
  print("\n" + "="*60)
  print("Running Four Operator Splitting: sequential (gamma = 0.1/mu")
  print("="*60)
  result_1 = sequential(A, L, mu_seq, b, lambda1, lambda2,gamma_relax, gamma = 1.0/mu_seq, max_iter=1000, tol=1e-8, x_init = x0 ,verbose=True)
  
  print("\n" + "="*60)
  print("Running Four Operator Splitting: sequential (gamma = 1.0/mu")
  print("="*60)
  result_01 = sequential(A, L, mu_seq, b, lambda1, lambda2,gamma_relax, gamma = 0.1/mu_seq, max_iter=1000, tol=1e-8, x_init = x0 ,verbose=True)
  
  print("\n" + "="*60)
  print("Running Four Operator Splitting: sequential (gamma = 1.99/mu")
  print("="*60)
  result_199 = sequential(A, L, mu_seq, b, lambda1, lambda2,gamma_relax, gamma = 1.99/mu_seq, max_iter=1000, tol=1e-8, x_init = x0 ,verbose=True)

  # Solve using relocated Davis-Yin: inward
  print("\n" + "="*60)
  print("Running Relocated Four Operator Splitting: sequential (non-stat)")
  print("="*60)
  result_reloc = reloc_sequential(A, L, mu_seq, b, lambda1, lambda2,gamma_relax, max_iter=1000, tol=1e-8, x_init = x0 ,verbose=True)
  
  print("\n" + "="*60)
  print("Running Relocated Four Operator Splitting: sequential (non-stat)")
  print("="*60)
  result_reloc2 = reloc_sequential2(A, L, mu_seq, b, lambda1, lambda2,gamma_relax, max_iter=1000, tol=1e-8, x_init = x0 ,verbose=True)
  
  return result_01, result_1, result_199, result_reloc, result_reloc2

lambda1 = 0.01  # L1 penalty
lambda2 = 0.01 #1 - lambda1  # L2 penalty
rho = 1.99 #gamma_relax

mu_inward = np.max([L,lambda2])*np.linalg.norm(np.array([[-1, 1], [0, 1]]), ord=2)**2
mu_outward = np.max([L,lambda2])*np.linalg.norm(np.array([[-1, 0], [0, -1]]), ord=2)**2
mu_seq = np.max([L,lambda2])**np.linalg.norm(np.array([[-1, 0], [0, -1]]), ord=2)**2

res_in_01, res_in_1, res_in_199, res_in_reloc, res_in_reloc2 = run_nonneg_elastic_net(A, L, mu_inward, b, lambda1, lambda2,rho,x_true)

#res_out_01, res_out_1, res_out_199, res_out_reloc, res_out_reloc2 = run_nonneg_elastic_net_out(A, L, mu_outward, b, lambda1, lambda2,rho,x_true)

print("True objective value:", objective_elastic_net(x_true, A, b, lambda1, lambda2))

#%%

############## inward ##############

############## relative error: iterates ##############

plt.figure(figsize=(10, 6))
plt.rcParams.update({'font.size': 25})

to_plot = res_in_reloc['rel_err'] #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
x = np.linspace(1, len(to_plot), num=len(to_plot))
plt.semilogy(x, to_plot, '-', linewidth=3, label = r'inward FPR') #non-stat #color='tab:blue',

to_plot = res_in_reloc2['rel_err'] #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
x = np.linspace(1, len(to_plot), num=len(to_plot))
#plt.semilogy(x, to_plot, ':', linewidth=3, label = r'FPR inward (Halp)') #color='tab:blue',

to_plot = res_in_01['rel_err'] #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
x = np.linspace(1, len(to_plot), num=len(to_plot))
plt.semilogy(x, to_plot, '--', linewidth=3, label = r'inward $0.1/\beta$') #color='tab:red',

to_plot = res_in_1['rel_err'] #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
x = np.linspace(1, len(to_plot), num=len(to_plot))
plt.semilogy(x, to_plot, '--', linewidth=3, label = r'inward $1.0/\beta$')

to_plot = res_in_199['rel_err'] #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
x = np.linspace(1, len(to_plot), num=len(to_plot))
plt.semilogy(x, to_plot, '--', linewidth=3, label = r'inward $1.99/\beta$')


plt.xlabel("Iteration", fontsize=23)
#plt.ylabel(r"Iterate residual", fontsize=23)
#ax.set_ylabel(r'$\|x_{n+1} - x_n\|/\|x_n\|$')
#plt.title(r'relative error 0.1')

plt.ylim((10**(-4.5),1))
plt.xlim(-1,1001)
plt.legend(fontsize=21)
plt.grid(True, which="both")
#plt.rcParams.update({'font.size': 16})#14.5})
plt.xticks(rotation=45)
plt.show()


############## relative error: objective ##############

plt.figure(figsize=(10, 6))
plt.rcParams.update({'font.size': 25})


aux = np.array(res_in_reloc['objectives']) #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
to_plot = np.abs(aux[1:] - aux[:-1])/aux[:-1]
x = np.linspace(1, len(to_plot), num=len(to_plot))
plt.semilogy(x, to_plot, '-', linewidth=3, label = r'inward FPR')

aux = np.array(res_in_reloc2['objectives']) #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
to_plot = np.abs(aux[1:] - aux[:-1])/aux[:-1]
x = np.linspace(1, len(to_plot), num=len(to_plot))
#plt.semilogy(x, to_plot, ':', linewidth=3, label = r'relocated inward (Halp)')

aux = np.array(res_in_01['objectives']) #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
to_plot = np.abs(aux[1:] - aux[:-1])/aux[:-1]
x = np.linspace(1, len(to_plot), num=len(to_plot))
plt.semilogy(x, to_plot, '--', linewidth=3, label = r'inward $0.1/\beta$')

aux = np.array(res_in_1['objectives']) #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
to_plot = np.abs(aux[1:] - aux[:-1])/aux[:-1]
x = np.linspace(1, len(to_plot), num=len(to_plot))
plt.semilogy(x, to_plot, '--', linewidth=3, label = r'inward $1.0/\beta$')

aux = np.array(res_in_199['objectives']) #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
to_plot = np.abs(aux[1:] - aux[:-1])/aux[:-1]
x = np.linspace(1, len(to_plot), num=len(to_plot))
plt.semilogy(x, to_plot, '--', linewidth=3, label = r'inward $1.99/\beta$')

plt.xlabel("Iteration", fontsize=23)
#plt.ylabel(r"Function values", fontsize=23)
#ax.set_ylabel(r'$\|x_{n+1} - x_n\|/\|x_n\|$')
plt.ylim(10**(-7.5),1)
plt.xlim(-1,1001)
#plt.title(r'function values')
plt.legend(fontsize=21)
plt.grid(True, which="both")
plt.tight_layout()
plt.show()

#%%

############## outward ##############

res_out_01, res_out_1, res_out_199, res_out_reloc, res_out_reloc2 = run_nonneg_elastic_net_out(A, L, mu_outward, b, lambda1, lambda2,rho,x_true)

print("True objective value:", objective_elastic_net(x_true, A, b, lambda1, lambda2))

#%%
############## relative error: iterates ##############

plt.figure(figsize=(10, 6))
plt.rcParams.update({'font.size': 25})

to_plot = res_out_reloc['rel_err'] #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
x = np.linspace(1, len(to_plot), num=len(to_plot))
plt.semilogy(x, to_plot, '-', linewidth=3, label = r'outward FPR') #color='tab:blue',

to_plot = res_out_reloc2['rel_err'] #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
x = np.linspace(1, len(to_plot), num=len(to_plot))
#plt.semilogy(x, to_plot, ':', linewidth=3, label = r'FPR outward (Halp)') #color='tab:blue',

to_plot = res_out_01['rel_err'] #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
x = np.linspace(1, len(to_plot), num=len(to_plot))
plt.semilogy(x, to_plot, '--', linewidth=3, label = r'outward $0.1/\beta$') #color='tab:red',

to_plot = res_out_1['rel_err'] #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
x = np.linspace(1, len(to_plot), num=len(to_plot))
plt.semilogy(x, to_plot, '--', linewidth=3, label = r'outward $1.0/\beta$')

to_plot = res_out_199['rel_err'] #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
x = np.linspace(1, len(to_plot), num=len(to_plot))
plt.semilogy(x, to_plot, '--', linewidth=3, label = r'outward $1.99/\beta$')


plt.xlabel("Iteration", fontsize=23)
#plt.ylabel(r"Iterate residual", fontsize=23)
#ax.set_ylabel(r'$\|x_{n+1} - x_n\|/\|x_n\|$')
#plt.title(r'relative error 0.1')
plt.ylim((10**(-4.5),1))
plt.xlim(-1,1001)
#plt.ylim(1e-9, 10)
plt.legend(fontsize=21)
plt.grid(True, which="both")
#plt.rcParams.update({'font.size': 16})#14.5})
plt.xticks(rotation=45)
plt.show()


############## relative error: objective ##############

plt.figure(figsize=(10, 6))
plt.rcParams.update({'font.size': 25})


aux = np.array(res_out_reloc['objectives']) #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
to_plot = np.abs(aux[1:] - aux[:-1])/aux[:-1]
x = np.linspace(1, len(to_plot), num=len(to_plot))
plt.semilogy(x, to_plot, '-', linewidth=3, label = r'outward FPR') #non-stat

aux = np.array(res_out_reloc2['objectives']) #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
to_plot = np.abs(aux[1:] - aux[:-1])/aux[:-1]
x = np.linspace(1, len(to_plot), num=len(to_plot))
#plt.semilogy(x, to_plot, ':', linewidth=3, label = r'FPR outward 2') #Halpern

aux = np.array(res_out_01['objectives']) #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
to_plot = np.abs(aux[1:] - aux[:-1])/aux[:-1]
x = np.linspace(1, len(to_plot), num=len(to_plot))
plt.semilogy(x, to_plot, '--', linewidth=3, label = r'outward $0.1/\beta$')

aux = np.array(res_out_1['objectives']) #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
to_plot = np.abs(aux[1:] - aux[:-1])/aux[:-1]
x = np.linspace(1, len(to_plot), num=len(to_plot))
plt.semilogy(x, to_plot, '--', linewidth=3, label = r'outward $1.0/\beta$')

aux = np.array(res_out_199['objectives']) #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
to_plot = np.abs(aux[1:] - aux[:-1])/aux[:-1]
x = np.linspace(1, len(to_plot), num=len(to_plot))
plt.semilogy(x, to_plot, '--', linewidth=3, label = r'outward $1.99/\beta$')

plt.xlabel("Iteration", fontsize=23)
#plt.ylabel(r"Function values", fontsize=23)
#ax.set_ylabel(r'$\|x_{n+1} - x_n\|/\|x_n\|$')
#plt.title(r'function values')
plt.ylim(10**(-7.5),1)
plt.xlim(-1,1001)
plt.legend(fontsize=21)
plt.grid(True, which="both")
plt.tight_layout()
plt.show()


#%%

############## sequential ##############

res_seq_01, res_seq_1, res_seq_199, res_seq_reloc, res_seq_reloc2 = run_nonneg_elastic_net_seq(A, L, mu_seq, b, lambda1, lambda2,rho,x_true)

############## relative error: iterates ##############

#%%
plt.figure(figsize=(10, 6))
plt.rcParams.update({'font.size': 25})

to_plot = res_seq_reloc['rel_err'] #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
x = np.linspace(1, len(to_plot), num=len(to_plot))
plt.semilogy(x, to_plot, '-', linewidth=3, label = r'FPR sequential') #non-stat #color='tab:blue',

to_plot = res_seq_reloc2['rel_err'] #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
x = np.linspace(1, len(to_plot), num=len(to_plot))
#plt.semilogy(x, to_plot, '-', linewidth=3, label = r'FPR sequential 2') #non-stat #color='tab:blue',

to_plot = res_seq_01['rel_err'] #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
x = np.linspace(1, len(to_plot), num=len(to_plot))
plt.semilogy(x, to_plot, '--', linewidth=3, label = r'sequential $0.1/\beta$') #color='tab:red',

to_plot = res_seq_1['rel_err'] #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
x = np.linspace(1, len(to_plot), num=len(to_plot))
plt.semilogy(x, to_plot, '--', linewidth=3, label = r'sequential $1.0/\beta$')

to_plot = res_seq_199['rel_err'] #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
x = np.linspace(1, len(to_plot), num=len(to_plot))
plt.semilogy(x, to_plot, '--', linewidth=3, label = r'sequential $1.99/\beta$')


plt.xlabel("Iteration", fontsize=23)
#plt.ylabel(r"Iterate residual", fontsize=23)
#ax.set_ylabel(r'$\|x_{n+1} - x_n\|/\|x_n\|$')
#plt.title(r'relative error 0.1')
plt.ylim((10**(-4.5),1))
plt.xlim(-1,1001)
#plt.ylim(1e-9, 10)
plt.legend(fontsize=21)
plt.grid(True, which="both")
#plt.rcParams.update({'font.size': 16})#14.5})
plt.xticks(rotation=45)
plt.show()


############## relative error: objective ##############

plt.figure(figsize=(10, 6))
plt.rcParams.update({'font.size': 22})


aux = np.array(res_seq_reloc['objectives']) #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
to_plot = np.abs(aux[1:] - aux[:-1])/aux[:-1]
x = np.linspace(1, len(to_plot), num=len(to_plot))
plt.semilogy(x, to_plot, '-', linewidth=3, label = r'FPR sequential') #non-stat

aux = np.array(res_seq_reloc2['objectives']) #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
to_plot = np.abs(aux[1:] - aux[:-1])/aux[:-1]
x = np.linspace(1, len(to_plot), num=len(to_plot))
#plt.semilogy(x, to_plot, '-', linewidth=3, label = r'FPR sequential 2') #Halpern

aux = np.array(res_seq_01['objectives']) #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
to_plot = np.abs(aux[1:] - aux[:-1])/aux[:-1]
x = np.linspace(1, len(to_plot), num=len(to_plot))
plt.semilogy(x, to_plot, '--', linewidth=3, label = r'sequential $0.1/\beta$')

aux = np.array(res_seq_1['objectives']) #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
to_plot = np.abs(aux[1:] - aux[:-1])/aux[:-1]
x = np.linspace(1, len(to_plot), num=len(to_plot))
plt.semilogy(x, to_plot, '--', linewidth=3, label = r'sequential $1.0/\beta$')

aux = np.array(res_seq_199['objectives']) #np.array(diff_outc[1:])/(np.array(diff_outc[:-1])+1)#diff_outc
to_plot = np.abs(aux[1:] - aux[:-1])/aux[:-1]
x = np.linspace(1, len(to_plot), num=len(to_plot))
plt.semilogy(x, to_plot, '--', linewidth=3, label = r'sequential $1.99/\beta$')

plt.xlabel("Iteration", fontsize=20)
#plt.ylabel(r"Function values", fontsize=20)
#ax.set_ylabel(r'$\|x_{n+1} - x_n\|/\|x_n\|$')
#plt.title(r'function values')
plt.ylim(10**(-7.5),1)
plt.xlim(-1,1001)
plt.legend(fontsize=18)
plt.grid(True, which="both")
plt.tight_layout()
plt.show()