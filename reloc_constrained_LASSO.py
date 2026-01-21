# -*- coding: utf-8 -*-
"""
Created on Sun Nov 23 11:31:28 2025

@author: felipe-atenas
"""

print("\014")

import numpy as np
import matplotlib.pyplot as plt

from sklearn import linear_model

# ---------------------------------------------------------
#  Problem setup: LASSO + box constraint 
# ---------------------------------------------------------

np.random.seed(31)
n = 1500              # variable dimension
m = 750              # number of measurements

#A = np.random.randn(m, n)

epsilon = 0.8

# Generate a random matrix and take its thin SVD
X = np.random.randn(m, n)
U, _, Vt = np.linalg.svd(X, full_matrices=False)

# Prescribe singular values
singular_values = np.clip(epsilon * np.random.rand(m), a_min=0.001, a_max =None)

#mu_B = 2 * np.min(singular_values)**2

A = U @ np.diag(singular_values) @ Vt  # (400, 200)

# ---------------------------------------------------------
#  Lipschitz constant of smooth term
# ---------------------------------------------------------
L = np.linalg.eigvalsh(A.T @ A)[-1] #np.linalg.norm(A.T @ A, 2)
print("2/L =", 2.0/L)


# ---------------------------------------------------------
#  Least squares solution
# ---------------------------------------------------------
b = np.random.randn(m)
sol_tuple = np.linalg.lstsq(A, b)
x_true = sol_tuple[0]

plt.figure(figsize=(10, 6))
plt.plot(x_true, 'o')
plt.title("LSTQ solution", fontsize=22)
plt.tight_layout()
plt.show()


lam1 = 0.001        # weight for L1 norm
# ---------------------------------------------------------
#  Unconstrained LASSO solution
# ---------------------------------------------------------
clf = linear_model.Lasso(alpha=lam1)
clf.fit(A, b)
x_lasso = clf.coef_

plt.figure(figsize=(10, 6))
plt.plot(x_lasso, 'o')
plt.title("LASSO solution", fontsize=22)
plt.tight_layout()
plt.show()


#%%

# ---------------------------------------------------------
#  Proximal operators
# ---------------------------------------------------------

def prox_f(v, gamma):
    """Prox of lambda1 * |x| (soft thresholding)."""
    return np.sign(v) * np.maximum(np.abs(v) - gamma * lam1, 0)

def f_val(v):
    return lam1 * np.linalg.norm(v,1)

def prox_g(v, gamma):
    """Projection onto [-bound, bound]^n (box constraint)."""
    return np.clip(v, -bound, bound)

def grad_h(x):
    """Gradient of (1/2)||Ax - b||^2."""
    return A.T @ (A @ x - b)

def h_val(x):
    return 0.5 * np.linalg.norm(A @ x - b)**2

def obj_val(x):
    return f_val(x) + h_val(x)


# ---------------------------------------------------------
#  Convergence metric: relative residual
# ---------------------------------------------------------

def residual(x_new, x_old):
    """ Relative residual of iterate."""
    return np.linalg.norm(x_new - x_old) / (np.linalg.norm(x_old) + 1e-12)

def residual_fun(x_new, x_old):
    """ Relative residual of obj_value [no indicator]."""
    return np.abs(obj_val(x_new) - obj_val(x_old)) / (obj_val(x_old) + 1e-12)


# ---------------------------------------------------------
#  Three-operator splitting method 
# ---------------------------------------------------------

def run_algorithm(gamma0, z0, L, adaptive=True, K=200):
    """
    Arguments:
        gamma0   - initial stepsize
        adaptive - if True: variable stepsize,
                   if False: constant stepsize gamma0
        K        - number of iterations
    Returns:
        res_list - list of residuals
    """
    # Initialization
    #z = np.zeros(n)
    #np.random.seed(32)
    z = z0 #np.random.uniform(low=-1.0, high=1.0, size=n)
    gamma = gamma0
    x = prox_f(z, gamma)
    y_old = x.copy()

    res_list = []
    res_list_y = []
    res_fun = []
    res_fun_y = []
    gamma_list = [gamma0]
    prev_x = x.copy()
    #w_prev = x.copy()

    # Main loop
    for k in range(K):

        # Step 1: y_k = prox_g(2x_k - z_k - gamma ∇h(x_k))
        y = prox_g(2 * x - z - gamma * grad_h(x), gamma)

        # Step 2: w_k = z_k + y_k - x_k
        w = z + y - x

        # Step 3: x_{k+1} = prox_f(w_k)
        x_new = prox_f(w, gamma)

        # Track convergence residual
        res_list.append(residual(x_new, prev_x))
        res_list_y.append(residual(y, y_old))
        res_fun.append(residual_fun(x_new, prev_x)) #res_fun.append( 0.5 * ( residual_fun(x_new, prev_x) + residual_fun(y, y_old) ) )
        res_fun_y.append(residual_fun(y, y_old))
        
        if np.maximum(res_fun[-1],res_list[-1]) < 1e-8:
            return res_list, res_list_y, res_fun, res_fun_y, gamma_list, x, y
        
        prev_x = x_new.copy()

        # Step 4: update stepsize
        if adaptive:
            
            gamma = (1 - 0.5/(k+1)**(1.05))*gamma + 0.5/(k+1)**(1.05) * np.clip( np.linalg.norm(x_new)/(np.linalg.norm(w - x_new) + 1e-6) , 0.001 / L , 1.99 / L)
                       
            gamma_list.append(gamma)

        else:
            gamma = gamma0
        
        # Step 5: z_{k+1} = (γ_{k+1}/γ_k) w_k + (1 - γ_{k+1}/γ_k) x_{k+1}
        # NOTE: theoretical rule uses ratio gamma/gamma_old; here gamma0 plays role of previous γ
        z = (gamma / gamma0) * w + (1 - gamma / gamma0) * x_new

        # Move to next
        x = x_new.copy()
        y_old = y.copy()
        gamma0 = gamma + 0

    return res_list, res_list_y, res_fun, res_fun_y, gamma_list, x, y

def run_algorithm_reloc(gamma0, z0, L, frac, adaptive=True, K=200):
    """
    Arguments:
        gamma0   - initial stepsize
        adaptive - if True: variable stepsize,
                   if False: constant stepsize gamma0
        K        - number of iterations
    Returns:
        res_list - list of residuals
    """
    # Initialization
    z = z0 #np.zeros(n)
    gamma = gamma0
    x = prox_f(z, gamma)
    y_old = x.copy()

    res_list = []
    res_list_y = []
    res_fun = []
    res_fun_y = []
    gamma_list = [gamma0]
    prev_x = x.copy()
    #w_prev = x.copy()

    # Main loop
    for k in range(K):

        # Step 1: y_k = prox_g(2x_k - z_k - gamma ∇h(x_k))
        y = prox_g(2 * x - z - gamma * grad_h(x), gamma)

        # Step 2: w_k = z_k + y_k - x_k
        w = z + y - x

        # Step 3: x_{k+1} = prox_f(w_k)
        x_new = prox_f(w, gamma)

        # Track convergence residual
        res_list.append(residual(x_new, prev_x))
        res_list_y.append(residual(y, y_old))
        res_fun.append(residual_fun(x_new, prev_x)) #res_fun.append( 0.5 * ( residual_fun(x_new, prev_x) + residual_fun(y, y_old) ) )
        res_fun_y.append(residual_fun(y, y_old)) #res_fun.append( 0.5 * ( residual_fun(x_new, prev_x) + residual_fun(y, y_old) ) )
        
        if np.maximum(res_fun[-1],res_list[-1]) < 1e-8:
            return res_list, res_list_y, res_fun, res_fun_y, gamma_list, x

        prev_x = x_new.copy()
        # Step 4: update stepsize
        if adaptive:
           
            
            aux = np.linalg.norm(x_new)/(np.linalg.norm(x_new-w)+1e-12)
            
            #gamma =  (1-0.1/(k+1)**1.5)*gamma + 0.1/(k+1)**1.5 * np.clip(aux,0.01/L,1.99/L) #((1-0.1/(k+1)**1.5) + 0.1/(k+1)**1.5 * np.clip(aux,0.01/L,1.99/L))*gamma #(1-2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip(aux,0.1/L,1.9/L))*gamma
            gamma =  (1-0.1/(k+1)**1.25)*gamma + 0.1/(k+1)**1.25 * np.clip(aux,0.01/L,1.999/L) #((1-0.1/(k+1)**1.5) + 0.1/(k+1)**1.5 * np.clip(aux,0.01/L,1.99/L))*gamma #(1-2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip(aux,0.1/L,1.9/L))*gamma
            
            gamma_list.append(gamma)

        else:
            gamma = gamma0
        
        #gamma_list.append(gamma)
        # Step 5: z_{k+1} = (γ_{k+1}/γ_k) w_k + (1 - γ_{k+1}/γ_k) x_{k+1}
        # NOTE: theoretical rule uses ratio gamma/gamma_old; here gamma0 plays role of previous γ
        z = (gamma / gamma0) * w + (1 - gamma / gamma0) * x_new

        # Move to next
        x = x_new.copy()
        y_old = y.copy()
        gamma0 = gamma + 0

    return res_list, res_list_y, res_fun, res_fun_y, gamma_list, x

def run_algorithm_reloc2(gamma0, z0, L, frac, adaptive=True, K=200):
    """
    Arguments:
        gamma0   - initial stepsize
        adaptive - if True: BB-style adaptive stepsize,
                   if False: constant stepsize gamma0
        K        - number of iterations
    Returns:
        res_list - list of residuals
    """
    # Initialization
    z = z0 #np.zeros(n)
    gamma = gamma0
    x = prox_f(z, gamma)
    y_old = x.copy()

    res_list = []
    res_list_y = []
    res_fun = []
    res_fun_y = []
    gamma_list = [gamma0]
    prev_x = x.copy()
    #w_prev = x.copy()

    # Main loop
    for k in range(K):

        # Step 1: y_k = prox_g(2x_k - z_k - gamma ∇h(x_k))
        y = prox_g(2 * x - z - gamma * grad_h(x), gamma)

        # Step 2: w_k = z_k + y_k - x_k
        w = z + y - x

        # Step 3: x_{k+1} = prox_f(w_k)
        x_new = prox_f(w, gamma)

        # Track convergence residual
        res_list.append(residual(x_new, prev_x))
        res_list_y.append(residual(y, y_old))
        res_fun.append(residual_fun(x_new, prev_x)) #res_fun.append( 0.5 * ( residual_fun(x_new, prev_x) + residual_fun(y, y_old) ) )
        res_fun_y.append(residual_fun(y, y_old)) #res_fun.append( 0.5 * ( residual_fun(x_new, prev_x) + residual_fun(y, y_old) ) )
        
        if np.maximum(res_fun[-1],res_list[-1]) < 1e-8:
            return res_list, res_list_y, res_fun, res_fun_y, gamma_list, x
        
        prev_x = x_new.copy()

        # Step 4: update stepsize
        if adaptive:
                        
            aux = (-2 * gamma**2 * 0.5*(2-1.99)/L + np.sqrt(gamma**4 * (2-1.99)**2 /L**2 + 4 * gamma**2))/2
            
            #gamma =  (1-0.1/(k+1)**1.5)*gamma + 0.1/(k+1)**1.5 * np.clip(aux,0.01/L,1.99/L) #((1-0.1/(k+1)**1.5) + 0.1/(k+1)**1.5 * np.clip(aux,0.01/L,1.99/L))*gamma #(1-2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip(aux,0.1/L,1.9/L))*gamma
            gamma =  (1-0.1/(k+1)**1.25)*gamma + 0.1/(k+1)**1.25 * np.clip(aux,0.01/L,1.999/L) #((1-0.1/(k+1)**1.5) + 0.1/(k+1)**1.5 * np.clip(aux,0.01/L,1.99/L))*gamma #(1-2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip(aux,0.1/L,1.9/L))*gamma
            
            gamma_list.append(gamma)

        else:
            gamma = gamma0
        
        #gamma_list.append(gamma)
        # Step 5: z_{k+1} = (γ_{k+1}/γ_k) w_k + (1 - γ_{k+1}/γ_k) x_{k+1}
        # NOTE: theoretical rule uses ratio gamma/gamma_old; here gamma0 plays role of previous γ
        z = (gamma / gamma0) * w + (1 - gamma / gamma0) * x_new

        # Move to next
        x = x_new.copy()
        y_old = y.copy()
        gamma0 = gamma + 0

    return res_list, res_list_y, res_fun, res_fun_y, gamma_list, x

def run_algorithm_reloc3(gamma0, z0, L, frac, adaptive=True, K=200):
    """
    Arguments:
        gamma0   - initial stepsize
        adaptive - if True: variable stepsize,
                   if False: constant stepsize gamma0
        K        - number of iterations
    Returns:
        res_list - list of residuals
    """
    # Initialization
    z = z0 #np.zeros(n)
    gamma = gamma0
    x = prox_f(z, gamma)
    y_old = x.copy()

    res_list = []
    res_list_y = []
    res_fun = []
    res_fun_y = []
    gamma_list = [gamma0]
    prev_x = x.copy()
    #w_prev = x.copy()

    # Main loop
    for k in range(K):

        # Step 1: y_k = prox_g(2x_k - z_k - gamma ∇h(x_k))
        y = prox_g(2 * x - z - gamma * grad_h(x), gamma)

        # Step 2: w_k = z_k + y_k - x_k
        w = z + y - x

        # Step 3: x_{k+1} = prox_f(w_k)
        x_new = prox_f(w, gamma)

        # Track convergence residual
        res_list.append(residual(x_new, prev_x))
        res_list_y.append(residual(y, y_old))
        res_fun.append(residual_fun(x_new, prev_x)) #res_fun.append( 0.5 * ( residual_fun(x_new, prev_x) + residual_fun(y, y_old) ) )
        res_fun_y.append(residual_fun(y, y_old)) #res_fun.append( 0.5 * ( residual_fun(x_new, prev_x) + residual_fun(y, y_old) ) )
        
        if np.maximum(res_fun[-1],res_list[-1]) < 1e-8:
            return res_list, res_list_y, res_fun, res_fun_y, gamma_list, x
        
        prev_x = x_new.copy()

        # Step 4: update stepsize
        if adaptive:
                       
            aux = 1/(k+2)
            
            #gamma =  (1-0.1/(k+1)**1.5)*gamma + 0.1/(k+1)**1.5 * np.clip(aux,0.01/L,1.99/L) #((1-0.1/(k+1)**1.5) + 0.1/(k+1)**1.5 * np.clip(aux,0.01/L,1.99/L))*gamma #(1-2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip(aux,0.1/L,1.9/L))*gamma
            gamma =  (1-0.1/(k+1)**1.25 + 0.1/(k+1)**1.25 * np.clip(aux,0.01/L,1.999/L))*gamma #((1-0.1/(k+1)**1.5) + 0.1/(k+1)**1.5 * np.clip(aux,0.01/L,1.99/L))*gamma #(1-2**(-(k+1)/100) + 2**(-(k+1)/100) * np.clip(aux,0.1/L,1.9/L))*gamma
            
            gamma_list.append(gamma)
            # clamp for safety
            #gamma = max(min(gamma, 1.0), 1e-3)
        else:
            gamma = gamma0
        
        #gamma_list.append(gamma)
        # Step 5: z_{k+1} = (γ_{k+1}/γ_k) w_k + (1 - γ_{k+1}/γ_k) x_{k+1}
        # NOTE: theoretical rule uses ratio gamma/gamma_old; here gamma0 plays role of previous γ
        z = (gamma / gamma0) * w + (1 - gamma / gamma0) * x_new

        # Move to next
        x = x_new.copy()
        y_old = y.copy()
        gamma0 = gamma + 0
        
    return res_list, res_list_y, res_fun, res_fun_y, gamma_list, x

# ---------------------------------------------------------
#  Run two versions: adaptive stepsize vs constant stepsize
# ---------------------------------------------------------

K = 1000
gamma0 = 1/L
bound = 10
#np.random.seed(32)
z0 = np.clip(x_true, a_min=-bound, a_max=bound)#np.random.uniform(low=-bound, high=bound, size=n)

res_const, res_const_y, res_fx_const, res_fy_const, gamma_const, x_const, y_const = run_algorithm(1.0/L, z0, L, adaptive=False, K=K)

#res_const_1, res_const_y_1, res_fx_const_1, res_fy_const_1, gamma_const_1, x_1, y_1 = run_algorithm(gamma0, z0, L, adaptive=False, K=K)
res_const_6, res_const_y_6, res_fx_const_6, res_fy_const_6, gamma_const_6, x_6, y_6 = run_algorithm(0.1 / L, z0, L, adaptive=False, K=K)
res_const_2, res_const_y_2, res_fx_const_2, res_fy_const_2, gamma_const_2, x_2, y_2 = run_algorithm(0.5 / L, z0, L, adaptive=False, K=K)
#res_const_5, res_const_y_5, res_fx_const_5, res_fy_const_5, gamma_const_5, x_5, y_5 = run_algorithm(0.75 / L, z0, L, adaptive=False, K=K)
#res_const_7, res_const_y_7, res_fx_const_7, res_fy_const_7, gamma_const_7, x_7, y_7 = run_algorithm(1.25 / L, z0, L, adaptive=False, K=K)
res_const_3, res_const_y_3, res_fx_const_3, res_fy_const_3, gamma_const_3, x_3, y_3 = run_algorithm(1.5 /L, z0, L, adaptive=False, K=K)
#res_const_8, res_const_y_8, res_fx_const_8, res_fy_const_8, gamma_const_8, x_8, y_8 = run_algorithm(1.75 /L, z0, L, adaptive=False, K=K)
res_const_4, res_const_y_4, res_fx_const_4, res_fy_const_4, gamma_const_4, x_4, y_4 = run_algorithm(1.99 / L, z0, L, adaptive=False, K=K)
#res_const_9, res_const_y_9, res_fx_const_9, res_fy_const_9, gamma_const_9, x_9, y_9 = run_algorithm(2.1 / L, z0, L, adaptive=False, K=K)

res_reloc_1, res_reloc_y_1, res_fx_reloc_1, res_fy_reloc_1, gamma_reloc_1, x_reloc_1 = run_algorithm_reloc(gamma0, z0, L, 0.5, adaptive=True, K=K)
res_reloc_2, res_reloc_y_2, res_fx_reloc_2, res_fy_reloc_2, gamma_reloc_2, x_reloc_2 = run_algorithm_reloc2(gamma0, z0, L, 0.5, adaptive=True, K=K)
res_reloc_3, res_reloc_y_3, res_fx_reloc_3, res_fy_reloc_3, gamma_reloc_3, x_reloc_3 = run_algorithm_reloc3(gamma0, z0, L, 0.5, adaptive=True, K=K)
#res_reloc_1v2, res_f_reloc_1v2, gamma_reloc_1v2, x_reloc_1v2 = run_algorithm_reloc_2step(gamma0, L, 0.5, adaptive=True, K=K)


# ---------------------------------------------------------
#  Plot convergence
# ---------------------------------------------------------

#%%
plt.figure(figsize=(10, 6))
plt.semilogy(gamma_reloc_1)
plt.title("Stepsize v1", fontsize=22)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(x_reloc_1, 'o')
plt.title("reloc v1 solution", fontsize=22)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
plt.semilogy(gamma_reloc_2)
plt.title("Stepsize v2", fontsize=22)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(x_reloc_2, 'o')
plt.title("reloc v2 solution", fontsize=22)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
plt.semilogy(gamma_reloc_3)
plt.title("Stepsize v3", fontsize=22)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(x_reloc_3, 'o')
plt.title("reloc v3 solution", fontsize=22)
plt.tight_layout()
plt.show()



# ---------------------------------------------------------
#  Plot: f(x)
# ---------------------------------------------------------

plt.figure(figsize=(10, 6))
plt.rcParams.update({'font.size': 22})
# plt.semilogy(column_means, label="constant y", linewidth=3)
# plt.fill_between(np.linspace(1, K, K), column_means-error, column_means+error)
#plt.semilogy(res_fx_const_1[1:], '--', label="γ = const", linewidth=3)
plt.semilogy(res_fx_reloc_1[1:], label="FPR 1", linewidth=3)
plt.semilogy(res_fx_reloc_2[1:], label="FPR 2", linewidth=3)
plt.semilogy(res_fx_reloc_3[1:], label="FPR 3", linewidth=3)
#plt.semilogy(res_fx_reloc_1v2[1:], label="γ = reloc v2", linewidth=3)
plt.semilogy(res_fx_const_6[1:],'--', label="γ = 0.1/L", linewidth=3)
#plt.semilogy(res_fx_const_2[1:], '--', label="γ = 0.5/L", linewidth=3)
#plt.semilogy(res_fx_const_5[1:],'--', label="γ = 0.75/L", linewidth=3)
plt.semilogy(res_fx_const[1:], '--', label="γ = 1/L", linewidth=3)
#plt.semilogy(res_fx_const_7[1:], label="γ = 1.25/L", linewidth=3)
#plt.semilogy(res_fx_const_3[1:], '--', label="γ = 1.5/L", linewidth=3)
#plt.semilogy(res_fx_const_8[1:], label="γ = 1.75/L", linewidth=3)
plt.semilogy(res_fx_const_4[1:], '--', label="γ = 1.99/L", linewidth=3)
#plt.semilogy(res_fx_const_9[1:], '--', label="γ = 2.1/L", linewidth=3)

plt.xlabel("Iteration", fontsize=20)
plt.ylabel(r"$(f(x_{n+1}) - f(x_n))/f(x_n)$", fontsize=20)
#plt.title("Relative error", fontsize=22)
plt.grid(True, which="both", linestyle="--", linewidth=0.5)
plt.legend(bbox_to_anchor=(1.04, 0.5), loc="center left", borderaxespad=0)
plt.legend(fontsize=18)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
#  Plot: f(y)
# ---------------------------------------------------------

plt.figure(figsize=(10, 6))
plt.rcParams.update({'font.size': 22})
# plt.semilogy(column_means, label="constant y", linewidth=3)
# plt.fill_between(np.linspace(1, K, K), column_means-error, column_means+error)
#plt.semilogy(res_fy_const_1[1:], '--', label="γ = const", linewidth=3)
plt.semilogy(res_fy_reloc_1[1:], label="FPR 1", linewidth=3)
plt.semilogy(res_fy_reloc_2[1:], label="FPR 2", linewidth=3)
plt.semilogy(res_fy_reloc_3[1:], label="FPR 3", linewidth=3)
#plt.semilogy(res_fy_reloc_1v2[1:], label="γ = reloc v2", linewidth=3)
plt.semilogy(res_fy_const_6[1:],'--', label="γ = 0.1/L", linewidth=3)
#plt.semilogy(res_fy_const_2[1:], '--', label="γ = 0.5/L", linewidth=3)
#plt.semilogy(res_fy_const_5[1:], '--', label="γ = 0.75/L", linewidth=3)
plt.semilogy(res_fy_const[1:], '--', label="γ = 1/L", linewidth=3)
#plt.semilogy(res_fy_const_7[1:], label="γ = 1.25/L", linewidth=3)
#plt.semilogy(res_fy_const_3[1:], '--', label="γ = 1.5/L", linewidth=3)
#plt.semilogy(res_fy_const_8[1:], label="γ = 1.75/L", linewidth=3)
plt.semilogy(res_fy_const_4[1:], '--', label="γ = 1.99/L", linewidth=3)
#plt.semilogy(res_fy_const_9[1:], '--', label="γ = 2.1/L", linewidth=3)

plt.xlabel("Iteration", fontsize=20)
plt.ylabel(r"$(f(y_{n+1}) - f(y_n))/f(y_n)$", fontsize=20)
#plt.title("Relative error", fontsize=22)
plt.grid(True, which="both", linestyle="--", linewidth=0.5)
plt.legend(bbox_to_anchor=(1.04, 0.5), loc="center left", borderaxespad=0)
plt.legend(fontsize=18)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
#  Plot: x
# ---------------------------------------------------------

plt.figure(figsize=(10, 6))
plt.rcParams.update({'font.size': 22})
# plt.semilogy(column_means, label="constant y", linewidth=3)
# plt.fill_between(np.linspace(1, K, K), column_means-error, column_means+error)
#plt.semilogy(res_const_1[1:],'--', label="γ = const", linewidth=3)
plt.semilogy(res_reloc_1[1:], label="FPR 1", linewidth=3)
plt.semilogy(res_reloc_2[1:], label="FPR 2", linewidth=3)
plt.semilogy(res_reloc_3[1:], label="FPR 3", linewidth=3)
#plt.semilogy(res_reloc_1v2[2:], label="γ = reloc v2", linewidth=3)
plt.semilogy(res_const_6[1:],'--', label="γ = 0.1/L", linewidth=3)
#plt.semilogy(res_const_2[1:], '--', label="γ = 0.5/L", linewidth=3)
#plt.semilogy(res_const_5[1:], '--', label="γ = 0.75/L", linewidth=3)
plt.semilogy(res_const[1:], '--',label="γ = 1/L", linewidth=3)
#plt.semilogy(res_const_7[1:], label="γ = 1.25/L", linewidth=3)
#plt.semilogy(res_const_3[1:], '--', label="γ = 1.5/L", linewidth=3)
#plt.semilogy(res_const_8[1:], label="γ = 1.75/L", linewidth=3)
plt.semilogy(res_const_4[1:], '--', label="γ = 1.99/L", linewidth=3)
#plt.semilogy(res_const_9[1:], '--', label="γ = 2.1/L", linewidth=3)
plt.xlabel("Iteration", fontsize=20)
plt.ylabel(r"$\|x_{n+1} - x_n\|/\|x_n\|$", fontsize=20)
#plt.title("Relative error", fontsize=22)
plt.grid(True, which="both", linestyle="--", linewidth=0.5)
plt.legend(bbox_to_anchor=(1.04, 0.5), loc="center left", borderaxespad=0)
plt.legend(fontsize=18)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
#  Plot: y
# ---------------------------------------------------------

plt.figure(figsize=(10, 6))
plt.rcParams.update({'font.size': 22})
# plt.semilogy(column_means, label="constant y", linewidth=3)
# plt.fill_between(np.linspace(1, K, K), column_means-error, column_means+error)
#plt.semilogy(res_const_y_1[1:],'--', label="γ = const", linewidth=3)
plt.semilogy(res_reloc_y_1[1:], label="FPR 1", linewidth=3)
plt.semilogy(res_reloc_y_2[1:], label="FPR 2", linewidth=3)
plt.semilogy(res_reloc_y_3[1:], label="FPR 3", linewidth=3)
#plt.semilogy(res_reloc_1v2[2:], label="γ = reloc v2", linewidth=3)
plt.semilogy(res_const_y_6[1:],'--', label="γ = 0.1/L", linewidth=3)
#plt.semilogy(res_const_y_2[1:], '--', label="γ = 0.5/L", linewidth=3)
#plt.semilogy(res_const_y_5[1:], '--', label="γ = 0.75/L", linewidth=3)
plt.semilogy(res_const_y[1:], '--',label="γ = 1/L", linewidth=3)
#plt.semilogy(res_const_7[1:], label="γ = 1.25/L", linewidth=3)
#plt.semilogy(res_const_y_3[1:], '--', label="γ = 1.5/L", linewidth=3)
#plt.semilogy(res_const_8[1:], label="γ = 1.75/L", linewidth=3)
plt.semilogy(res_const_y_4[1:], '--', label="γ = 1.99/L", linewidth=3)
#plt.semilogy(res_const_y_9[1:], '--', label="γ = 2.1/L", linewidth=3)
plt.xlabel("Iteration", fontsize=20)
plt.ylabel(r"$\|y_{n+1} - y_n\|/\|y_n\|$", fontsize=20)
#plt.title("Relative error", fontsize=22)
plt.grid(True, which="both", linestyle="--", linewidth=0.5)
plt.legend(bbox_to_anchor=(1.04, 0.5), loc="center left", borderaxespad=0)
plt.legend(fontsize=18)
plt.tight_layout()
plt.show()

