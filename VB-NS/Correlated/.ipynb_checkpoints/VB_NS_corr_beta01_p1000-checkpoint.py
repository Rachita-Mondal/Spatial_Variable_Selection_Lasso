import numpy as np
import torch
import math
from scipy.optimize import minimize
from sklearn import linear_model
from torch.distributions.normal import Normal
from matplotlib import pyplot as plt
import time 
import argparse
import json


## Data loading
def read_data(fname):
    data=open(fname,'r')
    M=list()
    for line in data:
       m0=str.split(line,',')
       m0[-1]=str.split(m0[-1],'\n')[0]
       M.append([float(item) for item in m0])
    M=np.array(M)
    return M

def param_init(y, X, type,alpha=0.1):
    if type=='lasso':
        clf = linear_model.Lasso(alpha=alpha, fit_intercept=False, max_iter=10000)
        X0=np.array(X)
        y0=np.array(y)
        clf.fit(X0,y0)
        beta0=torch.tensor(clf.coef_)
    elif type=='ridge':
        clf = linear_model.Ridge(alpha=alpha, fit_intercept=False, max_iter=10000)
        X0=np.array(X)
        y0=np.array(y)
        clf.fit(X0,y0)
        beta0=torch.tensor(clf.coef_)
    return beta0

def entropy(x):
    eps = 1e-10
    x = torch.clamp(x, eps, 1 - eps)  # avoids log(0)
    return -x * torch.log2(x) - (1 - x) * torch.log2(1 - x)

def sigmoid(x):
    f=torch.nn.Sigmoid()
    x = torch.clamp(x, -32.0, 32.0)  # mimic the clipping from your function
    return f(x)

def gram_diag(X):
    return torch.norm(X, dim=0).pow(2)

class LaplaceObjFn:
    def __init__(self, coef_sq, coef_lin, lambda_):
        self.coef_sq = coef_sq.clone().detach().to(dtype=torch.float64) if isinstance(coef_sq, torch.Tensor) else torch.tensor(coef_sq, dtype=torch.float64)
        self.coef_lin = coef_lin.clone().detach().to(dtype=torch.float64) if isinstance(coef_lin, torch.Tensor) else torch.tensor(coef_lin, dtype=torch.float64)
        self.lambda_ = lambda_.clone().detach().to(dtype=torch.float64) if isinstance(lambda_, torch.Tensor) else torch.tensor(lambda_, dtype=torch.float64)
        
    def __call__(self, x):
        return self.evaluate_with_gradient(x)
    
    def evaluate_with_gradient(self, x):
        x = torch.tensor(x, dtype=torch.float64)
        mu = x[0]
        sigma = x[1]

        # Constants
        sqrt_half = torch.tensor(math.sqrt(0.5), dtype=torch.float64)
        two_sqrt_pi_inv = torch.tensor(2 / math.sqrt(math.pi), dtype=torch.float64)

        # Precompute terms
        mu_over_sigma = mu / sigma
        exp_term = self.lambda_ * sqrt_half * two_sqrt_pi_inv * torch.exp(-0.5 * mu_over_sigma ** 2)
        erf_term = self.lambda_ * torch.erf(sqrt_half * mu_over_sigma)

        # Gradient (manually computed)
        grad = torch.zeros_like(x)
        grad[0] = 2 * self.coef_sq * mu + erf_term + self.coef_lin
        grad[1] = 2 * self.coef_sq * sigma + exp_term - 1 / sigma

        # Objective function value
        obj = ((erf_term + self.coef_lin) * mu) + (self.coef_sq * (mu ** 2 + sigma ** 2)) - torch.log(torch.abs(sigma)) + (sigma * exp_term)

        return obj, grad

def fit_linear(X,y,mu,sigma,gamma,alpha,beta,lambda_,prior,max_iter,tol): #max_iter = epochs
    p= X.shape[1]
    old_entr = entropy(gamma)
    
    YX_vec = torch.matmul(y.T, X)
    half_diag = 0.5 * gram_diag(X)
    approx_mean = gamma * mu
    X_appm = torch.matmul(X, approx_mean)
    alpha = torch.tensor(alpha, dtype=torch.float32)
    beta = torch.tensor(beta, dtype=torch.float32)
    lambda_ = torch.tensor(lambda_, dtype=torch.float32)
    

    const_lodds = torch.log(alpha) - torch.log(beta) + 0.5
    if prior == "laplace":
        const_lodds += 0.5 * torch.log(torch.tensor(torch.pi)) + torch.log(lambda_) - 0.5 * torch.log(torch.tensor(2.0))
    elif prior == "gaussian":
        const_lodds -= torch.log(lambda_)
        sigma = 1 / torch.sqrt(2 * half_diag + 1 / lambda_**2)
        
    
    # Iteration loop
    for i in range(max_iter):
        # Coordinate update loop
        for k in range(mu.numel()):
            # The current update dimension
            j = update_order[k] 

            # Delete the j-th column from X * approx_mean
            X_appm -= approx_mean[j] * X[:, j]

            if prior == "laplace":
                # L-BFGS optimization
                x0 = torch.tensor([mu[j], sigma[j]], dtype=torch.float64)
                f = LaplaceObjFn(half_diag[j], torch.dot(X[:,j] , X_appm)-YX_vec[j], lambda_)
                result = minimize(f, x0, jac=True, method='L-BFGS-B')
                mu[j], sigma[j] = result.x

                # Update gamma
                gamma[j] = torch.sigmoid(const_lodds - result.fun)

            elif prior == "gaussian":
                # Update mu and gamma
                mu[j] = sigma[j]**2 * (YX_vec[j] - torch.dot(X[:, j], X_appm))
                gamma[j] = torch.sigmoid(const_lodds + torch.log(sigma[j]) +
                                         0.5 * (mu[j] / sigma[j])**2)

            # Add j-th column with updated values
            approx_mean[j] = gamma[j] * mu[j]
            X_appm += approx_mean[j] * X[:, j]
         

        # Check for convergence
        new_entr = entropy(gamma)
        if torch.norm(new_entr - old_entr, p=float('inf')) <= tol:
            break
        else:
            old_entr = new_entr

    return mu, sigma, gamma

######################################Start of Execution#########################################################################################

parser = argparse.ArgumentParser()
parser.add_argument('--path_options', type=json.loads, default={'invalue':'data','outvalue':'results_corr_beta21'},
                   help="optimize options")
parser.add_argument('--model_options', type=json.loads, default={'design':'corr', 't0':21,'p': 1000,'n':100},help="model options")
parser.add_argument('--hyper_options', type=json.loads, default={'prior_scale': 1, 'max_iter':1000, 'tol': 1e-5}, help="hyper options")
parser.add_argument('--iter_options', type=json.loads, default={'rep':0}, help="iter options")
args = parser.parse_args()

if __name__ == '__main__':
    path = '/mnt/home/mondalra/Spatial_Variable_Selection_Lasso/SparseVB/'
    path_in, path_out = path+args.path_options['invalue']+'/', path+args.path_options['outvalue']+'/'
    prior_scale, max_iter, tol = args.hyper_options['prior_scale'],args.hyper_options['max_iter'], args.hyper_options['tol'] 
    rep = args.iter_options['rep']
    design, t0, p, n = args.model_options['design'], args.model_options['t0'],args.model_options['p'],args.model_options['n']
    X= read_data(path_in+'X_NeurIPS_'+design+'_p'+str(p)+'_n'+str(n)+'.txt')
    X= torch.tensor(X)
    Ys= read_data(path_in+'Y_NeurIPS_'+design+'_beta'+str(t0)+'_p'+str(p)+'_n'+str(n)+'.txt')
    p= X.shape[1]
    n= X.shape[0]
    beta= read_data(path_in+'beta_'+str(t0)+'_NeurIPS_p'+str(p)+'.txt')
    beta=torch.tensor(beta[:,0])
    y=torch.tensor(Ys[:,rep])
    
    mu = param_init(y,X, 'ridge', alpha=0.01) # alpha
    mu = mu.type(torch.DoubleTensor)
    sigma = torch.ones(X.shape[1])
    
    mu_abs = torch.abs(mu[:p]) 
    update_order = torch.argsort(mu_abs, descending=True)
    update_order = update_order - 1
    
    coef = param_init(y,X, 'lasso', alpha=0.01)
    s_hat = torch.sum(coef != 0)
    gamma = np.full(p, s_hat / p)
    non_zero_indices = np.where(coef != 0)[0]
    gamma[non_zero_indices] = 1
    gamma = torch.tensor(gamma)
    
    a_0 = 1
    b_0 = p
    
    prior = "laplace"
    tic = time.time()
    mu , sigma, gamma = fit_linear(X,y,mu,sigma,gamma,a_0,b_0,prior_scale,prior,max_iter,tol)
    toc = time.time()
    Samples={}
    Samples['Time'] = toc-tic
    Samples['gamma']=gamma
    Samples['sigma']=sigma
    Samples['mu']=mu
    filename=path_out+'SparseVB_'+design+'_beta'+str(t0)+'_p'+str(p)+'_n'+str(n)+'_rep'+str(rep)+'.pt'
    torch.save(Samples, filename) 



    









