import numpy as np
import torch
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

def kl_overall(gamma,mu,eta,yy,XXI,Xy,XXJI,lam,n,s):
    s=torch.tensor(s, dtype = torch.float64)
    phi=(1+gamma)/2
    sigma=torch.log(1+torch.exp(eta))
    norm = Normal(loc=0.0, scale=1.0)
    val1=torch.sum(torch.matmul(XXI,(mu**2+sigma**2)*phi))
    val2=torch.sum(Xy*phi*mu)
    val3=torch.sum(phi*mu*torch.matmul(XXJI,phi*mu))
    R1=yy+val1-2*val2+val3
    R2 = torch.sum((torch.sqrt(2/torch.pi)*sigma*torch.exp(-(mu**2/(2*(sigma**2)))))*phi)
    R3 = torch.sum((mu*(1-(2*norm.cdf(-(mu/sigma)))))*phi)
    R4 = torch.sum((torch.log(s**2 )+ torch.log(2/torch.pi) + torch.log(1/(lam**2)) + torch.log(1/(sigma**2)) - 1)*phi) 
    ## E(-log L(beta,sigma))
    V1=0.5*(1/(s**2))*R1+0.5*torch.log(s**2)*n
    ## E(q||p) beta
    V2 = lam*(1/s)*(R2+R3) + 0.5*R4
    ## E(q||p) sigma
    V3=-torch.log(s)
    return V1+V2+V3

# def grad_m_rho(gamma,mu,eta,yy,XXI,Xy,XXJI,lam,n,m,rho):
#     norm = Normal(loc=0.0, scale=1.0)
#     phi=(1+gamma)/2
#     s=torch.log(1+torch.exp(rho))
#     sigma=torch.log(1+torch.exp(eta))
#     f=torch.nn.Sigmoid()
#     val0=yy
#     val1=torch.sum(torch.matmul(XXI,(mu**2+sigma**2)*phi))
#     val2=torch.sum(Xy*phi*mu)
#     val3=torch.sum(phi*mu*torch.matmul(XXJI,phi*mu))
#     R1=val0+val1-2*val2+val3
#     R2 = torch.sum((torch.sqrt(torch.tensor(2)/torch.pi)*sigma*torch.exp(-(mu**2/(2*(sigma**2)))))*phi)
#     R3 = torch.sum((mu*(1-(2*norm.cdf(-(mu/sigma)))))*phi)
#     R4=torch.sum(phi)
#     dV1dm=-0.5*torch.exp(-m+s**2/2)*R1+0.5*n
#     dV2dm=-(0.5*lam*torch.exp(-(m/2)+(s**2/8))*(R2+R3))+0.5*R4
#     dm=dV1dm+dV2dm
#     dV1drho=0.5*s*torch.exp(-m+s**2/2)*R1
#     dV2drho=0.25*lam*s*torch.exp(-(m/2)+(s**2/8))*(R2+R3)
#     dV3drho=-1.0/s
#     drho=(dV1drho+dV2drho+dV3drho)*f(rho)
#     return dm, drho



def grad_mu(gamma,mu,eta,XXI,Xy,XXJI,lam,s):
    norm = Normal(loc=0.0, scale=1.0)
    phi=(1+gamma)/2
    s=torch.tensor(s, dtype = torch.float64)
    sigma = torch.log(1+torch.exp(eta))
    val1=torch.matmul(XXI,phi*mu)
    val2=Xy*phi
    val3=phi*torch.matmul(XXJI,phi*mu)
    R1 = val1 -val2 + val3
    dV1dmu = (1/(s**2))*R1
    R2 = -(torch.sqrt(torch.tensor(2)/torch.pi)*(mu/sigma)*torch.exp(-(mu**2/(2*(sigma**2)))))*phi
    R3 = (1 - (2*norm.cdf(-mu/sigma)))*phi
    R4 = (2*(mu/sigma)*torch.exp(norm.log_prob(-mu/sigma)))*phi
    dV2dmu = lam*(1/s)*(R2+R3+R4) 
    grad= dV1dmu + dV2dmu
    return grad

def grad_eta(gamma,mu,eta,XXI,lam,s):
    norm = Normal(loc=0.0, scale=1.0)
    phi=(1+gamma)/2
    s=torch.tensor(s, dtype = torch.float64)
    sigma=torch.log(1+torch.exp(eta))
    val1=torch.matmul(XXI,phi*sigma)
    R1 = torch.sqrt(torch.tensor(2)/torch.pi)*torch.exp(-(mu**2/(2*(sigma**2))))*phi
    R2 = (torch.sqrt(torch.tensor(2)/torch.pi)*(mu**2/sigma**2)*torch.exp(-(mu**2/(2*(sigma**2)))))*phi
    R3 = 2*(mu**2/sigma**2)*torch.exp(norm.log_prob(-mu/sigma))*phi
    dV1deta = (1/(s**2))*val1 
    dV2deta = (lam*(1/s)*(R1+R2-R3)) - (phi/sigma)
    f=torch.nn.Sigmoid()
    grad=(dV1deta + dV2deta)*f(eta)
    return grad
    
def gibbs_gamma(gamma,i,eta,mu,XXI,Xy,XXJI,B,a0,b0,lam,n,s):
    norm = Normal(loc=0.0, scale=1.0)
    phi=(1+gamma)/2
    s=torch.tensor(s, dtype = torch.float64)
    sigma=torch.log(1+torch.exp(eta))
    f=torch.nn.Sigmoid()
    val1=XXI[i,i]*(mu[i]**2+sigma[i]**2)
    val2=Xy[i]*mu[i]
    val3=torch.sum(XXJI[i,:]*(phi*mu))*mu[i]
    R1 = (val1 - 2*val2 + val3)*(1/(s**2))
    val4 = torch.sqrt(torch.tensor(2)/torch.pi)*sigma[i]*torch.exp(-(mu[i]**2)/(2*(sigma[i]**2)))
    val5 = mu[i]*(1-(2*norm.cdf(-mu[i]/sigma[i])))
    R2 = lam*(1/s)*(val4+val5)
    R3 = torch.log(s**2)+torch.log(torch.tensor(2)/torch.pi)+torch.log(torch.tensor(1)/(lam**2))+torch.log(torch.tensor(1)/(sigma[i]**2)) -1
    R4 = b0*torch.sum(B[i,:]*gamma)+a0
    grad = -0.5*R1 - R2 - 0.5*R3 + 2*R4
    return f(grad) 

def adam_adjusted(t,mt,vt,gt,epsilon,decay1,decay2):
    mt=decay1*mt+(1-decay1)*gt
    vt=decay2*vt+(1-decay2)*gt**2
    mt_hat=mt/(1-decay1**t)
    vt_hat=vt/(1-decay2**t)
    return mt, vt, mt_hat/(torch.sqrt(vt_hat)+epsilon)

def posterior_sampling(a0,b0,burnin=50):
    epochs =2*burnin
    #eta_ini = torch.log(torch.exp(torch.tensor(1))-1)*torch.ones((p,))
    eta_ini=torch.log(torch.exp(torch.tensor(0.127))-1)*torch.ones((p,))
    eta_ini=eta_ini.type(torch.DoubleTensor)
    # m_ini= 0.0 
    # rho_ini=torch.log(torch.exp(torch.tensor(0.127))-1)
    # coef = param_init(y,X, 'lasso', alpha=0.01)
    # s_hat = torch.sum(coef != 0)
    # prob_ini = np.full(p, s_hat / p)
    # non_zero_indices = np.where(coef != 0)[0]
    # prob_ini[non_zero_indices] = 1
    
    # gamma_ini=2*torch.bernoulli(torch.tensor(prob_ini))-1
    gamma_ini=2*torch.bernoulli(0.5*torch.ones((p,)))-1  
    gamma_ini=gamma_ini.type(torch.DoubleTensor)
    prob=torch.zeros((p,))
    prob=prob.type(torch.DoubleTensor)
    eta, gamma = eta_ini,gamma_ini
    Xy= torch.matmul(torch.transpose(X,0,1),y)
    yy=torch.sum(y*y)
    #mu_ini= param_init(y,X, 'ridge', alpha=0.01) 
    mu_ini = param_init(y,X, 'lasso', alpha=0.01) # alpha
    mu_ini=mu_ini.type(torch.DoubleTensor)
    mu = mu_ini
    mt_mu, vt_mu=torch.zeros((p,)),torch.zeros((p,))
    mt_eta, vt_eta=torch.zeros((p,)),torch.zeros((p,))
    # mt_m, vt_m=torch.tensor(0.0), torch.tensor(0.0)
    # mt_rho, vt_rho=torch.tensor(0.0), torch.tensor(0.0)
    decay1, decay2=torch.tensor(0.9), torch.tensor(0.999)
    gammaS=torch.zeros((epochs,p))
    #sigma2S=torch.zeros(epochs)
    beta0S=torch.zeros((epochs,p))
    for t in range(epochs):
#        kl=kl_overall(gamma,mu,eta,yy,XXI,Xy,XXJI,tau,n,m,rho)
#        supp_pred=np.where(np.array((gamma+1)/2)!=0)[0]
#        fs = set(supp_pred).difference(set(supp_true)) # false selection number
#        ns = set(supp_true).difference(set(supp_pred)) # negative selection number
#        print(kl.item(),len(fs),len(ns))
        gt_mu=grad_mu(gamma,mu,eta,XXI,Xy,XXJI,lam,s)
        mt_mu, vt_mu, gt_mu=adam_adjusted((t+1),mt_mu,vt_mu,gt_mu,epsilon,decay1,decay2)   
        mu=mu-lr*gt_mu
        gt_eta=grad_eta(gamma,mu,eta,XXI,lam,s)
        mt_eta, vt_eta, gt_eta=adam_adjusted((t+1),mt_eta,vt_eta,gt_eta,epsilon,decay1,decay2)
        eta=eta-lr*gt_eta
        sigma=torch.log(1+torch.exp(eta))
        # gt_m, gt_rho=grad_m_rho(gamma,mu,eta,yy,XXI,Xy,XXJI,lam,n,m,rho)
        # mt_m, vt_m, gt_m=adam_adjusted((t+1),mt_m,vt_m,gt_m,epsilon,decay1,decay2)   
        # m=m-lr*gt_m
        # mt_rho, vt_rho, gt_rho=adam_adjusted((t+1),mt_rho,vt_rho,gt_rho,epsilon,decay1,decay2)   
        # rho=rho-lr*gt_rho
        
        for i in range(p):
            prob[i]=gibbs_gamma(gamma,i,eta,mu,XXI,Xy,XXJI,B,a0,b0,lam,n,s)
            gamma[i]=2*torch.bernoulli(prob[i])-1
        gammaS[t,:]=gamma
        beta0S[t,:]=torch.normal(mean=mu,std=sigma)
        #sigma2S[t]=torch.exp(torch.normal(mean=m,std=s))
        if (t+1)%10 == 0:
            print(t)        
    return gammaS, beta0S


######################################End of Coding################################################################################################

######################################Start of Execution#########################################################################################
parser = argparse.ArgumentParser()
parser.add_argument('--path_options', type=json.loads, default={'invalue':'data','outvalue':'results_indep_beta168'},
                   help="optimize options")
parser.add_argument('--model_options', type=json.loads, default={'design':'indep', 't0':168,'p': 2000,'n':100},help="model options")
parser.add_argument('--hyper_options', type=json.loads, default={'lam': 1,'s': 1, 'burn_in':1000}, help="hyper options")
parser.add_argument('--iter_options', type=json.loads, default={'rep':0}, help="iter options")
args = parser.parse_args()

if __name__ == '__main__':
    path = '../Spatial_Variable_Selection/'
    path_in, path_out = path+args.path_options['invalue']+'/', path+args.path_options['outvalue']+'/'
    lam, s, burn_in= args.hyper_options['lam'], args.hyper_options['s'], args.hyper_options['burn_in'] 
    rep = args.iter_options['rep']
    design, t0, p, n = args.model_options['design'], args.model_options['t0'],args.model_options['p'],args.model_options['n']
    X= read_data(path_in+'X_NeurIPS_'+design+'_p'+str(p)+'_n'+str(n)+'.txt')
    X= torch.tensor(X)
    Ys= read_data(path_in+'Y_NeurIPS_'+design+'_beta'+str(t0)+'_p'+str(p)+'_n'+str(n)+'.txt')
    p= X.shape[1]
    n= X.shape[0]
    
    beta= read_data(path_in+'beta_'+str(t0)+'_NeurIPS_p'+str(p)+'.txt')
    beta=torch.tensor(beta[:,0])
    B= read_data(path_in+'Coupling_matrix_NeurIPS_p'+str(p)+'.txt')
    B= torch.tensor(B)
    print(torch.sum(X**2).item(),torch.sum(beta**2).item(), torch.sum(B**2).item())
    np.random.seed(1)
    torch.manual_seed(1)
    d=2
    lr, epsilon = 1e-3, torch.tensor(1e-8) 
    I=torch.eye(p)
    J=torch.ones((p,p))
    XX= torch.matmul(torch.transpose(X,0,1),X)
    XXI=XX*I
    XXJI=XX*(J-I)
    I=torch.eye(p)
    J=torch.ones((p,p))
    for w1 in [1,5,7]:
        r = torch.sqrt(torch.tensor(1)/ torch.tensor(p))
        w0= r*w1 + 1 - r
        a= np.log(r/(w0**2)) 
        b= np.log(w1*w0)
        a0= 0.5*a + 0.25*d*b # - 1.7533 / -1.0052 / - 0.863
        b0= 0.25*b # 0.0 / 0.4307 / 0.528
        print(a0, b0, lam)
        y=torch.tensor(Ys[:,rep])
        print(rep, torch.sum(y**2).item())
        tic = time.time()
        gammaS,beta0S = posterior_sampling(a0=a0,b0=b0,burnin=burn_in) 
        toc = time.time() 
        phiS=(gammaS+1)/2 
        betaS=phiS*beta0S
        Samples={}
        Samples['Time'] = toc - tic
        Samples['Gamma']=phiS
        Samples['Beta']=betaS
        filename=path_out+'VI_lasso_'+design+'_beta'+str(t0)+'_p'+str(p)+'_n'+str(n)+'_w'+str(w1)+'_rep'+str(rep)+'.pt'
        torch.save(Samples, filename) 
























