import torch
import numpy as np

def pde_residual_real(model, x, c):
    """
    Residuo de la EDO real para c=0:
        u'' + 2*(1 - u²)*u = 0
    """
    x.requires_grad_(True)
    u = model(x)                     # (N, 1)
    
    du = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    d2u = torch.autograd.grad(du, x, torch.ones_like(du), create_graph=True)[0]
    
    R = d2u + 2 * (1 - u**2) * u
    return {'res': R, 'u': u}

def pde_residual_cartesian(model, x, c):
    """
    Residuo de la EDO compleja en cartesianas:
        u = u_re + i u_im
        R_re = d2u_re + 2*(1 - |u|²)*u_re + sqrt(2)*c*(1 - |u|²)*du_im
        R_im = d2u_im + 2*(1 - |u|²)*u_im - sqrt(2)*c*(1 - |u|²)*du_re
    """
    x.requires_grad_(True)
    u = model(x)
    u_re, u_im = u[:, 0:1], u[:, 1:2]
    
    du_re = torch.autograd.grad(u_re, x, torch.ones_like(u_re), create_graph=True)[0]
    du_im = torch.autograd.grad(u_im, x, torch.ones_like(u_im), create_graph=True)[0]
    d2u_re = torch.autograd.grad(du_re, x, torch.ones_like(du_re), create_graph=True)[0]
    d2u_im = torch.autograd.grad(du_im, x, torch.ones_like(du_im), create_graph=True)[0]
    
    mod2 = u_re**2 + u_im**2
    factor = np.sqrt(2) * c
    
    R_re = d2u_re + 2*(1 - mod2)*u_re + factor * (1 - mod2) * du_im
    R_im = d2u_im + 2*(1 - mod2)*u_im - factor * (1 - mod2) * du_re
    
    return {'re': R_re, 'im': R_im, 'mod2': mod2, 'u_re': u_re, 'u_im': u_im}

def pde_residual_polar(model, x, c):
    """
    Residuo de la EDO compleja en polares:
        u = R * exp(i*phi)
        R_re = d2R - R*(dphi)² + sqrt(2)*c*(1 - R²)*R*dphi + 2*(1 - R²)*R
        R_im = 2*dR*dphi + R*d2phi - sqrt(2)*c*(1 - R²)*dR
    """
    x.requires_grad_(True)
    out = model(x)
    R, phi = out[:, 0:1], out[:, 1:2]
    
    dR = torch.autograd.grad(R, x, torch.ones_like(R), create_graph=True)[0]
    dphi = torch.autograd.grad(phi, x, torch.ones_like(phi), create_graph=True)[0]
    d2R = torch.autograd.grad(dR, x, torch.ones_like(dR), create_graph=True)[0]
    d2phi = torch.autograd.grad(dphi, x, torch.ones_like(dphi), create_graph=True)[0]
    
    R2 = R**2
    factor = np.sqrt(2) * c
    
    R_re = d2R - R * dphi**2 + factor * (1 - R2) * R * dphi + 2 * (1 - R2) * R
    R_im = 2 * dR * dphi + R * d2phi - factor * (1 - R2) * dR
    
    return {'re': R_re, 'im': R_im, 'R': R, 'phi': phi, 'dR': dR, 'dphi': dphi}