import torch

class RealLoss:
    """Pérdida para la EDO real (c=0) con condiciones de contorno fuertes."""
    def __init__(self, pde_fn, L, device, weights=None):
        self.pde_fn = pde_fn
        self.L = L
        self.device = device
        if weights is None:
            self.weights = {
                'pde': 1.0,
                'asy': 1.0,
                'dirichlet': 1.0,
                'neumann': 1.0,
                'phase': 1.0,
                'deriv': 1.0
            }
        else:
            self.weights = weights

    def compute_loss(self, model, x, c):
        res = self.pde_fn(model, x, c)
        Lpde = torch.mean(res['res']**2)
        u = res['u']
        
        # 1. Asintótica suave
        mask = (torch.abs(x) > self.L * 0.8)
        if torch.any(mask):
            Lasy = torch.mean((u[mask]**2 - 1)**2)
        else:
            Lasy = torch.tensor(0.0, device=self.device)
        
        # 2. Condiciones de contorno en los bordes
        xL = torch.tensor([[self.L], [-self.L]], device=self.device, requires_grad=True)
        uL = model(xL)
        u_plus, u_minus = uL[0], uL[1]
        L_dirichlet = (u_plus - 1.0)**2 + (u_minus + 1.0)**2
        
        duL = torch.autograd.grad(uL, xL, torch.ones_like(uL), create_graph=True)[0]
        du_plus, du_minus = duL[0], duL[1]
        L_neumann = du_plus**2 + du_minus**2
        
        # 3. Gauge de fase: u(0)=0
        x0 = torch.tensor([[0.0]], device=self.device, requires_grad=True)
        u0 = model(x0)
        Lphase = u0**2
        
        # 4. Gauge de traslación: u'(0)=1
        du0 = torch.autograd.grad(u0, x0, torch.ones_like(u0), create_graph=True)[0]
        Lderiv = (du0 - 1.0)**2
        
        components = {
            'pde': Lpde,
            'asy': Lasy,
            'dirichlet': L_dirichlet,
            'neumann': L_neumann,
            'phase': Lphase,
            'deriv': Lderiv
        }
        
        total = sum(self.weights[key] * components[key] for key in components)
        return total, Lpde, {k: v.item() for k, v in components.items()}


class CartesianLoss:
    """Pérdida en coordenadas cartesianas (cualquier c) - con pesos dinámicos."""
    def __init__(self, pde_fn, L, device, weights=None):
        self.pde_fn = pde_fn
        self.L = L
        self.device = device
        if weights is None:
            self.weights = {
                'pde': 1.0,
                'inf': 1.0,
                'phase': 1.0,
                'center': 1.0,
                'extra': 1.0,      # componente global para extra_loss
                'neumann': 1.0
            }
        else:
            self.weights = weights

    def compute_loss(self, model, x, c):
        res = self.pde_fn(model, x, c)
        Lpde = torch.mean(res['re']**2 + res['im']**2)
        
        # Asintótica: |u|² -> 1 en bordes
        mask = (torch.abs(x) > self.L * 0.8)
        if torch.any(mask):
            Linf = torch.mean((res['mod2'][mask] - 1)**2)
        else:
            Linf = torch.tensor(0.0, device=self.device)
        
        # Punto central
        x0 = torch.tensor([[0.0]], device=self.device, requires_grad=True)
        u0 = model(x0)
        u0_re, u0_im = u0[:, 0:1], u0[:, 1:2]
        
        # Gauge de fase: Im(u(0)) = 0
        Lphase = u0_im**2
        
        # Gauge de traslación: ∂|u|²/∂x = 0 en 0
        mod0 = u0_re**2 + u0_im**2
        dmod0 = torch.autograd.grad(mod0, x0, torch.ones_like(mod0), create_graph=True)[0]
        Lcenter = dmod0**2
        
        # Condiciones de derivada según c (con inversos)
        du0_re = torch.autograd.grad(u0_re, x0, torch.ones_like(u0_re), create_graph=True)[0]
        du0_im = torch.autograd.grad(u0_im, x0, torch.ones_like(u0_im), create_graph=True)[0]
        
        if c == 0:
            Lreal_deriv = 1.0 / (du0_re**2 + 1e-6)
            Limag_deriv = du0_im**2
            extra_loss = 1e-5 * Lreal_deriv + 0.1 * Limag_deriv
        else:
            Lreal_deriv = du0_re**2
            Limag_deriv = 1.0 / (du0_im**2 + 1e-6)
            extra_loss = 0.1 * Lreal_deriv + 1e-6 * Limag_deriv
        
        # Condiciones de Neumann en los bordes
        xL = torch.tensor([[self.L], [-self.L]], device=self.device, requires_grad=True)
        uL = model(xL)
        u_re_L, u_im_L = uL[:, 0:1], uL[:, 1:2]
        du_re_L = torch.autograd.grad(u_re_L, xL, torch.ones_like(u_re_L), create_graph=True)[0]
        du_im_L = torch.autograd.grad(u_im_L, xL, torch.ones_like(u_im_L), create_graph=True)[0]
        L_neumann = torch.mean(du_re_L**2 + du_im_L**2)
        
        components = {
            'pde': Lpde,
            'inf': Linf,
            'phase': Lphase,
            'center': Lcenter,
            'extra': extra_loss,
            'neumann': L_neumann
        }
        
        total = sum(self.weights[key] * components[key] for key in components)
        return total, Lpde, {k: v.item() for k, v in components.items()}


class PolarLoss:
    """Pérdida en coordenadas polares (solo c>0) - con pesos dinámicos."""
    def __init__(self, pde_fn, L, device, weights=None):
        self.pde_fn = pde_fn
        self.L = L
        self.device = device
        if weights is None:
            self.weights = {
                'pde': 1.0,
                'asy': 1.0,
                'bord': 1.0,
                'sym': 1.0,
                'center': 1.0,
                'phase': 1.0,
                'phi_deriv': 1.0
            }
        else:
            self.weights = weights

    def compute_loss(self, model, x, c):
        res = self.pde_fn(model, x, c)
        R, phi, dR, dphi = res['R'], res['phi'], res['dR'], res['dphi']
        Lpde = torch.mean(res['re']**2 + res['im']**2)
        
        # Asintótica: R -> 1 en bordes
        mask = (torch.abs(x) > self.L * 0.8)
        if torch.any(mask):
            Lasy = torch.mean((R[mask] - 1)**2)
        else:
            Lasy = torch.tensor(0.0, device=self.device)
        
        # Bordes planos: R'=0, phi'=0 en x=±L
        xL = torch.tensor([[self.L], [-self.L]], device=self.device, requires_grad=True)
        outL = model(xL)
        RL, phiL = outL[:, 0:1], outL[:, 1:2]
        dRL = torch.autograd.grad(RL, xL, torch.ones_like(RL), create_graph=True)[0]
        dphiL = torch.autograd.grad(phiL, xL, torch.ones_like(phiL), create_graph=True)[0]
        Lbord = torch.mean(dRL**2 + dphiL**2)
        
        # Simetrías: R par, phi impar
        out_neg = model(-x)
        R_neg, phi_neg = out_neg[:, 0:1], out_neg[:, 1:2]
        Lsym = torch.mean((R - R_neg)**2 + (phi + phi_neg)**2)
        
        # Centrado: R'(0)=0
        x0 = torch.tensor([[0.0]], device=self.device, requires_grad=True)
        out0 = model(x0)
        R0 = out0[:, 0:1]
        R2_0 = R0**2
        dR2_0 = torch.autograd.grad(R2_0, x0, torch.ones_like(R2_0), create_graph=True)[0]
        Lcenter = dR2_0**2
        
        # Fase en el centro: phi(0)=0
        Lphase = out0[:, 1:2]**2
        
        # Derivada de phi en centro ≠ 0
        dphi0 = torch.autograd.grad(out0[:, 1:2], x0, torch.ones_like(out0[:, 1:2]), create_graph=True)[0]
        Lphi_deriv = torch.exp(-dphi0**2) if c > 0 else torch.tensor(0.0, device=self.device)
        
        components = {
            'pde': Lpde,
            'asy': Lasy,
            'bord': Lbord,
            'sym': Lsym,
            'center': Lcenter,
            'phase': Lphase,
            'phi_deriv': Lphi_deriv
        }
        
        total = sum(self.weights[key] * components[key] for key in components)
        return total, Lpde, {k: v.item() for k, v in components.items()}