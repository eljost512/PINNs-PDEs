import torch
import torch.nn as nn

# ============================================================
# RED BASE MLP
# ============================================================
class MLP(nn.Module):
    def __init__(self, hidden_layers=4, hidden_units=50, out_dim=2):
        super(MLP, self).__init__()
        layers = [nn.Linear(1, hidden_units), nn.Tanh()]
        for _ in range(hidden_layers - 1):
            layers += [nn.Linear(hidden_units, hidden_units), nn.Tanh()]
        layers += [nn.Linear(hidden_units, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

# ============================================================
# RED REAL (EDO escalar, c=0)
# ============================================================
class RealPINN(nn.Module):
    """Salida: u(x) (escalar) para la EDO real"""
    def __init__(self, hidden_layers=4, hidden_units=50):
        super(RealPINN, self).__init__()
        self.net = MLP(hidden_layers=hidden_layers, hidden_units=hidden_units, out_dim=1)

    def forward(self, x):
        return self.net(x)

# ============================================================
# RED CARTESIANA (u_re, u_im)
# ============================================================
class CartesianPINN(nn.Module):
    """Salida: (u_re, u_im)"""
    def __init__(self, hidden_layers=4, hidden_units=50):
        super(CartesianPINN, self).__init__()
        self.net = MLP(hidden_layers=hidden_layers, hidden_units=hidden_units, out_dim=2)

    def forward(self, x):
        return self.net(x)

# ============================================================
# RED POLAR (R, phi)
# ============================================================
class PolarPINN(nn.Module):
    """Salida: (R, phi) con R > 0"""
    def __init__(self, hidden_layers=4, hidden_units=50):
        super(PolarPINN, self).__init__()
        self.net = MLP(hidden_layers=hidden_layers, hidden_units=hidden_units, out_dim=2)

    def forward(self, x):
        out = self.net(x)
        R = torch.nn.functional.softplus(out[:, 0:1]) + 1e-6
        phi = out[:, 1:2]
        return torch.cat([R, phi], dim=1)

# ============================================================
# INICIALIZACIÓN DE PESOS
# ============================================================
def init_soliton(model):
    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.xavier_normal_(m.weight, gain=0.5)
            torch.nn.init.zeros_(m.bias)
