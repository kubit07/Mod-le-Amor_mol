"""
benchmarks_hamstad.py — Cas HAMSTAD n° 2 (solution analytique) et n° 5 (comparaison à hamopy d'origine).
Lancer : python tests/benchmarks_hamstad.py   (moteur mol par défaut, ou AMOR_MOTEUR=hamopy)
"""
import sys, os, time as chrono
import numpy as np
from hamopy import ham_library as ham
from hamopy.classes import Material, Mesh, Boundary, Time
from hamopy.classes import Mesh as MeshHamopy
from hamopy.algorithm import calcul
# moteur testé : mol (production) par défaut, ou AMOR_MOTEUR=hamopy (référence)
MOTEUR = os.environ.get("AMOR_MOTEUR", "mol")
if MOTEUR == "mol":
    from moteur.amor_mol import calcul_dirichlet, Mesh
else:
    from moteur.amor_hamopy import calcul_dirichlet
from hamopy.postpro import distribution

# ------------------------------------------------------------------ B1
# HAMSTAD n° 2 : séchage isotherme d'une couche de 200 mm, solution analytique (Hagentoft et al. (2004),
# https://doi.org/10.1177/1097196304042436). Données du cas : Tariku et al. (2010),
# https://doi.org/10.1016/j.ijheatmasstransfer.2010.03.024.
#   épaisseur 200 mm ; 20 °C partout ; départ à 95 % ; extérieur 45 %, intérieur 65 % ;
#   h = 25 W/(m²K) ; β = 1e-3 s/m ; perméabilité vapeur 1e-15 s ;
#   diffusivité hydrique constante D = 6e-10 m²/s ; isotherme w = 116 / (1 - ln φ / 0,118)^0,869.
# D constant : ∂w/∂t = D ∂²w/∂x², solution exacte en série de Fourier.
class MateriauBM2(Material):
    D, DP = 6e-10, 1e-15
    def __init__(self):
        super().__init__("HAMSTAD BM2", rho=1.0, cp=4.2e5); self.k_air = 0
    def phi(self, p, T=293.15): return ham.HR(np.asarray(p, float), T)
    @staticmethod
    def w_phi(phi): return 116.0 / (1.0 - np.log(phi) / 0.118) ** 0.869
    def w(self, p, T=293.15): return self.w_phi(self.phi(p, T))
    def c_w(self, p, T=293.15):
        phi = self.phi(p, T)
        dw_dphi = 116.0 * 0.869 / 0.118 / phi * (1.0 - np.log(phi) / 0.118) ** (-1.869)
        return dw_dphi * phi / (ham.rho_liq * ham.Rv * T)
    def delta_p(self, p, T=293.15): return self.DP * np.ones(np.shape(p))
    def k_l(self, p, T=293.15):            # flux total = -D ∇w  ⇒  k_total = D·dw/dp_c
        return self.D * self.c_w(p, T)
    def conduc(self, p=-1e8, T=293.15): return 0.15 * np.ones(np.shape(p))

def exact_BM2(x, t, L=0.2):
    m = MateriauBM2
    w0, we, wi = m.w_phi(0.95), m.w_phi(0.45), m.w_phi(0.65)
    s = we + (wi - we) * x / L
    for n in range(1, 400):
        b = 2 / (n * np.pi) * ((w0 - we) * (1 - (-1) ** n) + (wi - we) * (-1) ** n)
        s = s + b * np.sin(n * np.pi * x / L) * np.exp(-MateriauBM2.D * (n * np.pi / L) ** 2 * t)
    return s

def B1():
    print("\nB1 — HAMSTAD n° 2 : séchage d'une couche de 200 mm (solution analytique)")
    m = MateriauBM2()
    clim = [Boundary('Fourier', T=20., HR=0.45, h_t=25., h_m=1e-3),
            Boundary('Fourier', T=20., HR=0.65, h_t=25., h_m=1e-3)]
    t0 = chrono.time()
    res = calcul_dirichlet(Mesh([m], [0.2], [100]), clim, {'T': 293.15, 'HR': 0.95},
                           Time('variable', delta_t=1, t_max=1000 * 3600, iter_max=12, delta_min=1e-4, delta_max=3600))
    print(f"   calcul : {chrono.time()-t0:.0f} s, arrivé à {res['t'][-1]/3600:.0f} h")
    x = np.array([0.0, 0.01, 0.025, 0.05, 0.1, 0.15, 0.175, 0.19, 0.2]); emax = 0
    for th in (100, 300, 1000):
        num = m.w(ham.p_c(distribution(res, 'HR', x, th * 3600), 293.15))
        exa = exact_BM2(x, th * 3600)
        print(f"   {th:5d} h  calculé : " + " ".join(f"{v:5.1f}" for v in num))
        print(f"          exact   : " + " ".join(f"{v:5.1f}" for v in exa) + "  kg/m³")
        emax = max(emax, np.abs(num - exa).max())
    print(f"   → écart max {emax:.2f} kg/m³ (sur une plage de {m.w_phi(0.95)-m.w_phi(0.45):.0f} kg/m³)")
    return emax

# ------------------------------------------------------------------ B2
# HAMSTAD n° 5 (brique + mortier + isolant, 60 jours) : le moteur testé doit redonner le résultat de hamopy d'origine.
def B2():
    print(f"\nB2 — HAMSTAD n° 5 : hamopy d'origine contre notre moteur ({MOTEUR})")
    from hamopy.materials.hamstad import BM5_brick, BM5_mortar, BM5_insulation
    geo = dict(materials=[BM5_brick, BM5_mortar, BM5_insulation], sizes=[0.365, 0.015, 0.04], nbr_elements=[60, 20, 40])
    mesh_h, mesh = MeshHamopy(**geo), Mesh(**geo)
    clim = [Boundary('Fourier', T=273.15, HR=0.8, h_t=25., h_m=1.8382e-7),
            Boundary('Fourier', T=293.15, HR=0.6, h_t=8., h_m=5.8823e-8)]
    init = {'T': 298.15, 'HR': 0.6}
    tps = lambda: Time('variable', delta_t=900, t_max=60 * 86400, iter_max=12, delta_min=1e-3, delta_max=3600)
    t0 = chrono.time(); r_orig = calcul(mesh_h, clim, init, tps())
    t1 = chrono.time(); r_nous = calcul_dirichlet(mesh, clim, init, tps())
    print(f"   calculs : {t1-t0:.0f} s (hamopy) et {chrono.time()-t1:.0f} s (notre moteur)")
    x = np.linspace(0.30, 0.42, 25); tf = 60 * 86400
    dT = np.abs(distribution(r_orig, 'T', x, tf) - distribution(r_nous, 'T', x, tf)).max()
    dH = np.abs(distribution(r_orig, 'HR', x, tf) - distribution(r_nous, 'HR', x, tf)).max()
    print(f"   → écart max après 60 jours : {dT:.4f} °C et {100*dH:.3f} % d'humidité")
    return dT, 100 * dH

if __name__ == "__main__":
    print(f"Moteur testé : {MOTEUR}")
    e1 = B1(); dT, dH = B2()
    print("\n================ BILAN ================")
    print(f"{'RÉUSSI' if e1 < 1.0 else 'ÉCHEC '}  B1 HAMSTAD n°2 (analytique)    écart {e1:.2f} kg/m³ (tolérance 1)")
    print(f"{'RÉUSSI' if dT < 0.05 and dH < 0.5 else 'ÉCHEC '}  B2 HAMSTAD n°5 (cohérence)     écarts {dT:.3f} °C / {dH:.2f} % HR (tolérances 0,05 / 0,5)")
