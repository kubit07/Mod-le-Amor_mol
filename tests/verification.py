"""
verification.py — Tests du moteur sur des cas à solution connue (exacte ou loi physique).

  T1  Chaleur  : surface en sinusoïde, milieu semi-infini        → solution exacte (ondes amorties)
  T2  Chaleur  : saut brutal de température en surface             → solution exacte (fonction erfc)
  T3  Chaleur  : deux couches (Lithomex + Courville), régime établi → solution exacte (profil en ligne brisée)
  T4  Eau      : diffusion de vapeur, isotherme linéaire            → solution exacte (fonction erfc)
  T5  Eau      : éprouvette fermée, humidité inégale au départ      → conservation de l'eau + équilibre exact
  T6  Eau      : pierre posée dans l'eau                            → loi mesurée A·√t (Huby (2021), Künzel (1995))

Lancer : python tests/verification.py   (moteur mol par défaut, ou AMOR_MOTEUR=hamopy)
"""
import sys, os, time as chrono
import numpy as np, pandas as pd
from scipy.special import erfc
from scipy.optimize import brentq
from moteur import amor_modele as am
from hamopy import ham_library as ham
from hamopy.classes import Material, Mesh, Boundary, Time
from hamopy.postpro import evolution, distribution
# moteur testé : mol (production) par défaut, ou AMOR_MOTEUR=hamopy (référence)
MOTEUR = os.environ.get("AMOR_MOTEUR", "mol")
if MOTEUR == "mol":
    from moteur.amor_mol import MateriauKunzel, PHI_MAX, calcul_dirichlet, Mesh
else:
    from moteur.amor_hamopy import MateriauKunzel, PHI_MAX, calcul_dirichlet

BILAN = []
def verdict(nom, ecart, tolerance, unite, detail=""):
    ok = ecart <= tolerance
    BILAN.append((nom, ok, ecart, tolerance, unite))
    print(f"   → écart max {ecart:.4g} {unite} (tolérance {tolerance:g} {unite}) : {'RÉUSSI' if ok else 'ÉCHEC'} {detail}")

COUR = am.MATERIAUX["Courville"]
LAM, RHO, CP = COUR["lam0"], COUR["rho_s"], COUR["cp"]
A_DIFF = LAM / (RHO * CP)


class MateriauLineaire(Material):
    """Matériau d'essai : isotherme linéaire w = a·φ, vapeur seule, propriétés constantes."""
    def __init__(self, a=50., mu=10.):
        super().__init__("essai linéaire", rho=2000., cp=850.); self.a = a; self.dp = 2e-7*293.15**0.81/101325/mu
        self.k_air = 0
    def phi(self, p, T=293.15): return ham.HR(np.asarray(p, float), T)
    def w(self, p, T=293.15): return self.a*self.phi(p, T)
    def c_w(self, p, T=293.15): return self.a*self.phi(p, T)/(ham.rho_liq*ham.Rv*T)
    def delta_p(self, p, T=293.15): return self.dp*np.ones(np.shape(p))
    def k_l(self, p, T=293.15): return np.zeros(np.shape(p))
    def conduc(self, p=-1e8, T=293.15): return 1.5*np.ones(np.shape(p))


def materiau_thermique(lam=LAM, rho=RHO, cp=CP):
    """Pierre sèche d'essai : propriétés thermiques de la Courville, eau immobile (vapeur bloquée)."""
    m = MateriauLineaire(a=1.0, mu=1e9); m.rho, m.cp_0, m.lam = rho, cp, lam
    m.conduc = lambda p=-1e8, T=293.15: m.lam*np.ones(np.shape(p))
    return m

def chaleur(mesh, clim, t_max, dt):
    """Calcul de chaleur avec la température de surface imposée (Dirichlet)."""
    return calcul_dirichlet(mesh, clim, {'T': 293.15, 'HR': 0.5},
                            Time('variable', delta_t=dt, t_max=t_max, iter_max=12, delta_min=1e-4, delta_max=dt))


# ---------------------------------------------------------------- T1
def T1():
    print("\nT1 — Chaleur, sinusoïde ±10 °C sur 24 h, pierre de 50 cm (quasi infinie)")
    P = 86400.; w = 2*np.pi/P; d = np.sqrt(2*A_DIFF/w)
    t = np.arange(0, 12*P+3600, 600.)
    pd.DataFrame({'t': t, 'T': 20+10*np.sin(w*t), 'HR': 0.5}).to_csv('t1.txt', sep='\t', index=False)
    res = chaleur(Mesh([materiau_thermique()], [0.5], [150]),
                  [Boundary('Dirichlet', file='t1.txt', time='t', T='T', HR='HR'),
                   Boundary('Fourier', T=20., HR=.5, h_t=1e-12, h_m=1e-18)], 12*P, 300.)
    tt = np.arange(10*P, 12*P, 300.); e = 0
    for z in (0.005, 0.013, 0.026, 0.10):
        num = evolution(res, 'T', z, tt) - 273.15
        exa = 20 + 10*np.exp(-z/d)*np.sin(w*tt - z/d)
        e = max(e, np.abs(num-exa).max())
    verdict("T1 chaleur sinusoïde", e, 0.2, "°C", "(amplitude 10 °C)")


# ---------------------------------------------------------------- T2
def T2():
    print("\nT2 — Chaleur, surface passée brutalement de 20 à 30 °C")
    res = chaleur(Mesh([materiau_thermique()], [0.3], [150]),
                  [Boundary('Dirichlet', T=30., HR=.5), Boundary('Fourier', T=20., HR=.5, h_t=1e-12, h_m=1e-18)], 6*3600, 30.)
    e = 0
    for th in (1, 3, 6):
        for z in (0.005, 0.013, 0.026, 0.05):
            num = distribution(res, 'T', np.array([z]), th*3600)[0] - 273.15
            exa = 20 + 10*erfc(z/(2*np.sqrt(A_DIFF*th*3600)))
            e = max(e, abs(num-exa))
    verdict("T2 chaleur échelon", e, 0.1, "°C", "(saut de 10 °C)")


# ---------------------------------------------------------------- T3
def T3():
    print("\nT3 — Chaleur, Lithomex 1 cm + Courville 3,5 cm, 30 °C devant et 10 °C derrière (régime établi)")
    L1, L2 = am.MATERIAUX["Lithomex"]["lam0"], LAM
    lit, cou = materiau_thermique(lam=L1), materiau_thermique(lam=L2)
    res = chaleur(Mesh([lit, cou], [0.010, 0.035], [10, 35]),
                  [Boundary('Dirichlet', T=30., HR=.5), Boundary('Dirichlet', T=10., HR=.5)], 2*86400, 600.)
    R1 = 0.010/L1; R2 = 0.035/L2; q = 20/(R1+R2)
    def exact(x): return 30 - q*x/L1 if x <= 0.010 else 30 - q*R1 - q*(x-0.010)/L2
    x = np.array([0.005, 0.010, 0.013, 0.026, 0.040])
    num = distribution(res, 'T', x, 2*86400) - 273.15
    print("   T calculée : " + "  ".join(f"{v:.3f}" for v in num) + "  °C")
    print("   T exacte   : " + "  ".join(f"{exact(v):.3f}" for v in x) + "  °C")
    verdict("T3 chaleur bicouche", np.abs(num - np.array([exact(v) for v in x])).max(), 0.05, "°C")


# ---------------------------------------------------------------- T4
def T4():
    print("\nT4 — Eau (vapeur seule), humidité de surface montée de 30 à 90 % (en 1 h), isotherme linéaire")
    m = MateriauLineaire(); D = m.dp*ham.p_sat(293.15)/m.a
    t = np.array([0., 3600., 20*86400]); pd.DataFrame({'t': t, 'T': 20., 'HR': [0.3, 0.9, 0.9]}).to_csv('t4.txt', sep='\t', index=False)
    res = calcul_dirichlet(Mesh([m], [0.2], [200]),
                           [Boundary('Dirichlet', file='t4.txt', time='t', T='T', HR='HR'), Boundary('Fourier', T=20., HR=.3, h_t=1e-12, h_m=1e-18)],
                           {'T': 293.15, 'HR': 0.3}, Time('variable', delta_t=60, t_max=10*86400, iter_max=12, delta_min=1e-3, delta_max=3600))
    e = 0
    for tj in (2, 5, 10):
        x = np.array([0.005, 0.013, 0.026, 0.05])
        num = distribution(res, 'HR', x, tj*86400)
        exa = 0.3 + 0.6*erfc(x/(2*np.sqrt(D*tj*86400)))
        e = max(e, np.abs(num-exa).max())
    verdict("T4 vapeur diffusion", 100*e, 1.0, "% HR", f"(saut de 60 %, D = {D:.2e} m²/s)")


# ---------------------------------------------------------------- T5
def T5():
    print("\nT5 — Eau, éprouvette de Courville fermée : moitié avant à 40 %, moitié arrière à 90 %")
    m = MateriauKunzel("Courville")
    ferme = lambda: Boundary('Fourier', T=20., HR=.5, h_t=1e-12, h_m=1e-18)
    res = calcul_dirichlet(Mesh([m], [0.045], [90]), [ferme(), ferme()],
                           {'x': [0, 0.0224, 0.0226, 0.045], 'T': [293.15]*4, 'HR': [0.4, 0.4, 0.9, 0.9]},
                           Time('variable', delta_t=10, t_max=120*86400, iter_max=12, delta_min=1e-3, delta_max=3600))
    x = np.linspace(0, 0.045, 2001)
    eau = lambda t: np.trapezoid(m.w(ham.p_c(np.clip(distribution(res, 'HR', x, t), 1e-6, PHI_MAX), 293.15)), x)
    W0, W1 = eau(res['t'][1]), eau(res['t'][-1])
    phi_eq = brentq(lambda f: am.isotherme(f, m.m['w_f'], m.m['w80'])*0.045 - W0, 0.05, 0.999)
    hr_fin = distribution(res, 'HR', np.array([0.005, 0.0225, 0.040]), res['t'][-1])
    print(f"   eau totale au départ {W0*1000:.2f} g/m², à la fin {W1*1000:.2f} g/m²")
    print(f"   humidité finale calculée " + " ".join(f"{100*h:.1f}" for h in hr_fin) + f" %  — équilibre exact {100*phi_eq:.1f} %")
    verdict("T5 conservation de l'eau", 100*abs(W1-W0)/W0, 0.5, "%")
    verdict("T5 équilibre final", 100*np.abs(hr_fin-phi_eq).max(), 1.0, "% HR")


# ---------------------------------------------------------------- T6
def T6():
    print("\nT6 — Eau, pierre de Courville posée dans l'eau (loi mesurée A·√t)")
    m = MateriauKunzel("Courville"); mm = m.m
    res = calcul_dirichlet(Mesh([m, m, m], [0.002, 0.008, 0.035], [200, 160, 175]),
                           [Boundary('Dirichlet', T=20., HR=PHI_MAX), Boundary('Fourier', T=20., HR=.5, h_t=1e-12, h_m=1e-18)],
                           {'T': 293.15, 'HR': 0.5}, Time('variable', delta_t=1, t_max=4*3600, iter_max=12, delta_min=1e-4, delta_max=10))
    x = np.linspace(0, 0.045, 901); w0 = am.isotherme(0.5, mm['w_f'], mm['w80']); e = 0
    for th in (0.25, 1, 4):
        W = m.w(ham.p_c(np.clip(distribution(res, 'HR', x, th*3600), 1e-6, PHI_MAX), 293.15))
        absorbe, attendu = np.trapezoid(W-w0, x), mm['A']*np.sqrt(th*3600)
        print(f"   t = {th:4} h : absorbé {absorbe:.2f} kg/m², attendu {attendu:.2f} kg/m²")
        e = max(e, 100*abs(absorbe-attendu)/attendu)
    verdict("T6 absorption capillaire", e, 5.0, "%")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    print(f"Moteur testé : {MOTEUR}")
    for test in (T1, T2, T3, T4, T5, T6):
        t0 = chrono.time(); test(); print(f"   ({chrono.time()-t0:.0f} s)")
    print("\n================ BILAN ================")
    for nom, ok, e, tol, u in BILAN:
        print(f"{'RÉUSSI' if ok else 'ÉCHEC '}  {nom:28s} écart {e:.3g} {u} (tolérance {tol:g})")
