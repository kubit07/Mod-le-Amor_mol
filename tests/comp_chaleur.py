"""
comp_chaleur.py — Chaleur seule (pierre sèche) : schéma explicite d'amor_modele.py contre amor_hamopy (éléments finis
implicites) sur les éprouvettes de Huby (2021), aux trois profondeurs de mesure.
Journée type : 15 °C la nuit, 33,6 °C vers 14 h ; arrière isolé ; départ uniforme.
Lancer : python tests/comp_chaleur.py
"""
import sys, os
ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)                       # verification.py (même dossier)
import numpy as np, pandas as pd
from moteur import amor_modele as am
from moteur.amor_hamopy import calcul_dirichlet
from hamopy.classes import Mesh, Boundary, Time
from hamopy.postpro import evolution
from verification import materiau_thermique   # pierre sèche d'essai (eau immobile)

h = np.arange(0, 25)
Tj = np.array([15.0, 14.5, 14.0, 13.6, 13.3, 13.2, 14.0, 16.5, 19.8, 23.5, 26.8, 29.5, 31.6,
               33.0, 33.6, 33.2, 31.8, 29.6, 26.8, 23.9, 21.4, 19.3, 17.6, 16.3, 15.0])
fichier = os.path.join(ICI, "journee.txt")
pd.DataFrame({'t': h * 3600., 'T': Tj, 'HR': 0.5}).to_csv(fichier, sep='\t', index=False)

for nom in ("Courville", "Savonnières", "Lithomex+Courville"):
    # 1) schéma explicite d'amor_modele.py (pas ≈ 0,5 s)
    r1 = am.simuler_thermique(am.EPROUVETTES[nom], am.forcage_depuis_tableau(h, Tj), 24,
                              T_initiale=Tj[0], pas_sortie_s=300)
    # 2) amor_hamopy : mêmes couches, mêmes λ0, ρs, cp, température de surface imposée
    couches = am.EPROUVETTES[nom]
    mats = [materiau_thermique(lam=am.MATERIAUX[m]["lam0"], rho=am.MATERIAUX[m]["rho_s"],
                               cp=am.MATERIAUX[m]["cp"]) for m, _ in couches]
    ep = [e for _, e in couches]
    r2 = calcul_dirichlet(Mesh(mats, ep, [max(4, int(round(e / 0.001))) for e in ep]),
                          [Boundary('Dirichlet', file=fichier, time='t', T='T', HR='HR'),
                           Boundary('Fourier', T=20., HR=.5, h_t=1e-12, h_m=1e-18)],
                          {'T': Tj[0] + 273.15, 'HR': 0.5},
                          Time('variable', delta_t=60, t_max=24 * 3600, iter_max=12, delta_min=1e-3, delta_max=60))
    t = r1.t_h.values * 3600
    print(f"\n{nom}")
    for z in am.PROFONDEURS_CM:
        a = r1[f"T_{z:g}cm"].values
        b = evolution(r2, 'T', z / 100, t) - 273.15
        print(f"  {z} cm : écart max explicite / amor_hamopy = {np.abs(a - b).max():.3f} °C "
              f"(amplitude {a.max() - a.min():.1f} °C)")
os.remove(fichier)
