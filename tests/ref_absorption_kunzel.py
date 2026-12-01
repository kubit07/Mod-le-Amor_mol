"""
ref_absorption_kunzel.py — Vérifie, sans moteur (ni hamopy ni amor_mol), que la loi D_w de Künzel (1995) redonne
l'absorption mesurée A·√t (Huby (2021)) d'une pierre posée dans l'eau. Étalon du test T6 de verification.py :
un échec met en cause D_w ou les paramètres (A, w_f, w80), pas le moteur.
Lancer : python tests/ref_absorption_kunzel.py   (code de sortie 1 en cas d'échec)
"""
import sys
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import diags
from moteur import amor_modele as am

TOLERANCE = 0.01                                      # écart relatif à A·√t (1 %)
INSTANTS = (900, 3600, 7200, 14400)                   # s : 15 min, 1 h, 2 h, 4 h


def absorption(nom, L=0.10, n=2000):
    """Eau absorbée [kg/m²] aux INSTANTS, pour la pierre nom ; colonne de L en n tranches (0,05 mm).
    Résout ∂w/∂t = ∂/∂x ( D_w(w) · ∂w/∂x ) en w : surface à w_f, arrière étanche, départ à l'équilibre à 50 % HR.
    L = 10 cm : la loi A·√t vaut pour un milieu « infini » ; sur 4,5 cm, le front d'eau atteindrait l'arrière en 4 h
    (Savonnières) et l'absorption plafonnerait."""
    m = am.MATERIAUX[nom]; wf, A = m["w_f"], m["A"]
    dx = L / n
    w0 = am.isotherme(0.5, wf, m["w80"])              # départ : équilibre avec 50 % d'humidité

    def f(t, w):
        W = np.concatenate(([wf * 0.999], w, [w[-1]]))   # surface quasi saturée | arrière étanche
        D = am.D_w(0.5 * (W[1:] + W[:-1]), A, wf)         # D_w évalué entre deux tranches
        flux = -D * np.diff(W) / dx                        # loi de transport liquide
        return -(flux[1:] - flux[:-1]) / dx                # bilan d'eau de chaque tranche

    sparsite = diags([1.0, 1.0, 1.0], [-1, 0, 1], shape=(n, n))      # chaque tranche ne voit que ses voisines
    sol = solve_ivp(f, (0, INSTANTS[-1]), np.full(n, w0), method="BDF", t_eval=INSTANTS, rtol=1e-6, atol=1e-6,
                    jac_sparsity=sparsite)
    return A, np.array([(sol.y[:, k] - w0).sum() * dx for k in range(len(INSTANTS))])


if __name__ == "__main__":
    bilan = []
    for nom in ("Courville", "Savonnières"):
        A, eau = absorption(nom)
        ref = A * np.sqrt(INSTANTS)
        ecart = np.abs(eau - ref) / ref
        print(f"{nom} : " + "  ".join(f"{t / 3600:g} h : {e:.3f} kg/m² (A·√t = {r:.3f}, {100 * x:.2f} %)"
                                      for t, e, r, x in zip(INSTANTS, eau, ref, ecart)))
        ok = ecart.max() <= TOLERANCE
        bilan.append(ok)
        print(f"   → écart max {100 * ecart.max():.2f} % (tolérance {100 * TOLERANCE:g} %) : {'RÉUSSI' if ok else 'ÉCHEC'}")
    sys.exit(0 if all(bilan) else 1)
