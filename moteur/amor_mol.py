"""
amor_mol.py — Moteur de production : méthode des lignes (volumes finis + solve_ivp BDF de SciPy).

Même interface qu'amor_hamopy.py :
  maillage_eprouvette(nom, prof_fine, dx_fin, dx), Mesh(materials, sizes, nbr_elements),
  calcul_dirichlet(mesh, clim, init, time, pas_sortie, chrono, caler_sur) → {'x','t','T','PC','HR','PV','U',
  'delta_suivant','bilan'}, PHI_MAX, VERSION_MOTEUR, Chronometre, MateriauKunzel.
Les conditions aux limites (Boundary) et le temps (Time) restent ceux de hamopy.

Méthode (Ireson et al. (2023), openRE, https://doi.org/10.5194/gmd-16-659-2023) :
  - nœuds = sommets des éléments ; chaque nœud porte un volume de contrôle (moitié des intervalles voisins) ;
  - variables p_c et T ; mêmes équations que hamopy :
      conservé  s_m = w(p_c, T)                    s_h = (T − 273,15)·(ρ·c_p + c_liq·w)
      flux      j_m = −(k_mm ∂p_c + k_mh ∂T)        j_h = −(k_hh ∂T + k_hm ∂p_c)
      G_P = p_v/(ρ_l R_v T), G_T = G_P/T·(ρ_l L_v − p_c), k_mm = G_P δ_p + k_l, k_mh = G_T δ_p,
      k_hh = L_v δ_p G_T + λ, k_hm = L_v δ_p G_P + c_liq k_l (T − 273,15)
  - conductivités aux interfaces : moyenne arithmétique des deux nœuds ;
  - faces : « Dirichlet » (T et HR imposées) ou « Fourier » (échanges convectifs + pluie) ;
    option : si la condition Fourier a une méthode contact_liquide(t) → (K, p_c imposée), un flux liquide
    K (p_c imposée − p_c surf) s'ajoute à la pluie (contact d'eau par pénalité) ;
  - intégration : solve_ivp(method="BDF"), jacobien creux par différences finies, contrôle d'erreur RTOL/ATOL ;
  - bilans d'eau et de chaleur par face, intégrés par le même solveur.
Garde-fou : échec du solveur, valeur non finie, ou bilan faux de plus de TOL_BILAN → RuntimeError.
"""
import time as _horloge
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import lil_matrix

from moteur import amor_modele as am
from moteur import amor_hamopy as _ah
from moteur.amor_hamopy import Chronometre                     # même barre d'avancement
from hamopy import ham_library as ham

VERSION_MOTEUR = ("MOL : méthode des lignes, solve_ivp BDF, volumes finis aux sommets ; "
                  "reprise de tranche par p_c")
PHI_MAX = 0.999999      # humidité maximale dans les pores (hamopy : 0,9999)
RTOL = 1e-6             # tolérance relative du solveur
ATOL_P = 1.0            # Pa      tolérance absolue sur p_c
ATOL_T = 1e-5           # K       tolérance absolue sur T
TOL_BILAN = 1e-3        # bilans : erreur ≤ 0,1 % du flux brut échangé (ou de l'eau contenue, si plus grande)
BRUT_MIN_EAU = 1e-3     # kg/m² flux brut d'eau minimal pris en compte
BRUT_MIN_CHALEUR = 1e3  # J/m²  flux brut de chaleur minimal pris en compte
DT_W_T = 1e-3           # K : demi-écart de la différence centrée pour ∂w/∂T


class MateriauKunzel(_ah.MateriauKunzel):
    """Mêmes lois qu'amor_hamopy.MateriauKunzel, avec le PHI_MAX de ce moteur."""
    @staticmethod
    def phi(p_c, T=293.15):
        return np.clip(ham.HR(np.asarray(p_c, dtype=float), T), 1e-6, PHI_MAX)


class Maillage:
    """Nœuds x (sommets) et matériau de chaque intervalle."""
    def __init__(self, x, mat_intervalles):
        self.x = np.asarray(x, dtype=float)
        self.nbr_nodes = self.x.size
        self.mat_int = list(mat_intervalles)
        assert len(self.mat_int) == self.nbr_nodes - 1 and np.all(np.diff(self.x) > 0)
        self.materials = []
        for m in self.mat_int:
            if all(m is not k for k in self.materials):
                self.materials.append(m)

    def find_material(self, x):
        k = int(np.clip(np.searchsorted(self.x, x, side="right") - 1, 0, self.nbr_nodes - 2))
        return self.mat_int[k]


def Mesh(materials, sizes, nbr_elements):
    """Même appel que hamopy.classes.Mesh : matériaux, épaisseurs (m), nombre d'intervalles par couche."""
    x, mats, debut = [0.0], [], 0.0
    for m, e, n in zip(materials, sizes, nbr_elements):
        x.extend(debut + e * np.arange(1, n + 1) / n); mats.extend([m] * n); debut += e
    return Maillage(np.array(x), mats)


def materiaux_eprouvette(nom_eprouvette):
    couches = am.EPROUVETTES[nom_eprouvette]
    return [MateriauKunzel(nm) for nm, _ in couches], [ep for _, ep in couches]


def maillage_eprouvette(nom_eprouvette, prof_fine=0.010, dx_fin=0.00025, dx=0.0005):
    """Même découpage qu'amor_hamopy.maillage_eprouvette (dx_fin sur prof_fine, dx ensuite ; en m)."""
    mats, sizes, nel, debut = [], [], [], 0.0
    for nom, ep in am.EPROUVETTES[nom_eprouvette]:
        mat, fin = MateriauKunzel(nom), debut + ep
        for a, b, d in ((debut, min(fin, prof_fine), dx_fin), (max(debut, prof_fine), fin, dx)):
            if b - a > 1e-9:
                mats.append(mat); sizes.append(b - a); nel.append(max(2, int(round((b - a) / d))))
        debut = fin
    return Mesh(mats, sizes, nel)


# ---------------------------------------------------------------------------------------------------------------
def _proprietes(m, P, T):
    """Coefficients de transport de hamopy (system_matrices) pour le matériau m."""
    G_P = ham.p_v(P, T) / (ham.rho_liq * ham.Rv * T)
    G_T = G_P / T * (ham.rho_liq * ham.l_lv - P)
    dp, kl = m.delta_p(P, T), m.k_l(P, T)
    return (G_P * dp + kl, G_T * dp, ham.l_lv * dp * G_T + m.conduc(P, T),
            ham.l_lv * dp * G_P + ham.cp_liq * kl * (T - 273.15))


def _stockage(m, P, T):
    """w, ∂s_m/∂p_c, ∂s_m/∂T, ∂s_h/∂p_c, ∂s_h/∂T, s_h (par m³) pour le matériau m."""
    w = m.w(P, T)
    w_P = m.c_w(P, T)
    w_T = (m.w(P, T + DT_W_T) - m.w(P, T - DT_W_T)) / (2 * DT_W_T)
    Tc = T - 273.15
    rc = m.rho * m.cp(T)
    return w, w_P, w_T, Tc * ham.cp_liq * w_P, rc + ham.cp_liq * w + Tc * ham.cp_liq * w_T, Tc * (rc + ham.cp_liq * w)


class _Systeme:
    def __init__(self, mesh, clim):
        self.mesh, self.clim = mesh, clim
        self.x = mesh.x; self.N = N = mesh.nbr_nodes
        self.dx = np.diff(self.x)
        self.fixe = [clim[0].type == "Dirichlet", clim[1].type == "Dirichlet"]
        self.inc = np.arange(1 if self.fixe[0] else 0, N - 1 if self.fixe[1] else N)   # nœuds inconnus
        self.n = self.inc.size
        self.groupes = [(m, np.array([k for k, mk in enumerate(mesh.mat_int) if mk is m])) for m in mesh.materials]
        self.chrono, self.t_affiche = None, 0.0

    def etat_complet(self, t, y):
        P = np.empty(self.N); T = np.empty(self.N)
        P[self.inc], T[self.inc] = y[:self.n], y[self.n:2 * self.n]
        for i, nd in ((0, 0), (1, self.N - 1)):
            if self.fixe[i]:
                c = self.clim[i]
                T[nd] = c.T(t); P[nd] = ham.p_c(min(c.HR(t), PHI_MAX), T[nd])
        return P, T

    def par_intervalle(self, P, T):
        """Transport (moyenne des 2 nœuds) et stockage (moitié gauche / droite) de chaque intervalle."""
        N = self.N
        K = np.zeros((4, N - 1)); SG = np.zeros((6, N - 1)); SD = np.zeros((6, N - 1))
        for m, k in self.groupes:
            g = _proprietes(m, P[k], T[k]); d = _proprietes(m, P[k + 1], T[k + 1])
            for j in range(4):
                K[j, k] = 0.5 * (g[j] + d[j])
            SG[:, k] = np.array(_stockage(m, P[k], T[k]))
            SD[:, k] = np.array(_stockage(m, P[k + 1], T[k + 1]))
        return K, SG, SD

    def flux_faces(self, t, P, T):
        """Flux entrants (eau kg/(m²·s), chaleur W/m²) par les faces Fourier (0 pour Dirichlet)."""
        q = np.zeros((2, 2))
        for i, nd in ((0, 0), (1, self.N - 1)):
            if not self.fixe[i]:
                c = self.clim[i]
                E = c.h_m(t) * (c.p_v(t) - ham.p_v(P[nd], T[nd]))
                R = c.g_l(t)
                contact = getattr(c, "contact_liquide", None)        # option, inactive par défaut
                if contact is not None:
                    K, p_imp = contact(t)
                    R = R + K * (p_imp - P[nd])
                q[i] = (E + R, c.h_t(t) * (c.T_eq(t) - T[nd]) + ham.l_lv * E + ham.cp_liq * (c.T(t) - 273.15) * R)
        return q

    def f(self, t, y):
        N, n, inc = self.N, self.n, self.inc
        P, T = self.etat_complet(t, y)
        K, SG, SD = self.par_intervalle(P, T)
        dP, dT = np.diff(P) / self.dx, np.diff(T) / self.dx
        jm = -(K[0] * dP + K[1] * dT); jh = -(K[2] * dT + K[3] * dP)        # > 0 vers +x
        rm = np.zeros(N); rh = np.zeros(N)
        rm[:-1] -= jm; rm[1:] += jm; rh[:-1] -= jh; rh[1:] += jh
        q = self.flux_faces(t, P, T)
        rm[0] += q[0, 0]; rh[0] += q[0, 1]; rm[-1] += q[1, 0]; rh[-1] += q[1, 1]
        # entrées par les faces Dirichlet : flux du premier / dernier intervalle
        qd = np.array([[jm[0], jh[0]] if self.fixe[0] else q[0], [-jm[-1], -jh[-1]] if self.fixe[1] else q[1]])
        # matrice de stockage de chaque nœud (moitiés d'intervalles)
        A = np.zeros((4, N))                                               # a = ∂s_m/∂P, b = ∂s_m/∂T, c, d
        for j, s in enumerate((1, 2, 3, 4)):
            A[j, :-1] += SG[s] * self.dx / 2; A[j, 1:] += SD[s] * self.dx / 2
        a, b, c, d = A[:, inc]
        rmi, rhi = rm[inc], rh[inc]
        det = a * d - b * c
        sec = np.abs(a) < 1e-300                                           # pas de capacité d'eau : p_c figée
        with np.errstate(divide="ignore", invalid="ignore"):
            dPdt = np.where(sec, 0.0, (rmi * d - b * rhi) / det)
            dTdt = np.where(sec, rhi / d, (a * rhi - c * rmi) / det)
        if self.chrono is not None and _horloge.time() - self.t_affiche > 1.0:
            self.chrono.mise_a_jour(t); self.t_affiche = _horloge.time()
        return np.concatenate((dPdt, dTdt, qd.sum(axis=0), np.abs(qd).sum(axis=0)))

    def contenus(self, P, T):
        """Eau (kg/m²) et chaleur (J/m², base 0 °C) contenues dans les volumes des nœuds INCONNUS."""
        _, SG, SD = self.par_intervalle(P, T)
        Wn = np.zeros(self.N); Hn = np.zeros(self.N)
        Wn[:-1] += SG[0] * self.dx / 2; Wn[1:] += SD[0] * self.dx / 2
        Hn[:-1] += SG[5] * self.dx / 2; Hn[1:] += SD[5] * self.dx / 2
        return Wn[self.inc].sum(), Hn[self.inc].sum()

    def sparsite(self):
        n = self.n; m = 2 * n + 4
        sp = lil_matrix((m, m))
        for i in range(n):
            for br in (0, n):
                for bc in (0, n):
                    for j in (i - 1, i, i + 1):
                        if 0 <= j < n:
                            sp[br + i, bc + j] = 1
        for r in range(2 * n, m):
            for bc in (0, n):
                for j in (0, 1, n - 2, n - 1):
                    sp[r, bc + j] = 1
        return sp.tocsr()


def calcul_dirichlet(mesh, clim, init, time, pas_sortie=None, chrono=None, caler_sur=None, garde_fou=True):
    """Même appel qu'amor_hamopy.calcul_dirichlet. caler_sur : intégration relancée à chaque multiple de
    caler_sur (s). garde_fou : RuntimeError si le bilan est faux. Renvoie aussi res['bilan']."""
    sy = _Systeme(mesh, clim)
    sy.chrono = chrono
    N, n, inc = sy.N, sy.n, sy.inc
    if "x" in init:
        # profil initial donné en quelques points, interpolé aux nœuds
        xi = np.asarray(init["x"], dtype=float)
        T0 = np.interp(mesh.x, xi, np.asarray(init["T"], dtype=float))
        if "PC" in init:
            # reprise de tranche : p_c relue telle quelle
            P0 = np.interp(mesh.x, xi, np.asarray(init["PC"], dtype=float))
        else:
            HR0 = np.interp(mesh.x, xi, np.asarray(init["HR"], dtype=float))
            P0 = ham.p_c(np.minimum(HR0, PHI_MAX), T0)
    else:
        T0 = np.full(N, float(init["T"])); HR0 = np.full(N, float(init["HR"]))
        P0 = ham.p_c(np.minimum(HR0, PHI_MAX), T0)
    t_fin = float(time.end)
    y = np.concatenate((P0[inc], T0[inc], np.zeros(4)))
    bornes = [0.0]
    if caler_sur:
        bornes += list(np.arange(caler_sur, t_fin - 1e-9, caler_sur))
    bornes.append(t_fin)
    # instants de sortie : tous les pas_sortie, sinon tous les delta_max (interpolation du solveur)
    pas = pas_sortie or getattr(time, "delta_max", None)
    t_eval_tout = None
    if pas:
        t_eval_tout = np.arange(0.0, t_fin + 1e-9, pas)
        if t_fin - t_eval_tout[-1] > 1e-9:
            t_eval_tout = np.append(t_eval_tout, t_fin)
    atol = np.concatenate((np.full(n, ATOL_P), np.full(n, ATOL_T), [1e-9, 1e-3, 1e-9, 1e-3]))
    sp = sy.sparsite()
    ts, ys, nfev, njev, dernier_pas = [], [], 0, 0, None
    for a, b in zip(bornes[:-1], bornes[1:]):
        te = None if t_eval_tout is None else t_eval_tout[(t_eval_tout >= a - 1e-9) & (t_eval_tout <= b + 1e-9)]
        te_int = None if te is None else np.unique(np.append(te, b))       # b toujours calculé (état de reprise)
        sol = solve_ivp(sy.f, (a, b), y, method="BDF", jac_sparsity=sp, t_eval=te_int, rtol=RTOL, atol=atol)
        nfev += sol.nfev; njev += sol.njev
        if not sol.success or not np.all(np.isfinite(sol.y)):
            raise RuntimeError(f"amor_mol : échec du solveur entre t = {a:.0f} et {b:.0f} s ({sol.message})")
        garde = np.ones(sol.t.size, bool) if te is None else np.isin(sol.t, te)
        tt, yy = sol.t[garde], sol.y[:, garde]
        if ts and tt.size and abs(tt[0] - ts[-1][-1]) < 1e-9:
            tt, yy = tt[1:], yy[:, 1:]
        ts.append(tt); ys.append(yy)
        y = sol.y[:, -1].copy()
        dernier_pas = float(np.diff(sol.t)[-1]) if sol.t.size > 1 else dernier_pas
    if chrono is not None:
        chrono.terminer(t_fin)
    t_all = np.concatenate(ts); Y = np.concatenate(ys, axis=1)
    # les instants de sortie doivent être strictement croissants (hamopy.postpro)
    if np.any(np.diff(t_all) <= 0):
        raise RuntimeError("amor_mol : instants de sortie non strictement croissants")
    PC = np.empty((t_all.size, N)); TT = np.empty((t_all.size, N))
    for k, t in enumerate(t_all):
        PC[k], TT[k] = sy.etat_complet(t, Y[:, k])
    # --- bilans ---
    W0, H0 = sy.contenus(*sy.etat_complet(0.0, np.concatenate((P0[inc], T0[inc]))))
    W1, H1 = sy.contenus(PC[-1], TT[-1])
    yf = Y[:, -1]
    bilan = dict(eau_entree=yf[2 * n], eau_stockee=W1 - W0, eau_brute=yf[2 * n + 2],
                 chaleur_entree=yf[2 * n + 1], chaleur_stockee=H1 - H0, chaleur_brute=yf[2 * n + 3],
                 evaluations=nfev, jacobiens=njev)
    # erreur d'eau rapportée au plus grand du flux brut échangé et de l'eau contenue
    bilan["eau_contenue"] = max(abs(W0), abs(W1))
    bilan["erreur_eau"] = (bilan["eau_stockee"] - bilan["eau_entree"]) / max(bilan["eau_brute"], bilan["eau_contenue"],
                                                                              BRUT_MIN_EAU)
    bilan["erreur_chaleur"] = (bilan["chaleur_stockee"] - bilan["chaleur_entree"]) / max(bilan["chaleur_brute"], BRUT_MIN_CHALEUR)
    if garde_fou and (abs(bilan["erreur_eau"]) > TOL_BILAN or abs(bilan["erreur_chaleur"]) > TOL_BILAN):
        raise RuntimeError(f"amor_mol : bilan faux (eau {100 * bilan['erreur_eau']:.3f} %, chaleur "
                           f"{100 * bilan['erreur_chaleur']:.3f} % du flux brut ; tolérance {100 * TOL_BILAN:g} %)")
    U = np.concatenate((PC, TT), axis=1)
    return {"x": mesh.x.copy(), "t": t_all, "U": U, "T": TT, "PC": PC, "HR": ham.HR(PC, TT),
            "PV": ham.p_v(PC, TT), "delta_suivant": float(dernier_pas or 60.0), "bilan": bilan}
