"""
amor_hamopy.py — Moteur de référence : les pierres d'amor_modele.py dans le moteur hamopy corrigé.

Origine : hamopy, © Simon Rouchier 2014, licence GNU GPL v3,
https://github.com/srouchier/hamopy — DOI : https://doi.org/10.5281/zenodo.18399
Ce fichier reprend et modifie une partie de hamopy : il est lui aussi sous GNU GPL v3.

Équations résolues (Künzel (1995), éq. 48-49) :
  Eau     :  ∂w/∂t = ∂/∂x [ k_l · ∂p_c/∂x  +  δ_p · ∂p_v/∂x ]
  Chaleur :  (ρ_s·c_p + w·c_eau) · ∂T/∂t = ∂/∂x [ λ(w) · ∂T/∂x ] + L_v · ∂/∂x [ δ_p · ∂p_v/∂x ]

hamopy travaille en pression capillaire p_c [Pa] ; amor_modele en humidité relative φ.
Loi de Kelvin :   φ = exp( p_c / (ρ_l · R_v · T) )      (p_c < 0 ; φ = 1 quand p_c = 0)

Propriétés fournies au moteur :
    w(p_c, T)        eau contenue [kg/m³]             = isotherme de Künzel w(φ)             (éq. 7)
    c_w(p_c, T)      dw/dp_c [kg/(m³·Pa)]             = ξ · φ / (ρ_l R_v T),  ξ = dw/dφ
    delta_p(p_c, T)  perméabilité vapeur [kg/(m·s·Pa)] = δ_air / µ                          (éq. 10-11)
    k_l(p_c, T)      perméabilité liquide [s]         = D_w(w) · dw/dp_c                     (éq. 24)
    conduc(p_c, T)   conductivité [W/(m·K)]           = λ0 · (1 + b · w/ρ_s)                 (éq. 27)
    rho, cp          masse volumique sèche, c_p       = ρ_s, c_p

Modifications par rapport à hamopy :
  - conductivité de la pierre sèche en mode « chaleur seule »            → conduc()
  - vraie condition imposée (Dirichlet) en calcul couplé                 → _iteration_dirichlet()
  - p_c bornée à la saturation au lieu d'arrêter le calcul               → _iteration_dirichlet()
  - température transmise aux fonctions de l'eau                         → hamopy/classes.py
  - sauvegarde à intervalle fixe (pas_sortie)                            → calcul_dirichlet()
  - pas de temps calés sur des instants donnés (caler_sur), dernier pas
    raccourci avec sa vraie durée                                        → calcul_dirichlet()
"""
import copy
import time as _horloge          # horloge réelle (le nom « time » est déjà pris par les pas de calcul)
import numpy as np
from scipy.sparse.linalg import spsolve

from hamopy import ham_library as ham
from hamopy.classes import Material
from hamopy.algorithm import initialisation, solution_not_acceptable

from moteur import amor_modele as am

# L'isotherme de Künzel vaut exactement w_f à φ = 1, où p_c = 0 : la pression capillaire
# n'y est plus définie (hamopy travaille avec log(-p_c)). On reste donc juste en dessous.
PHI_MAX = 0.9999


# =============================================================================
# 1. LES PIERRES, VUES PAR LE MOTEUR
# =============================================================================
class MateriauKunzel(Material):
    """
    Matériau dont toutes les propriétés viennent d'amor_modele.py (lois de Künzel).

    Exemple :  courville = MateriauKunzel("Courville")
    """

    def __init__(self, nom):
        m = am.MATERIAUX[nom]
        super().__init__(name=nom, rho=m["rho_s"], cp=m["cp"])
        self.m = m                    # tous les paramètres étiquetés de la pierre
        self.w_sat = m["w_f"]         # information seulement
        self.k_air = 0.0              # pas d'écoulement d'air dans la pierre (bilan d'air sec supprimé)

    # --- conversion pression capillaire → humidité relative (loi de Kelvin) ----------------
    @staticmethod
    def phi(p_c, T=293.15):
        """Humidité relative dans les pores, bornée entre 1e-6 et PHI_MAX."""
        return np.clip(ham.HR(np.asarray(p_c, dtype=float), T), 1e-6, PHI_MAX)

    # --- stockage de l'eau -----------------------------------------------------------------
    def w(self, p_c, T=293.15):
        """Eau contenue [kg/m³] : isotherme de Künzel (éq. 7), calée sur w80 et w_f."""
        return am.isotherme(self.phi(p_c, T), self.m["w_f"], self.m["w80"])

    def c_w(self, p_c, T=293.15):
        """Capacité hydrique dw/dp_c [kg/(m³·Pa)]."""
        phi = self.phi(p_c, T)
        xi = am.pente_isotherme(phi, self.m["w_f"], self.m["w80"])     # ξ = dw/dφ
        return xi * phi / (ham.rho_liq * ham.Rv * T)                    # × dφ/dp_c (Kelvin)

    # --- transport de l'eau ----------------------------------------------------------------
    def delta_p(self, p_c, T=293.15):
        """Perméabilité à la vapeur δ_air / µ [kg/(m·s·Pa)] (Künzel (1995), éq. 10-11)."""
        return am.delta_p(np.asarray(T, dtype=float) - 273.15, self.m["mu"]) * np.ones(np.shape(p_c))

    def k_l(self, p_c, T=293.15):
        """Perméabilité liquide D_w(w) · dw/dp_c [s] (Künzel (1995), éq. 24)."""
        return am.D_w(self.w(p_c, T), self.m["A"], self.m["w_f"]) * self.c_w(p_c, T)

    # --- chaleur ---------------------------------------------------------------------------
    def conduc(self, p_c=-1e12, T=293.15):
        """Conductivité thermique λ(w) = λ0·(1 + b·w/ρ_s) [W/(m·K)] (Künzel (1995), éq. 27)."""
        p_c = np.asarray(p_c, dtype=float)
        # En mode « chaleur seule », hamopy passe T à la place de p_c (> 0) : conductivité sèche.
        if np.all(p_c > 0):
            return self.m["lam0"] * np.ones(np.shape(p_c))
        return am.lam_humide(self.w(p_c, T), self.m["lam0"], self.m["b_lam"], self.m["rho_s"])


def materiaux_eprouvette(nom_eprouvette):
    """Matériaux et épaisseurs (m) d'une éprouvette, de la face exposée vers l'arrière."""
    couches = am.EPROUVETTES[nom_eprouvette]
    return [MateriauKunzel(nm) for nm, _ in couches], [ep for _, ep in couches]


def maillage_eprouvette(nom_eprouvette, prof_fine=0.010, dx_fin=0.00025, dx=0.0005):
    """
    Découpe une éprouvette en éléments, fins près de la surface et plus larges ensuite.
      prof_fine : profondeur de la zone fine (m) ;
      dx_fin    : taille des éléments dans la zone fine (m) ;
      dx        : taille des éléments au-delà (m).
    Une couche qui traverse prof_fine est coupée en deux sous-couches.
    """
    mats, sizes, nel, debut = [], [], [], 0.0
    for nom, ep in am.EPROUVETTES[nom_eprouvette]:
        mat, fin = MateriauKunzel(nom), debut + ep
        morceaux = [(debut, min(fin, prof_fine), dx_fin), (max(debut, prof_fine), fin, dx)]
        for a, b, d in morceaux:
            if b - a > 1e-9:
                mats.append(mat); sizes.append(b - a); nel.append(max(2, int(round((b - a) / d))))
        debut = fin
    from hamopy.classes import Mesh
    return Mesh(materials=mats, sizes=sizes, nbr_elements=nel)


# =============================================================================
# 2. BOUCLE DE CALCUL
# =============================================================================
# Reprise de hamopy (algorithm.calcul et algorithm.iteration, © S. Rouchier, GNU GPL v3).
# Un pas de temps : itérations de Newton (schéma implicite) jusqu'à convergence ; sinon pas réduit.

def _iteration_dirichlet(P, T, S_old, time, mesh, clim):
    """Une itération de Newton, condition de Dirichlet imposée exactement."""
    C, K = mesh.system_matrices(P, T)                       # capacités et conductivités
    F, dFdU = mesh.system_boundary(P, T, clim, time.t)      # échanges aux deux faces
    S = mesh.system_conserv(P, T)                           # eau et chaleur stockées
    Q = mesh.system_airflux(P, T, clim, time.t)             # air : nul pour la pierre
    A = (C + time.delta * K - time.delta * dFdU).tolil()
    b = time.delta * (F - Q) - time.delta * K * np.concatenate((P, T)) - (S - S_old)
    N = mesh.nbr_nodes
    # Face « Dirichlet » : variation nulle au nœud de surface (valeur imposée conservée).
    for i in range(2):
        if clim[i].type == 'Dirichlet':
            for idx in (i * (N - 1), i * (N - 1) + N):      # ligne de p_c, puis ligne de T
                A.rows[idx] = [idx]; A.data[idx] = [1.0]; b[idx] = 0.0
    dU = spsolve(A.tocsr(), b)
    P_new, T_new = P + dU[:N], T + dU[N:]
    # p_c bornée à la saturation (φ = PHI_MAX).
    P_new = np.minimum(P_new, ham.p_c(PHI_MAX, T_new))
    return P_new, T_new


class Chronometre:
    """Barre d'avancement sur une ligne : fraction faite, temps écoulé, temps restant estimé."""
    def __init__(self, duree_simulee_s, nom="", largeur=20, intervalle_s=1.0):
        self.duree, self.nom, self.largeur, self.intervalle = duree_simulee_s, nom, largeur, intervalle_s
        self.t0 = _horloge.time()
        self.dernier = 0.0

    @staticmethod
    def format_duree(s):
        s = int(round(s))
        h, reste = divmod(s, 3600); m, s = divmod(reste, 60)
        return f"{h} h {m:02d} min" if h else (f"{m} min {s:02d} s" if m else f"{s} s")

    def mise_a_jour(self, t_simule, force=False):
        maintenant = _horloge.time()
        if not force and maintenant - self.dernier < self.intervalle:
            return                                        # pas plus d'un affichage par seconde
        self.dernier = maintenant
        frac = min(max(t_simule / self.duree, 0.0), 1.0) if self.duree > 0 else 1.0
        ecoule = maintenant - self.t0
        restant = ecoule * (1 - frac) / frac if frac > 0 else float("nan")
        plein = int(round(frac * self.largeur))
        barre = "#" * plein + "." * (self.largeur - plein)   # caractères simples : console Windows
        txt_restant = self.format_duree(restant) if frac > 0 else "?"
        print(f"\r  {self.nom:<22} [{barre}] {frac*100:5.1f} %  jour {t_simule/86400:5.1f}/{self.duree/86400:.1f}"
              f"  écoulé {self.format_duree(ecoule)}  restant ≈ {txt_restant}    ", end="", flush=True)

    def terminer(self, t_simule):
        self.mise_a_jour(t_simule, force=True)
        print()                                           # passe à la ligne suivante


VERSION_MOTEUR = "hamopy corrigé : pas calés (caler_sur), dernier pas corrigé"


def calcul_dirichlet(mesh_in, clim_in, init_in, time_in, pas_sortie=None, chrono=None, caler_sur=None):
    """
    Lance une simulation (même usage que hamopy.algorithm.calcul).

    mesh_in    : Mesh(materials, sizes, nbr_elements) — l'éprouvette découpée en éléments
    clim_in    : [condition face exposée, condition arrière] (Boundary 'Dirichlet' ou 'Fourier')
    init_in    : {'T': kelvins, 'HR': 0-1} — état de départ (T en kelvins)
    time_in    : Time('variable', delta_t, t_max, iter_max, delta_min, delta_max)
    pas_sortie : None → état gardé à chaque pas ; un nombre de secondes → état interpolé à
                 intervalle régulier.
    chrono     : None → rien n'est affiché ; un objet Chronometre → barre d'avancement.
    caler_sur  : None → pas de temps libres ; un nombre de secondes → aucun pas ne franchit un
                 multiple de caler_sur.

    Renvoie un dictionnaire : 'x' (positions), 't' (temps), 'T' (K), 'HR', 'PC', 'PV', 'U',
    et 'delta_suivant' : le pas que le calcul aurait pris ensuite (pour reprendre une tranche).
    """
    mesh, clim, init, time = (copy.deepcopy(o) for o in (mesh_in, clim_in, init_in, time_in))
    N = mesh.nbr_nodes
    U = initialisation(init, mesh)                 # état courant (vecteur [p_c..., T...])
    sortie_t, sortie_U = [0.0], [U.copy()]          # l'état de départ correspond à t = 0
    prochaine = pas_sortie or 0.0
    t_prec, U_prec = 0.0, U.copy()
    # Remarque : time.t désigne la FIN du pas en cours de calcul (hamopy démarre à t = delta_t).

    def caler():
        """Raccourcit le pas en cours pour qu'il ne dépasse ni la prochaine borne caler_sur, ni t_max.
        Renvoie (pas voulu par l'algorithme adaptatif, pas réellement pris)."""
        voulu = time.delta
        if t_prec < time.end - 1e-9:
            fin_pas = time.end
            if caler_sur:
                fin_pas = min(fin_pas, (np.floor(t_prec / caler_sur + 1e-9) + 1) * caler_sur)
            if time.t > fin_pas:
                # pas raccourci : fin et durée du pas mises à jour ensemble
                time.t, time.delta = fin_pas, fin_pas - t_prec
        return voulu, time.delta

    delta_voulu, delta_pris = caler()
    while time.t <= time.end:
        nbr_iter, conv_t, conv_p = 0, 1, 1
        U_old = U.copy()
        S_old = mesh.system_conserv(U_old[:N], U_old[N:])
        # valeurs imposées à la surface pour ce pas (données horaires interpolées)
        for i in range(2):
            if clim[i].type == 'Dirichlet':
                U[i * (N - 1)] = ham.p_c(min(clim[i].HR(time.t), PHI_MAX), clim[i].T(time.t))
                U[i * (N - 1) + N] = clim[i].T(time.t)
        U_debut = U.copy()
        while conv_t > 1e-4 or conv_p > 1e-4 or nbr_iter <= 1:
            nbr_iter += 1
            if time.method == 'variable' and nbr_iter > time.iter_max:
                time.try_again(2, None); U = U_debut.copy(); nbr_iter = 0     # pas trop grand : on le divise
                if time.stop: break
                continue
            P, T = U[:N], U[N:]
            P_new, T_new = _iteration_dirichlet(P, T, S_old, time, mesh, clim)
            if solution_not_acceptable(P=P_new, T=T_new):
                time.try_again(10, None)
                if time.stop: break
                U = U_debut.copy(); nbr_iter = 0
                continue
            conv_p = np.sum((P_new - P) ** 2) / np.sum(P ** 2)
            conv_t = np.sum((T_new - T) ** 2) / np.sum(T ** 2)
            U = np.concatenate((P_new, T_new))
        if time.stop:
            print("Convergence non atteinte : calcul arrêté à t =", time.t, "s")
            break
        # --- enregistrement ---
        if pas_sortie is None:
            sortie_t.append(time.t); sortie_U.append(U.copy())
        else:
            while prochaine <= time.t:                 # interpolation aux instants de sortie
                a = (prochaine - t_prec) / (time.t - t_prec) if time.t > t_prec else 1.0
                sortie_t.append(prochaine); sortie_U.append((1 - a) * U_prec + a * U)
                prochaine += pas_sortie
        t_prec, U_prec = time.t, U.copy()
        if chrono is not None:
            chrono.mise_a_jour(t_prec)
        # pas raccourci par caler() et accepté : on repart du pas voulu
        if time.delta == delta_pris:
            time.delta = delta_voulu
        time.next_step(nbr_iter)
        delta_voulu, delta_pris = caler()

    if chrono is not None:
        chrono.terminer(t_prec)
    Us = np.array(sortie_U)
    return {'x': mesh.x, 't': np.array(sortie_t), 'U': Us, 'T': Us[:, N:], 'PC': Us[:, :N],
            'HR': ham.HR(Us[:, :N], Us[:, N:]), 'PV': ham.p_v(Us[:, :N], Us[:, N:]),
            'delta_suivant': float(delta_voulu)}
