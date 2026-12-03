"""
amor_modele.py — Physique de la pierre : paramètres des matériaux, lois de Künzel (1995), déformation.

Éprouvette de pierre de 4,5 cm : face exposée soumise à une série horaire (T, HR), face arrière isolée,
résultats aux profondeurs 0,5 / 1,3 / 2,6 cm.

Équations : Benkhaled et al. (2021), réduites à un calcaire sans transfert d'air, avec l'humidité relative
comme potentiel (Künzel, 1995).

Étiquettes des paramètres :
    [MESURÉ]      mesuré sur ces matériaux
    [DÉDUIT]      calculé à partir d'une mesure
    [LITTÉRATURE] valeur de la littérature, non mesurée sur ces matériaux
    [ESTIMÉ]      hypothèse de travail
"""
import numpy as np


# =============================================================================
# RÉFÉRENCES
# =============================================================================
REFERENCES = {
    "HUBY2021":      "Huby E. (2021), thèse de doctorat",
    "HUBY2022":      "Huby et al. (2022), J. Cultural Heritage 58:12-22, https://doi.org/10.1016/j.culher.2022.09.010",
    "BENKHALED2021": "Benkhaled et al. (2021), Materials 14:6903, https://doi.org/10.3390/ma14226903",
    "KUNZEL1995":    "Künzel H.M. (1995), Simultaneous Heat and Moisture Transport in Building Components, Fraunhofer IRB, https://publica.fraunhofer.de/handle/publica/288145",
    "IOP2020":       "Study of effect of moisture and temperature on thermal properties of limestone (hot-disk), IOP Conf. Ser. Mater. Sci. Eng. 863:012014, https://doi.org/10.1088/1757-899X/863/1/012014",
    "BUILDINGS2022": "Mathematical Modelling for Predicting Thermal Properties of Selected Limestone, Buildings 12:2063, https://doi.org/10.3390/buildings12122063",
    "BE2025":        "The hygrothermal properties of stone used in traditional construction: a Western European case study, Building and Environment (2025), https://doi.org/10.1016/j.buildenv.2025.112811",
    "NFEN1936":      "Fiche Savonnières (essais NF EN 1936) : https://www.stonecontact.com/savonnieres-limestone/s4225",
    "ROELS2000":     "Roels et al. (2000), Geophys. Res. Lett. 27:3533-3536, https://doi.org/10.1029/2000GL008493",
    "HOFHEINZ2025":  "Hofheinz et al. (2025), Building and Environment 276:112855, https://doi.org/10.1016/j.buildenv.2025.112855 (calcaire de Portland, w80 = 2,78 kg/m³)",
    "PESTRE2022":    "Pestre et al. (2022), J. Mater. Civ. Eng. 34(4), https://doi.org/10.1061/(ASCE)MT.1943-5533.0004158 (Tab. 8 : paramètres GAB, dont Savonnières)",
    "ALOMARI2015":   "Al-Omari et al. (2015), Engineering Geology 185:71-80, https://doi.org/10.1016/j.enggeo.2014.11.018",
    "MESURE2026":    "Mesure non publiée (2026) : teneur en eau à 80 % HR, méthode des sels saturés, branche de sorption supposée ; Courville 0,20 % massique, Savonnières 0,17 % massique ; conversion w80 = (w80 % / 100) × ρ_s ; unité (% massique) à confirmer",
}

# =============================================================================
# CONSTANTES PHYSIQUES
# =============================================================================
# Les constantes de l'eau du calcul (ρ_l, c_eau, L_v, R_v) sont celles de hamopy (hamopy/ham_library.py).
P_ATM     = 101325.0  # P     Pa         pression atmosphérique normale, supposée constante dans les pores
DELTA_AIR = 2.0e-7    # δ_air kg/(m·s·Pa·K^0.81)  perméabilité de l'air libre à la vapeur : δ_air = 2e-7·T^0,81/P (Künzel (1995), éq. 9)
RHO_CALCITE = 2710.0  # ρ_min kg/m³      masse volumique de la calcite pure, sert à déduire ρ_s = ρ_min·(1−ε)

# =============================================================================
# PARAMÈTRES DES MATÉRIAUX
# =============================================================================
# Clés (même ordre dans les trois matériaux) :
#   lam0        λ0, conductivité thermique à sec [W/(m·K)]
#   cp          c_p, capacité thermique massique [J/(kg·K)]
#   porosite    ε, porosité totale à l'eau [—]
#   rho_mineral ρ_min, masse volumique de la phase solide sans pores [kg/m³]
#   b_lam       b, supplément de conductivité par % massique d'eau [%/M-%] : λ = λ0(1 + b·w/ρ_s)
#   w_f         teneur en eau capillaire [kg/m³]
#   A_huby      A, coefficient de capillarité [g/(cm²·h^0,5)] ; converti en SI dans « A »
#   mu          µ, facteur de résistance à la diffusion de vapeur [—] : δ = δ_air/µ
#   w80_frac    w80/w_f [—] : teneur en eau à 80 % HR, en fraction de w_f ; cale l'isotherme de Künzel
#   alpha_T     α_T, dilatation thermique [1e-6/K] (post-traitement)
#   eps_h       ε_h, dilatation hydrique à saturation [mm/m] (post-traitement)
#
# Plages pour l'analyse de sensibilité :
#   b_lam                 4 / 6 / 8          Künzel (1995), Tab. 4
#   cp                    800 / 850 / 920    IOP2020, BUILDINGS2022
#   lam0 Lithomex         0,4 / 0,55 / 0,7   Huby (2021), Tab. 4.7
#   rho_mineral Lithomex  2600 / 2650 / 2710 quartz à calcite
#   w80 Courville et Savonnières : plage à fixer avec l'incertitude de la mesure

MATERIAUX = {
    "Courville": {
        # --- thermique ---
        "lam0":       1.6,     # λ0 — W/(m·K)  [MESURÉ] Huby (2021), Tab. 4.7
        "cp":         850.0,   # c_p — J/(kg·K) [LITTÉRATURE] calcaires : 750–920 → IOP2020, BUILDINGS2022
        "porosite":   0.174,   # ε — —        [MESURÉ] Huby (2021), Tab. 2.1
        "rho_mineral": RHO_CALCITE,  # ρ_min — [LITTÉRATURE] calcite (> 90 % CaCO3, Huby (2021))
        "b_lam":      6.0,     # b — %/M-%    [LITTÉRATURE] Künzel (1995), Tab. 4 (4 à 8) ; BE2025
        # --- hydrique ---
        "w_f":        161.0,   # w_f — kg/m³    [DÉDUIT] porosité 48 h 16,1 % (Huby (2021), Tab. 2.13) × ρ_eau
        "A_huby":     0.17,    # A — g/(cm²·h^0.5) [MESURÉ] Huby (2021), Tab. 2.13
        "mu":         64.5,    # µ — —        [MESURÉ] Huby (2021), Tab. 2.5 : 64,5 ± 0,8 (coupelle humide, NF EN 15803)
        "w80_frac":   4.5 / 161.0,   # w80/w_f — —    [MESURÉ, UNITÉ À CONFIRMER] w80 = 4,5 kg/m³ → MESURE2026 : 0,20 % massique × ρ_s 2238
        # --- déformation (post-traitement) ---
        "alpha_T":    8.2,     # α_T — 1e-6/K   [MESURÉ] Huby (2021), Tab. 2.7 : 8,2 ± 0,1 à sec ; humide 8,9 (Tab. 2.9)
        "eps_h":      0.23,    # ε_h — mm/m     [MESURÉ] Huby (2021), Tab. 2.6 : 0,23 ± 0,04
    },
    "Savonnières": {
        "lam0":       1.2,     # λ0 — [MESURÉ] Huby (2021), Tab. 4.7
        "cp":         850.0,   # c_p — [LITTÉRATURE] → IOP2020, BUILDINGS2022
        "porosite":   0.291,   # ε — [MESURÉ] Huby (2021), Tab. 2.1
        "rho_mineral": RHO_CALCITE,  # ρ_min — [LITTÉRATURE] calcite (> 96 % CaCO3, Huby (2021)) ; contrôle : NFEN1936
        "b_lam":      6.0,     # b — [LITTÉRATURE] Künzel (1995), Tab. 4 ; BE2025
        "w_f":        215.0,   # w_f — [DÉDUIT] porosité 48 h 21,5 % (Huby (2021), Tab. 2.13) × ρ_eau
        "A_huby":     0.49,    # A — [MESURÉ] Huby (2021), Tab. 2.13
        "mu":         43.2,    # µ — [MESURÉ] Huby (2021), Tab. 2.5 : 43,2 ± 2,3
        "w80_frac":   3.3 / 215.0,   # w80/w_f — [MESURÉ, UNITÉ À CONFIRMER] w80 = 3,3 kg/m³ → MESURE2026 : 0,17 % massique × ρ_s 1921
        "alpha_T":    1.0,     # α_T — [MESURÉ] Huby (2021), Tab. 2.7 : 1,0 ± 0,1 ; humide 2,2 (Tab. 2.9)
        "eps_h":      0.01,    # ε_h — [MESURÉ] Huby (2021), Tab. 2.6 : 0,01 ± 0,01
    },
    "Lithomex": {
        "lam0":       0.55,    # λ0 — [MESURÉ, INCERTAIN] Huby (2021), Tab. 4.7 : 0,4 et 0,7, moyenne
        "cp":         850.0,   # c_p — [LITTÉRATURE] → IOP2020, BUILDINGS2022 (valeur de calcaire)
        "porosite":   0.259,   # ε — [MESURÉ] Huby (2021), Tab. 2.1
        "rho_mineral": 2650.0, # ρ_min — [ESTIMÉ] mortier chaux + ciment + sable (Huby (2021)) ; valeur du quartz
        "b_lam":      6.0,     # b — [LITTÉRATURE] Künzel (1995), Tab. 4
        "w_f":        116.0,   # w_f — [DÉDUIT] porosité 48 h 11,6 % (Huby (2021), Tab. 2.13) × ρ_eau
        "A_huby":     0.07,    # A — [MESURÉ] Huby (2021), Tab. 2.13
        "mu":         52.9,    # µ — [MESURÉ] Huby (2021), Tab. 2.5 : 52,9 ± 2,1
        "w80_frac":   0.01,    # w80/w_f — [ESTIMÉ] w80 ≈ 1,2 kg/m³ ; aucune donnée publiée
        "alpha_T":    5.2,     # α_T — [MESURÉ] Huby (2021), Tab. 2.7 : 5,2 ± 0,01 ; humide 8,9 (Tab. 2.9)
        "eps_h":      0.39,    # ε_h — [MESURÉ] Huby (2021), Tab. 2.6 : 0,39 ± 0,02 après 20 h, non stabilisé
    },
}

# --- Grandeurs déduites -------------------------------------------------------
def completer(m):
    m["rho_s"] = m["rho_mineral"] * (1.0 - m["porosite"])   # ρ_s   [DÉDUIT] ρ_s = ρ_min (1 − ε), masse volumique sèche
    m["A"]     = m["A_huby"] * 10.0 / 60.0                   # A      kg/(m²·s^0.5) même A en unités SI
    m["w80"]   = m["w80_frac"] * m["w_f"]                    # w80    kg/m³ point de l'isotherme à 80 % HR
for _m in MATERIAUX.values():
    completer(_m)

# --- Éprouvettes (Huby (2021), §4.1) -------------------------------------------
PROFONDEURS_CM = (0.5, 1.3, 2.6)   # [MESURÉ] profondeurs des thermocouples
EPROUVETTES = {
    "Courville":            [("Courville", 0.045)],
    "Savonnières":          [("Savonnières", 0.045)],
    "Lithomex+Courville":   [("Lithomex", 0.010), ("Courville", 0.035)],     # couche de Lithomex de 1 cm
    "Lithomex+Savonnières": [("Lithomex", 0.010), ("Savonnières", 0.035)],
}

# =============================================================================
# FONCTIONS MATÉRIAU (relations constitutives)
# =============================================================================
def coef_b(w_f, w80):
    """Coefficient b de l'isotherme de Künzel (1995, éq. 7), calé pour que w(φ=0,8) = w80."""
    return 0.8 * (w_f - w80) / (0.8 * w_f - w80)

def isotherme(phi, w_f, w80):
    """Teneur en eau w(φ) [kg/m³] — Künzel (1995) éq. 7 : w = w_f (b−1) φ / (b − φ)."""
    b = coef_b(w_f, w80)
    return w_f * (b - 1.0) * phi / (b - phi)

def pente_isotherme(phi, w_f, w80):
    """ξ = dw/dφ [kg/m³] : capacité de stockage d'humidité (Benkhaled et al. (2021), éq. 14)."""
    b = coef_b(w_f, w80)
    return w_f * (b - 1.0) * b / (b - phi) ** 2

def delta_p(T_C, mu):
    """Perméabilité à la vapeur du matériau δ_p = δ_air/µ [kg/(m·s·Pa)] — Künzel (1995) éq. 9-10."""
    return DELTA_AIR * (T_C + 273.15) ** 0.81 / P_ATM / mu

def D_w(w, A, w_f):
    """Diffusivité liquide D_w(w) [m²/s] — Künzel (1995) éq. 24 : 3,8 (A/w_f)² · 1000^(w/w_f − 1)."""
    return 3.8 * (A / w_f) ** 2 * 1000.0 ** (np.clip(w, 0.0, w_f) / w_f - 1.0)

def lam_humide(w, lam0, b_lam, rho_s):
    """Conductivité en fonction de l'eau — Künzel (1995) éq. 27 : λ = λ0 (1 + b·w/ρ_s)."""
    return lam0 * (1.0 + b_lam * w / rho_s)

# =============================================================================
# DÉFORMATION (post-traitement) : ε = α ΔT + ε_h g(w)
# =============================================================================
def deformation(T_C, w, nom_materiau, T_ref):
    """Déformation libre [mm/m] d'un matériau.
        ε_T = α_T · (T − T_ref)          thermique (α_T en 1e-6/K → ×1e-3 pour des mm/m)
        ε_H = ε_h · g(w), g(w) = w/w_f    hydrique, bornée à w_f
    T_C, w : nombres ou tableaux (°C, kg/m³). T_ref : température de référence (°C). Renvoie (ε_T, ε_H)."""
    m = MATERIAUX[nom_materiau]
    eps_T = m["alpha_T"] * (np.asarray(T_C) - T_ref) * 1e-3
    eps_H = m["eps_h"] * np.clip(np.asarray(w) / m["w_f"], 0.0, 1.0)
    return eps_T, eps_H
