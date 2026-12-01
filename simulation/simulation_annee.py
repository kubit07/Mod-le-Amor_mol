"""
simulation_annee.py — Simule une période réelle à partir de mesures horaires de surface (T et HR).

Étapes : lecture et nettoyage de la série ; scénario d'eau ; simulation de chaque éprouvette par tranches
avec points de sauvegarde ; résultats horaires (T, HR, eau, déformation, gel) à 0,5 / 1,3 / 2,6 cm ; figure.

Scénarios d'eau :
  "vapeur"  : HR mesurée imposée à la surface, plafonnée à HR_MAX_VAPEUR (pas d'eau liquide) → borne basse.
  "mouille" : HR ≥ SEUIL_HR pendant au moins DUREE_MIN_H heures → surface saturée → borne haute.

Lancer (depuis la racine du projet, après « pip install -e . ») :
  python simulation/simulation_annee.py                 → fichier de mesures défini ci-dessous (moteur mol)
  python simulation/simulation_annee.py --demo          → année fictive
  python simulation/simulation_annee.py --moteur hamopy → moteur de référence (suffixe « _hamopy »)

Points de sauvegarde : dans resultats/<éprouvette>_<scénario>/, tranche_<n°>_<année>.csv (résultats horaires)
et tranche_<n°>_<année>.npz (état de la pierre). Relancer reprend après la dernière tranche complète ;
supprimer le dossier pour tout recalculer. Les tranches sont assemblées dans resultats/<éprouvette>_<scénario>.csv.
"""
import os, sys, hashlib, inspect, json, time as chrono
# OpenBLAS à un seul fil (moins de mémoire, mêmes résultats) ; à fixer avant l'import de numpy.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)                # racine du projet : donnees/ et resultats/
from moteur import amor_modele as am
# Moteur : « mol » (production, amor_mol.py) ou « hamopy » (référence, amor_hamopy.py) ;
# option --moteur ou variable AMOR_MOTEUR. Résultats de hamopy suffixés « _hamopy ».
MOTEUR = (sys.argv[sys.argv.index("--moteur") + 1] if "--moteur" in sys.argv
          else os.environ.get("AMOR_MOTEUR", "mol"))
if MOTEUR == "hamopy":
    from moteur.amor_hamopy import maillage_eprouvette, calcul_dirichlet, PHI_MAX, Chronometre, VERSION_MOTEUR
elif MOTEUR == "mol":
    from moteur.amor_mol import maillage_eprouvette, calcul_dirichlet, PHI_MAX, Chronometre, VERSION_MOTEUR
else:
    raise ValueError(f"moteur inconnu : {MOTEUR!r} (« hamopy » ou « mol »)")
SUFFIXE_MOTEUR = "" if MOTEUR == "mol" else "_" + MOTEUR
from hamopy import ham_library as ham
from hamopy.classes import Mesh, Boundary, Time
from hamopy.postpro import evolution

# =============================================================================
# RÉGLAGES — à adapter
# =============================================================================
FICHIER_DONNEES = os.path.join(RACINE, "donnees", "mesures_surface.xlsx")   # mesures horaires de surface
FEUILLE         = 0          # numéro ou nom de la feuille Excel
COL_DATE        = "Date Heure"  # nom de la colonne date/heure
COL_T           = "T"        # nom de la colonne de température (°C)
COL_HR          = "HR"       # nom de la colonne d'humidité relative (%)
DEBUT           = "2018-07-01"           # début de la période simulée (None = début des données)
FIN             = "2018-07-31 23:00"     # fin de la période simulée (None = fin des données)
EPROUVETTES     = ["Courville", "Savonnières", "Lithomex+Courville", "Lithomex+Savonnières"]
SCENARIO        = "vapeur"   # "vapeur" ou "mouille"
SEUIL_HR        = 0.95       # hypothèse de mouillage : seuil d'humidité (0-1)
DUREE_MIN_H     = 3          # ... maintenu au moins tant d'heures
TROU_MAX_H      = 6          # trous plus courts : comblés par interpolation ; plus longs : signalés
T_REF           = 20.0       # température de référence pour la déformation thermique (°C)
TRANCHE_JOURS   = 365        # points de sauvegarde : une tranche = tant de jours (None = tout d'un coup)
# Pas de temps de hamopy (s) ; mol choisit ses pas lui-même (tolérance RTOL).
# caler_sur = "tranches" : aucun pas ne franchit une frontière de tranche (même résultat avec ou sans tranches).
PAS_TEMPS       = dict(delta_t=60, iter_max=12, delta_min=1e-3, delta_max=300, caler_sur="tranches")
HR_MAX_VAPEUR   = 0.98       # scénario « vapeur » : plafond de l'HR de surface — [ESTIMÉ], sensibilité 0,97 / 0,99
DOSSIER_SORTIE  = os.path.join(RACINE, "resultats")


# =============================================================================
# 1. LECTURE ET NETTOYAGE DES DONNÉES
# =============================================================================
def lire_ibutton(fichier=FICHIER_DONNEES):
    """Lit le fichier de mesures ; renvoie une série horaire propre : colonnes 'T' (°C) et 'HR' (0-1)."""
    df = pd.read_excel(fichier, sheet_name=FEUILLE)
    col_date = COL_DATE or df.columns[0]
    df[col_date] = pd.to_datetime(df[col_date])
    serie = df.set_index(col_date)[[COL_T, COL_HR]].rename(columns={COL_T: "T", COL_HR: "HR"})
    return nettoyer(serie)


def nettoyer(serie):
    serie = serie.apply(pd.to_numeric, errors="coerce").resample("1h").mean()   # pas horaire
    if serie["HR"].max() > 1.5:                       # HR donnée en % → fraction
        serie["HR"] = serie["HR"] / 100.0
    # trous courts comblés par interpolation linéaire ; trous longs signalés
    manque = serie["T"].isna() | serie["HR"].isna()
    groupes = (manque != manque.shift()).cumsum()
    longs = manque.groupby(groupes).sum()
    longs = longs[longs > TROU_MAX_H]
    if len(longs):
        print(f"  ATTENTION : {len(longs)} trou(s) de plus de {TROU_MAX_H} h "
              f"(le plus long : {int(longs.max())} h) — comblés par interpolation, à vérifier.")
    serie = serie.interpolate(limit_direction="both")
    serie["HR"] = serie["HR"].clip(0.05, PHI_MAX)      # bornes physiques
    return serie


def annee_fictive(jours=365, debut="2018-06-01"):
    """Série horaire réaliste (saisons, jours/nuits, bruit) pour tester la chaîne sans données."""
    rng = np.random.default_rng(1)
    h = np.arange(jours * 24)
    T = 11 + 8 * np.sin(2 * np.pi * h / 8760 - 1.8) + 5 * np.sin(2 * np.pi * h / 24 - 2) + rng.normal(0, 1, h.size)
    HR = 0.78 - 0.15 * np.sin(2 * np.pi * h / 24 - 2) + 0.06 * rng.normal(0, 1, h.size)
    idx = pd.date_range(debut, periods=h.size, freq="1h")
    return nettoyer(pd.DataFrame({"T": T, "HR": HR}, index=idx))


# =============================================================================
# 2. HYPOTHÈSE DE MOUILLAGE
# =============================================================================
def plafonner_vapeur(serie, hr_max=HR_MAX_VAPEUR):
    """Scénario « vapeur » : HR de surface plafonnée à hr_max (pas d'eau liquide imposée à la surface)."""
    s = serie.copy()
    n = int((s["HR"] > hr_max).sum())
    s["HR"] = s["HR"].clip(upper=hr_max)
    print(f"  scénario vapeur : HR plafonnée à {hr_max:g} pendant {n} h ({100 * n / len(s):.1f} % du temps)")
    return s


def appliquer_mouillage(serie, seuil=SEUIL_HR, duree_min=DUREE_MIN_H):
    """Met HR à la saturation pendant les épisodes où HR ≥ seuil au moins duree_min heures."""
    s = serie.copy()
    haut = s["HR"] >= seuil
    groupes = (haut != haut.shift()).cumsum()
    longueur = haut.groupby(groupes).transform("sum")
    episode = haut & (longueur >= duree_min)
    s.loc[episode, "HR"] = PHI_MAX
    print(f"  hypothèse de mouillage : {int(episode.sum())} h « surface mouillée » "
          f"({100 * episode.mean():.1f} % du temps)")
    return s


# =============================================================================
# 3. SIMULATION D'UNE ÉPROUVETTE, PAR TRANCHES (POINTS DE SAUVEGARDE)
# =============================================================================
# Réglages du maillage : les valeurs par défaut de maillage_eprouvette (une seule source de vérité)...
MAILLAGE = {k: v.default for k, v in inspect.signature(maillage_eprouvette).parameters.items()
            if v.default is not inspect.Parameter.empty}
# ... sauf pour mol : maillage 4 fois plus fin (0,0625 mm sur le 1er cm, puis 0,125 mm).
MAILLAGE_MOL = {"dx_fin": 0.0000625, "dx": 0.000125}
if MOTEUR == "mol":
    MAILLAGE.update(MAILLAGE_MOL)


def decouper(serie, tranche_jours=TRANCHE_JOURS):
    """
    Bornes des tranches (indices de la série horaire) : la tranche k va de bornes[k] à bornes[k+1] inclus.
    L'heure frontière est écrite une seule fois, dans la tranche k+1.
    """
    n = len(serie)
    if not tranche_jours:
        return [0, n - 1]
    pas = int(round(tranche_jours * 24))               # série horaire (voir nettoyer)
    return list(range(0, n - 1, pas)) + [n - 1]


def empreinte(morceau, nom_eprouvette, scenario, maillage, pas_temps, hr_max_vapeur):
    """
    Signature de tout ce qui détermine le résultat d'une tranche (reprise refusée si elle change) :
    données de la tranche, matériaux et épaisseurs, maillage, pas de temps, VERSION_MOTEUR,
    scénario, SEUIL_HR, DUREE_MIN_H, PHI_MAX, HR_MAX_VAPEUR, T_REF.
    """
    couches = am.EPROUVETTES[nom_eprouvette]
    reglages = {"couches": couches,
                "materiaux": {nm: am.MATERIAUX[nm] for nm, _ in couches},
                "maillage": maillage, "pas_temps": pas_temps, "moteur": VERSION_MOTEUR,
                "scenario": scenario, "SEUIL_HR": SEUIL_HR, "DUREE_MIN_H": DUREE_MIN_H,
                "PHI_MAX": PHI_MAX, "T_REF": T_REF, "HR_MAX_VAPEUR": hr_max_vapeur}
    h = hashlib.sha1(json.dumps(reglages, sort_keys=True, default=repr).encode())
    h.update(np.ascontiguousarray(morceau[["T", "HR"]].to_numpy(dtype=float)).tobytes())
    h.update(f"{morceau.index[0]}|{morceau.index[-1]}|{len(morceau)}".encode())
    return h.hexdigest()


def lire_etat(fichier_npz, mesh):
    """État de la pierre en fin de tranche → (dictionnaire d'initialisation du moteur, pas de reprise)."""
    with np.load(fichier_npz, allow_pickle=False) as e:
        x, T, HR, PC, delta = e["x"], e["T"], e["HR"], e["PC"], float(e["delta_suivant"])
    # l'état doit avoir été enregistré sur les mêmes nœuds
    if len(x) != mesh.nbr_nodes or np.max(np.abs(x - mesh.x)) > 1e-12:
        raise RuntimeError(f"{fichier_npz} : les nœuds enregistrés ne correspondent pas au maillage actuel. "
                           "Supprimer le dossier de l'éprouvette pour tout recalculer.")
    # amor_mol relit PC ; hamopy relit HR
    return {"x": x, "T": T, "HR": HR, "PC": PC}, delta   # T en kelvins


def simuler(serie, nom_eprouvette, dossier=DOSSIER_SORTIE, scenario=SCENARIO,
            tranche_jours=TRANCHE_JOURS, maillage=None, pas_temps=None, hr_max_vapeur=HR_MAX_VAPEUR):
    """
    Simule une éprouvette sur toute la série, tranche par tranche, avec reprise automatique.
    serie         : série nettoyée (T °C, HR 0-1) ; le scénario (vapeur / mouille) est appliqué ici.
    dossier       : dossier de sortie ; scenario : "vapeur" ou "mouille" ; tranche_jours : durée d'une tranche (j).
    maillage      : None → réglages par défaut de maillage_eprouvette ; sinon dict qui en remplace une partie.
    pas_temps     : None → PAS_TEMPS ; sinon dict qui en remplace une partie (ex. {"delta_max": 600}).
    Renvoie (résultats horaires assemblés, chemin du CSV assemblé).
    """
    if scenario == "vapeur":
        serie = plafonner_vapeur(serie, hr_max_vapeur)
    elif scenario == "mouille":
        serie = appliquer_mouillage(serie)
    else:
        raise ValueError(f"SCENARIO inconnu : {scenario!r} (« vapeur » ou « mouille »)")
    reg_maillage = {**MAILLAGE, **(maillage or {})}
    reg_pas = {**PAS_TEMPS, **(pas_temps or {})}
    caler = reg_pas["caler_sur"]
    if caler == "tranches":                              # frontières de tranches (en s), ou aucune
        caler = int(round(tranche_jours * 24)) * 3600 if tranche_jours else None
    dossier_ep = os.path.join(dossier, f"{nom_eprouvette}_{scenario}{SUFFIXE_MOTEUR}")
    os.makedirs(dossier_ep, exist_ok=True)
    mesh = maillage_eprouvette(nom_eprouvette, **reg_maillage)
    bornes = decouper(serie, tranche_jours)
    nt = len(bornes) - 1
    t_abs = (serie.index - serie.index[0]).total_seconds().values     # s depuis le début de la période

    # --- liste des tranches : morceau de série, fichiers, empreinte ---
    tranches = []
    for k in range(nt):
        a, b = bornes[k], bornes[k + 1]
        morceau = serie.iloc[a:b + 1]
        base = os.path.join(dossier_ep, f"tranche_{k + 1:03d}_{morceau.index[0].year}")
        tranches.append(dict(k=k, a=a, b=b, morceau=morceau, csv=base + ".csv", npz=base + ".npz",
                             empreinte=empreinte(morceau, nom_eprouvette, scenario, reg_maillage, reg_pas,
                                                 hr_max_vapeur if scenario == "vapeur" else None)))

    # --- reprise : tranches déjà terminées (suite continue depuis la première) ---
    faites = 0
    for tr in tranches:
        if not (os.path.exists(tr["npz"]) and os.path.exists(tr["csv"])):
            break
        with np.load(tr["npz"], allow_pickle=False) as e:
            if str(e["empreinte"]) != tr["empreinte"]:
                raise RuntimeError(f"{tr['npz']} a été calculé avec d'autres données ou réglages (matériaux, "
                                   "maillage, période, colonnes, scénario, mouillage...). Reprise refusée. "
                                   f"Supprimer {dossier_ep} pour tout recalculer.")
        faites += 1
    if faites:
        print(f"  reprise : {faites}/{nt} tranche(s) déjà calculée(s) dans {dossier_ep}")

    # --- calcul des tranches restantes ---
    t0 = chrono.time()
    for tr in tranches[faites:]:
        k, morceau = tr["k"], tr["morceau"]
        t_s = t_abs[tr["a"]:tr["b"] + 1] - t_abs[tr["a"]]            # temps LOCAL : 0 au début de la tranche
        duree = float(t_s[-1])
        # condition à la face exposée : fichier horaire (temps local en s, T en °C, HR 0-1)
        fichier_cl = os.path.join(dossier_ep, "_surface.txt")
        pd.DataFrame({"t": t_s, "T": morceau["T"].values, "HR": morceau["HR"].values}).to_csv(
            fichier_cl, sep="\t", index=False)
        clim = [Boundary("Dirichlet", file=fichier_cl, time="t", T="T", HR="HR"),     # face exposée : mesures
                Boundary("Fourier", T=20., HR=0.5, h_t=1e-12, h_m=1e-18)]              # arrière isolé et étanche
        if k == 0:
            init = {"T": morceau["T"].iloc[0] + 273.15,   # en kelvins
                    "HR": float(morceau["HR"].iloc[0])}   # départ à l'équilibre avec l'air de la première heure
            delta0 = reg_pas["delta_t"]
        else:
            # toujours relu sur disque (même chemin qu'une reprise), avec le pas où le calcul s'était arrêté
            init, delta0 = lire_etat(tranches[k - 1]["npz"], mesh)
        temps = Time("variable", delta_t=delta0, t_max=duree, iter_max=reg_pas["iter_max"],
                     delta_min=reg_pas["delta_min"], delta_max=reg_pas["delta_max"])
        res = calcul_dirichlet(mesh, clim, init, temps, pas_sortie=3600, caler_sur=caler,
                               chrono=Chronometre(duree, nom=f"{nom_eprouvette} {k + 1}/{nt}"))
        os.remove(fichier_cl)
        fin = res["t"][-1]
        if fin < duree - 1e-6:
            raise RuntimeError(f"{nom_eprouvette}, tranche {k + 1} : calcul arrêté avant la fin (jour "
                               f"{(t_abs[tr['a']] + fin) / 86400:.1f}). Les tranches précédentes sont conservées. "
                               "Essayer un maillage plus fin (maillage_eprouvette) ou vérifier les données.")

        # 1) résultats horaires ; l'heure frontière est laissée à la tranche suivante (sauf la dernière)
        sortie = extraire(res, mesh, morceau, t_s)
        if k < nt - 1:
            sortie = sortie.iloc[:-1]
        sortie.to_csv(tr["csv"])
        # 2) état en fin de tranche, écrit en dernier via un .tmp puis renommé (présence = tranche complète)
        tmp = tr["npz"] + ".tmp"
        with open(tmp, "wb") as f:
            np.savez(f, x=res["x"], PC=res["PC"][-1], T=res["T"][-1], HR=res["HR"][-1],
                     delta_suivant=res["delta_suivant"], t=t_abs[tr["b"]], date=str(morceau.index[-1]), empreinte=tr["empreinte"],
                     eprouvette=nom_eprouvette, scenario=scenario)
        os.replace(tmp, tr["npz"])
        print(f"    tranche {k + 1}/{nt} enregistrée ({morceau.index[0]:%Y-%m-%d} → {morceau.index[-1]:%Y-%m-%d})")
    if faites < nt:
        print(f"  {nom_eprouvette} : {nt - faites} tranche(s) calculée(s) en "
              f"{Chronometre.format_duree(chrono.time() - t0)}")

    # --- assemblage de toutes les tranches en un seul CSV ---
    sortie = pd.concat([pd.read_csv(tr["csv"], index_col=0, parse_dates=True) for tr in tranches])
    if not sortie.index.equals(serie.index):
        raise RuntimeError(f"{nom_eprouvette} : l'assemblage des tranches ne couvre pas exactement la période.")
    fichier = os.path.join(dossier, f"{nom_eprouvette}_{scenario}{SUFFIXE_MOTEUR}.csv")
    sortie.to_csv(fichier)
    return sortie, fichier


def extraire(res, mesh, morceau, t_s):
    """Résultats horaires aux profondeurs des capteurs (T, HR, eau, déformation, gel) pour une tranche."""
    sortie = pd.DataFrame(index=morceau.index)
    sortie["T_surface"] = morceau["T"].values
    sortie["HR_surface"] = morceau["HR"].values
    for z in am.PROFONDEURS_CM:
        x = z / 100.0
        mat = mesh.find_material(x)                                   # matériau à cette profondeur
        T_K = evolution(res, "T", x, t_s)
        HR = np.clip(evolution(res, "HR", x, t_s), 1e-6, PHI_MAX)
        w = mat.w(ham.p_c(HR, T_K), T_K)
        sortie[f"T_{z:g}cm"] = T_K - 273.15
        sortie[f"HR_{z:g}cm"] = HR
        sortie[f"w_{z:g}cm"] = w
        sortie[f"materiau_{z:g}cm"] = mat.name
        # déformation (mm/m) : thermique α_T·ΔT + hydrique ε_h·g(w) — voir am.deformation
        sortie[f"eps_T_{z:g}cm"], sortie[f"eps_H_{z:g}cm"] = am.deformation(T_K - 273.15, w, mat.name, T_REF)
        sortie[f"gel_{z:g}cm"] = (T_K - 273.15 < 0)                 # indicateur brut (eau à croiser)
    return sortie


def figure(sortie, nom, dossier=DOSSIER_SORTIE):
    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    ax[0].plot(sortie.index, sortie["T_surface"], "k:", lw=0.6, label="surface (mesure)")
    for z, c in zip(am.PROFONDEURS_CM, ("tab:blue", "tab:red", "tab:green")):
        ax[0].plot(sortie.index, sortie[f"T_{z:g}cm"], c, lw=0.7, label=f"{z} cm")
        ax[1].plot(sortie.index, sortie[f"w_{z:g}cm"], c, lw=0.8, label=f"{z} cm")
        ax[2].plot(sortie.index, sortie[f"eps_T_{z:g}cm"] + sortie[f"eps_H_{z:g}cm"], c, lw=0.7, label=f"{z} cm")
    ax[0].set_ylabel("Température (°C)"); ax[1].set_ylabel("Eau (kg/m³)"); ax[2].set_ylabel("Déformation (mm/m)")
    for a in ax: a.legend(fontsize=8, loc="upper right"); a.grid(alpha=0.3)
    ax[0].set_title(f"{nom} — scénario « {SCENARIO} »")
    fig.tight_layout(); fig.savefig(os.path.join(dossier, f"{nom}_{SCENARIO}{SUFFIXE_MOTEUR}.png"), dpi=110); plt.close(fig)


# =============================================================================
# 4. PROGRAMME PRINCIPAL
# =============================================================================
if __name__ == "__main__":
    demo = "--demo" in sys.argv or not os.path.exists(FICHIER_DONNEES)
    if demo:
        print("Mode démonstration : année fictive (aucun fichier de mesures trouvé ou --demo).")
        serie = annee_fictive(jours=int(sys.argv[sys.argv.index("--jours") + 1]) if "--jours" in sys.argv else 365)
    else:
        print(f"Lecture de {FICHIER_DONNEES} (colonnes {COL_T}, {COL_HR})")
        serie = lire_ibutton()
        serie = serie.loc[DEBUT:FIN]                    # période choisie dans les RÉGLAGES
        if serie.empty:
            raise ValueError(f"Aucune donnée entre DEBUT={DEBUT} et FIN={FIN}.")
    print(f"  période : {serie.index[0]} → {serie.index[-1]} ({len(serie)} heures)")
    print(f"  moteur : {MOTEUR} ({VERSION_MOTEUR}) ; maillage {MAILLAGE}")
    if SCENARIO == "mouille" and MOTEUR == "mol":
        print("  scénario « mouille » : calcul long (pierre saturée, pas du solveur de l'ordre de 15 s).")
    elif SCENARIO == "mouille":
        print("  ATTENTION : scénario « mouille » non terminé par hamopy (front d'eau trop raide) ;")
        print("  utiliser le moteur mol.")
    # le traitement du scénario (plafond vapeur ou mouillage) est appliqué dans simuler()
    t_global = chrono.time()
    for i, nom in enumerate(EPROUVETTES, 1):
        print(f"Éprouvette {i}/{len(EPROUVETTES)} : {nom}")
        sortie, fichier = simuler(serie, nom)
        figure(sortie, nom)
        print(f"    → {fichier}")
    print(f"Terminé : {len(EPROUVETTES)} éprouvettes en {Chronometre.format_duree(chrono.time() - t_global)}.")
