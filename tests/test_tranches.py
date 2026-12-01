"""
test_tranches.py — Tests des points de sauvegarde de simulation_annee.py : A continuité (un tenant contre tranches),
B coupure puis relance, C reprise refusée si w80 change. Données : année fictive (annee_fictive), Courville.
Lancer : python tests/test_tranches.py [--jours 4] [--tol-t T] [--eprouvette NOM] [--scenario vapeur|mouille]
         [--maillage x4] [--debut AAAA-MM-JJ]
"""
import sys, os, shutil, tempfile
import numpy as np
from moteur import amor_modele as am
from simulation import simulation_annee as sa


def option(nom, defaut):
    return sys.argv[sys.argv.index(nom) + 1] if nom in sys.argv else defaut


EPROUVETTE = option("--eprouvette", "Courville")
SCENARIO = option("--scenario", "vapeur")
# --maillage x4 : maillage 4 fois plus fin (celui d'amor_mol en production)
MAILLAGE = {"x4": {"dx_fin": 0.0000625, "dx": 0.000125}, None: None}[option("--maillage", None)]
# --debut : données iButton réelles à partir de cette date (nécessaire au scénario « mouille »)
DEBUT = option("--debut", None)
JOURS = int(option("--jours", 730))
TRANCHE = JOURS / 2                       # 2 tranches (365 jours pour le test complet)
TOL_T, TOL_W = 0.01, 0.01                 # °C, kg/m³
if "--tol-t" in sys.argv:                 # tolérance sur T fixée à la ligne de commande
    TOL_T = float(sys.argv[sys.argv.index("--tol-t") + 1])
print(f"Moteur : {sa.MOTEUR} ({sa.VERSION_MOTEUR})")
print(f"Éprouvette {EPROUVETTE}, scénario {SCENARIO}, maillage {MAILLAGE or 'production'}, "
      f"données {'iButton à partir du ' + DEBUT if DEBUT else 'année fictive'}")
_simuler = sa.simuler


def simuler(serie, nom, **kw):
    """sa.simuler avec le scénario et le maillage du test."""
    return _simuler(serie, nom, scenario=SCENARIO, maillage=MAILLAGE, **kw)


def donnees(jours):
    if DEBUT is None:
        return sa.annee_fictive(jours=jours)
    d = sa.lire_ibutton()
    return d.loc[DEBUT:].iloc[:int(jours * 24)]

BILAN = []
def verdict(nom, ok, detail):
    BILAN.append((nom, ok))
    print(f"   → {detail} : {'RÉUSSI' if ok else 'ÉCHEC'}")


def ecarts(s1, s2):
    """Écart maximal sur T et w aux trois profondeurs de mesure (Huby (2021))."""
    eT = max(np.max(np.abs(s1[f"T_{z:g}cm"] - s2[f"T_{z:g}cm"])) for z in am.PROFONDEURS_CM)
    eW = max(np.max(np.abs(s1[f"w_{z:g}cm"] - s2[f"w_{z:g}cm"])) for z in am.PROFONDEURS_CM)
    return eT, eW


VRAI_MOTEUR = sa.calcul_dirichlet


class Coupure(Exception):
    """Simule un arrêt brutal (Ctrl+C, coupure de courant) pendant le calcul."""


def moteur_coupe_apres(n_appels):
    """Remplace le moteur : laisse passer n_appels tranches, puis « coupe » pendant la suivante."""
    vrai = VRAI_MOTEUR
    compteur = {"n": 0}
    def moteur(*a, **kw):
        compteur["n"] += 1
        if compteur["n"] > n_appels:
            raise Coupure()
        return vrai(*a, **kw)
    return moteur, compteur


if __name__ == "__main__":
    serie = donnees(JOURS)
    racine = tempfile.mkdtemp(prefix="test_tranches_")
    print(f"Période : {JOURS} jours ({len(serie)} heures), tranches de {TRANCHE:g} jours — dossier {racine}")

    # ---- A. continuité -------------------------------------------------------------------------
    print("\nA. Un seul tenant contre deux tranches")
    # d'un seul tenant, mais pas de temps calés sur les mêmes frontières que le calcul en tranches
    s_un, _ = simuler(serie, EPROUVETTE, dossier=os.path.join(racine, "un_tenant"), tranche_jours=None,
                         pas_temps={"caler_sur": int(round(TRANCHE * 24)) * 3600})
    s_tr, _ = simuler(serie, EPROUVETTE, dossier=os.path.join(racine, "tranches"), tranche_jours=TRANCHE)
    verdict("A index", s_tr.index.equals(serie.index), "index assemblé = série d'entrée (ni trou ni doublon)")
    eT, eW = ecarts(s_un, s_tr)
    verdict("A écart", eT < TOL_T and eW < TOL_W,
            f"écart max T = {eT:.4g} °C (tol. {TOL_T}), w = {eW:.4g} kg/m³ (tol. {TOL_W})")

    # ---- B. coupure puis relance ---------------------------------------------------------------
    print("\nB. Coupure après la 1re tranche, puis relance")
    dossier_b = os.path.join(racine, "coupure")
    sa.calcul_dirichlet, _ = moteur_coupe_apres(1)
    try:
        simuler(serie, EPROUVETTE, dossier=dossier_b, tranche_jours=TRANCHE)
        coupe = False
    except Coupure:
        coupe = True
    sa.calcul_dirichlet, compteur = moteur_coupe_apres(10 ** 9)       # relance normale, appels comptés
    s_b, _ = simuler(serie, EPROUVETTE, dossier=dossier_b, tranche_jours=TRANCHE)
    sa.calcul_dirichlet = VRAI_MOTEUR
    verdict("B reprise", coupe and compteur["n"] == 1,
            f"coupure provoquée : {coupe} ; tranches recalculées à la relance : {compteur['n']} (attendu 1)")
    num = s_tr.select_dtypes("number").columns
    e_b = float(np.max(np.abs(s_b[num].to_numpy() - s_tr[num].to_numpy())))
    identique = e_b == 0.0 and s_b.drop(columns=num).equals(s_tr.drop(columns=num))
    verdict("B identique", identique, f"écart max avec le calcul sans interruption = {e_b:.3g} (attendu 0)")

    # ---- C. w80 modifié entre deux lancements --------------------------------------------------
    print("\nC. w80 modifié entre deux lancements")
    courte = donnees(2)
    dossier_c = os.path.join(racine, "empreinte")
    sa.calcul_dirichlet, _ = moteur_coupe_apres(1)
    try:
        simuler(courte, EPROUVETTE, dossier=dossier_c, tranche_jours=1)
    except Coupure:
        pass
    sa.calcul_dirichlet = VRAI_MOTEUR
    m = am.MATERIAUX[EPROUVETTE]
    ancien = (m["w80_frac"], m["w80"])
    m["w80_frac"] *= 1.5; m["w80"] = m["w80_frac"] * m["w_f"]
    try:
        simuler(courte, EPROUVETTE, dossier=dossier_c, tranche_jours=1)
        refus, msg = False, "le calcul a repris"
    except RuntimeError as err:
        refus = "Reprise refusée" in str(err); msg = "RuntimeError « Reprise refusée »" if refus else str(err)
    finally:
        m["w80_frac"], m["w80"] = ancien
    verdict("C refus", refus, f"w80 {ancien[1]:.2f} → {1.5 * ancien[1]:.2f} kg/m³ : {msg}")

    # ---- bilan ---------------------------------------------------------------------------------
    print("\nBILAN")
    for nom, ok in BILAN:
        print(f"  {nom:<14} {'RÉUSSI' if ok else 'ÉCHEC'}")
    if all(ok for _, ok in BILAN):
        shutil.rmtree(racine, ignore_errors=True)
    else:
        print(f"Fichiers conservés pour examen : {racine}")
        sys.exit(1)
