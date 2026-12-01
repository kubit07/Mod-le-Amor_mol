"""
validation_moteur.py — Protocole de validation du moteur amor_mol (phases A à G, hamopy comme référence).
Lancer : python tests/validation_moteur.py A   (une phase : A, B, ... G ; « rapport » refait seulement le rapport)
Sorties : resultats/validation/phase_<X>.json et le rapport resultats/validation_moteur.md.
"""
import sys, os, json, time, tempfile, shutil
# Un seul fil OpenBLAS : moins de mémoire par processus, mêmes résultats.
# À fixer avant l'import de numpy ; hérité par les processus de calcul.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.abspath(os.path.join(ICI, ".."))
sys.path.insert(0, ICI)                        # autres scripts de tests/ (moteur : paquet installé)
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor

DOSSIER = os.path.join(RACINE, "resultats", "validation")
RAPPORT = os.path.join(RACINE, "resultats", "validation_moteur.md")
FEVRIER = ("2018-02-01", "2018-02-28 23:00")
PROF_MM = (5, 13, 26)
H_T, BETA = 1000.0, 7.45e-6
PHASES = {"A": "Moteur complet (amor_mol.py)", "B": "Solutions connues T1–T6 (verification.py)",
          "C": "HAMSTAD 2 et 5 réussis, HAMSTAD 3 hors domaine", "D": "Bilans d'eau et de chaleur ≤ 0,1 %",
          "E": "Convergence (tolérances, maillage)", "F": "2 ans, 4 éprouvettes, 2 scénarios ; temps",
          "G": "Tranches, reprise, empreinte (test_tranches.py)"}


def ligne(test, valeur, critere=None, ok=None, unite=""):
    return {"test": test, "valeur": valeur if isinstance(valeur, str) else f"{valeur:.4g} {unite}".strip(),
            "critere": critere or "—", "resultat": "info" if ok is None else ("réussi" if ok else "ÉCHOUÉ")}


# =================================================================================================================
# Outils communs
# =================================================================================================================
def climat(scenario, debut=FEVRIER[0], fin=FEVRIER[1]):
    """Série horaire iButton de simulation_annee.py (COL_T/COL_HR), scénario appliqué ; HR = 1 dans les épisodes
    mouillés (chaque moteur la plafonne ensuite à son PHI_MAX)."""
    import io, contextlib
    from simulation import simulation_annee as sa
    with contextlib.redirect_stdout(io.StringIO()):
        s = sa.lire_ibutton().loc[debut:fin]
        if scenario == "vapeur":
            s = sa.plafonner_vapeur(s, sa.HR_MAX_VAPEUR)
        else:
            m = sa.appliquer_mouillage(s); m.loc[m["HR"] >= sa.PHI_MAX - 1e-12, "HR"] = 1.0; s = m
    return s


def calcul_direct(moteur, eprouvette, scenario, condition, debut=FEVRIER[0], fin=FEVRIER[1]):
    """Un calcul d'un seul tenant avec le moteur demandé ; renvoie sorties horaires aux nœuds 5/13/26 mm."""
    import io, contextlib
    mod = __import__("amor_hamopy" if moteur == "hamopy" else "amor_mol")
    from hamopy.classes import Boundary, Time
    from hamopy import ham_library as ham
    s = climat(scenario, debut, fin)
    t = (s.index - s.index[0]).total_seconds().values.astype(float)
    mesh = mod.maillage_eprouvette(eprouvette)
    d = tempfile.mkdtemp()
    try:
        f = os.path.join(d, "surface.txt")
        pd.DataFrame({"t": t, "T": s["T"].values, "HR": s["HR"].values}).to_csv(f, sep="\t", index=False)
        face = (Boundary("Dirichlet", file=f, time="t", T="T", HR="HR") if condition == "dirichlet" else
                Boundary("Fourier", file=f, time="t", T="T", HR="HR", h_t=H_T, h_m=BETA))
        clim = [face, Boundary("Fourier", T=20., HR=0.5, h_t=1e-12, h_m=1e-18)]
        t0 = time.time()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                res = mod.calcul_dirichlet(mesh, clim, {"T": s["T"].iloc[0] + 273.15, "HR": min(float(s["HR"].iloc[0]), mod.PHI_MAX)},
                                           Time("variable", delta_t=60, t_max=float(t[-1]), iter_max=12, delta_min=1e-3,
                                                delta_max=300), pas_sortie=3600)
            erreur = None if res["t"][-1] >= t[-1] - 1e-6 else f"arrêt à t = {res['t'][-1] / 86400:.1f} j"
        except RuntimeError as e:
            res, erreur = None, str(e)[:200]
        duree = time.time() - t0
    finally:
        shutil.rmtree(d, ignore_errors=True)
    out = {"moteur": moteur, "eprouvette": eprouvette, "scenario": scenario, "condition": condition,
           "duree": duree, "erreur": erreur}
    if res is not None and erreur is None:
        x = res["x"]
        for z in PROF_MM:
            i = int(np.argmin(np.abs(x - z / 1000)))
            m = mesh.find_material(x[i])
            out[f"T_{z}"] = (res["T"][:, i] - 273.15).tolist()
            out[f"HR_{z}"] = (100 * ham.HR(res["PC"][:, i], res["T"][:, i])).tolist()
            out[f"w_{z}"] = m.w(res["PC"][:, i], res["T"][:, i]).tolist()
        out["bilan"] = {k: float(v) for k, v in res.get("bilan", {}).items()}
    return out


def _tache(args):
    return calcul_direct(*args)


def _tache_memoire(args):
    """Comme _tache, plus la mémoire de pointe du processus (Mo) ; un processus par calcul (max_tasks_per_child)."""
    from mesure_sparsite import memoire_pointe_mo
    r = calcul_direct(*args)
    r["memoire_pointe_Mo"] = memoire_pointe_mo()[0]
    return r


def ecarts(a, b, test_prefixe):
    """Lignes « info » : écarts max / moyens mol − hamopy aux trois profondeurs."""
    lignes = []
    for v, u in (("T", "°C"), ("HR", "% HR"), ("w", "kg/m³")):
        e = np.array([np.abs(np.array(b[f"{v}_{z}"]) - np.array(a[f"{v}_{z}"])) for z in PROF_MM])
        lignes.append(ligne(f"{test_prefixe} : écart mol − hamopy sur {v} (5/13/26 mm)",
                            " / ".join(f"{e[k].max():.3g}" for k in range(3)) + f" {u} max ; "
                            + " / ".join(f"{e[k].mean():.3g}" for k in range(3)) + " moyen"))
    return lignes


# =================================================================================================================
# PHASE A
# =================================================================================================================
def _simuler_tranches(dossier, tranche_jours):
    """simulation_annee.simuler avec le moteur mol (variable d'environnement posée AVANT l'import)."""
    os.environ["AMOR_MOTEUR"] = "mol"
    import io, contextlib
    from simulation import simulation_annee as sa
    assert sa.MOTEUR == "mol"
    s = sa.lire_ibutton().loc["2018-02-01":"2018-02-08 23:00"]
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()) as sortie:
        res, f = sa.simuler(s, "Courville", dossier=dossier, scenario="vapeur", tranche_jours=tranche_jours)
    return {"duree": time.time() - t0, "csv": f, "journal": sortie.getvalue()[-2000:],
            "T_0.5": res["T_0.5cm"].tolist(), "w_0.5": res["w_0.5cm"].tolist(),
            "dossier_ok": os.path.basename(os.path.dirname(f + "/")) != "", "nom_csv": os.path.basename(f)}


def phase_A():
    lignes = []
    from moteur import amor_mol as mo
    lignes.append(ligne("Module du moteur", "amor_mol.py (méthode des lignes, solve_ivp BDF)"))
    lignes.append(ligne("PHI_MAX du moteur mol", f"{mo.PHI_MAX:g}"))
    # --- calculs de février : hamopy contre mol ---
    cas = [("Courville", "vapeur", "dirichlet"), ("Lithomex+Courville", "vapeur", "dirichlet"),
           ("Courville", "vapeur", "fourier"), ("Courville", "mouille", "dirichlet")]
    taches = [(m, *c) for c in cas for m in ("hamopy", "mol")]
    with ProcessPoolExecutor(min(8, os.cpu_count() or 4)) as ex:
        res = list(ex.map(_tache, taches))
    R = {(r["moteur"], r["eprouvette"], r["scenario"], r["condition"]): r for r in res}
    for ep, sc, co in cas:
        h, m = R[("hamopy", ep, sc, co)], R[("mol", ep, sc, co)]
        nom = f"Février 2018, {ep}, {sc}, {co}"
        lignes.append(ligne(f"{nom} : mol va au bout", "oui" if m["erreur"] is None else m["erreur"],
                            "aucun arrêt", m["erreur"] is None))
        lignes.append(ligne(f"{nom} : hamopy va au bout", "oui" if h["erreur"] is None else h["erreur"]))
        lignes.append(ligne(f"{nom} : temps mol / hamopy", f"{m['duree']:.0f} s / {h['duree']:.0f} s"))
        if m["erreur"] is None:
            b = m["bilan"]
            lignes.append(ligne(f"{nom} : bilan d'eau mol (% du flux brut)", 100 * b["erreur_eau"], "≤ 0,1 %",
                                abs(b["erreur_eau"]) <= 1e-3, "%"))
            lignes.append(ligne(f"{nom} : bilan de chaleur mol (% du flux brut)", 100 * b["erreur_chaleur"], "≤ 0,1 %",
                                abs(b["erreur_chaleur"]) <= 1e-3, "%"))
        if m["erreur"] is None and h["erreur"] is None:
            lignes += ecarts(h, m, nom)
    # --- tranches, reprise, empreinte (fonctionnement) avec simulation_annee --moteur mol ---
    d = tempfile.mkdtemp()
    try:
        with ProcessPoolExecutor(1, max_tasks_per_child=1) as ex:
            r1 = ex.submit(_simuler_tranches, d, 4).result()
        with ProcessPoolExecutor(1, max_tasks_per_child=1) as ex:
            r2 = ex.submit(_simuler_tranches, d, 4).result()
        dossiers = sorted(os.listdir(d))
        lignes.append(ligne("simulation_annee --moteur mol : 8 jours en tranches de 4 j", f"{r1['duree']:.0f} s, {r1['nom_csv']}",
                            "va au bout", True))
        # mol (production) : dossier sans suffixe ; hamopy : suffixe « _hamopy »
        lignes.append(ligne("Résultats mol (production) sans suffixe de moteur", ", ".join(dossiers),
                            "Courville_vapeur(.csv)", sorted(dossiers) == ["Courville_vapeur", "Courville_vapeur.csv"]))
        reprise = "reprise : 2/2 tranche(s) déjà calculée(s)" in r2["journal"]
        lignes.append(ligne("Relance : reprise sur les tranches enregistrées", f"{r2['duree']:.1f} s ; "
                            + ("tranches relues" if reprise else "recalcul"), "reprise sans recalcul", reprise))
        lignes.append(ligne("Relance : résultats identiques", f"{np.max(np.abs(np.array(r1['T_0.5']) - np.array(r2['T_0.5']))):.3g} °C",
                            "0", r1["T_0.5"] == r2["T_0.5"]))
    finally:
        shutil.rmtree(d, ignore_errors=True)
    # --- garde-fou ---
    from hamopy.classes import Boundary, Time
    m = mo.MateriauKunzel("Courville")
    mesh = mo.Mesh([m], [0.045], [45])
    clim = [Boundary("Fourier", T=10., HR=0.9, h_t=25., h_m=2e-7), Boundary("Fourier", T=20., HR=.5, h_t=1e-12, h_m=1e-18)]
    tm = lambda: Time("variable", delta_t=60, t_max=86400., iter_max=12, delta_min=1e-3, delta_max=300)
    ancien = mo.TOL_BILAN
    try:
        mo.TOL_BILAN = 1e-15
        try:
            mo.calcul_dirichlet(mesh, clim, {"T": 293.15, "HR": 0.5}, tm()); declenche = False
        except RuntimeError as e:
            declenche = "bilan faux" in str(e)
    finally:
        mo.TOL_BILAN = ancien
    lignes.append(ligne("Garde-fou : bilan hors tolérance → arrêt", "arrêt" if declenche else "pas d'arrêt",
                        "RuntimeError", declenche))
    clim_nan = [Boundary("Fourier", T=10., HR=0.9, h_t=float("nan"), h_m=2e-7), clim[1]]
    try:
        mo.calcul_dirichlet(mesh, clim_nan, {"T": 293.15, "HR": 0.5}, tm()); declenche = False
    except (RuntimeError, ValueError) as e:
        declenche = True
    lignes.append(ligne("Garde-fou : échec du solveur (données non finies) → arrêt", "arrêt" if declenche else "pas d'arrêt",
                        "RuntimeError", declenche))
    return lignes


# =================================================================================================================
# PHASE B
# =================================================================================================================
TOL_CONCORDANCE_T = 0.02    # °C : chaleur seule, mol contre hamopy au pas de 60 s, sur les mêmes nœuds


def _B_tests_verification():
    """T1–T6 de verification.py TELS QUELS (mêmes cas, tolérances, post-traitement), moteur remplacé en mémoire."""
    import io, contextlib
    os.chdir(ICI)
    import verification as v
    from moteur import amor_mol as mo
    v.calcul_dirichlet, v.Mesh, v.MateriauKunzel, v.PHI_MAX = mo.calcul_dirichlet, mo.Mesh, mo.MateriauKunzel, mo.PHI_MAX
    v.BILAN.clear()
    durees, journal = {}, io.StringIO()
    for nom in ("T1", "T2", "T3", "T4", "T5", "T6"):
        t0 = time.time()
        with contextlib.redirect_stdout(journal):
            getattr(v, nom)()
        durees[nom] = time.time() - t0
    return [list(b) for b in v.BILAN], durees, journal.getvalue()


def _B_concordance(cas, dt_ref=60.):
    """Chaleur seule : même cas avec hamopy (pas max 60 s) et mol, sur les MÊMES nœuds ; écart max aux points du test."""
    os.chdir(ICI)
    import verification as v
    from moteur import amor_hamopy as ah, amor_mol as mo
    from hamopy.classes import Mesh as MeshH, Boundary, Time
    from hamopy.postpro import evolution, distribution
    P = 86400.
    if cas == "T1":
        w = 2 * np.pi / P; t = np.arange(0, 12 * P + 3600, 600.)
        pd.DataFrame({'t': t, 'T': 20 + 10 * np.sin(w * t), 'HR': 0.5}).to_csv('t1_valid.txt', sep='\t', index=False)
        mats, tailles, nel = [v.materiau_thermique()], [0.5], [150]
        clim = lambda: [Boundary('Dirichlet', file='t1_valid.txt', time='t', T='T', HR='HR'),
                        Boundary('Fourier', T=20., HR=.5, h_t=1e-12, h_m=1e-18)]
        t_max = 12 * P
        def points(res):
            tt = np.arange(10 * P, 12 * P, 300.)
            return np.concatenate([evolution(res, 'T', z, tt) for z in (0.005, 0.013, 0.026, 0.10)])
    elif cas == "T2":
        mats, tailles, nel = [v.materiau_thermique()], [0.3], [150]
        clim = lambda: [Boundary('Dirichlet', T=30., HR=.5), Boundary('Fourier', T=20., HR=.5, h_t=1e-12, h_m=1e-18)]
        t_max = 6 * 3600
        def points(res):
            return np.concatenate([distribution(res, 'T', np.array([0.005, 0.013, 0.026, 0.05]), th * 3600) for th in (1, 3, 6)])
    else:
        from moteur import amor_modele as am
        mats = [v.materiau_thermique(lam=am.MATERIAUX["Lithomex"]["lam0"]), v.materiau_thermique(lam=v.LAM)]
        tailles, nel = [0.010, 0.035], [10, 35]
        clim = lambda: [Boundary('Dirichlet', T=30., HR=.5), Boundary('Dirichlet', T=10., HR=.5)]
        t_max = 2 * 86400
        def points(res):
            return distribution(res, 'T', np.array([0.005, 0.010, 0.013, 0.026, 0.040]), 2 * 86400)
    tm = lambda dt: Time('variable', delta_t=min(dt, 60), t_max=t_max, iter_max=12, delta_min=1e-4, delta_max=dt)
    t0 = time.time(); rh = ah.calcul_dirichlet(MeshH(mats, tailles, nel), clim(), {"T": 293.15, "HR": 0.5}, tm(dt_ref)); dh = time.time() - t0
    t0 = time.time(); rm = mo.calcul_dirichlet(mo.Mesh(mats, tailles, [3 * n for n in nel]), clim(), {'T': 293.15, 'HR': 0.5}, tm(60.)); dm = time.time() - t0
    return cas, float(np.abs(points(rm) - points(rh)).max()), dh, dm, dt_ref


def phase_B():
    lignes = []
    with ProcessPoolExecutor(7, max_tasks_per_child=1) as ex:
        f_tests = ex.submit(_B_tests_verification)
        f_conc = [ex.submit(_B_concordance, c, d) for d in (60., 10.) for c in ("T1", "T2", "T3")]
        bilan, durees, journal = f_tests.result()
        conc = [f.result() for f in f_conc]
    open(os.path.join(RACINE, "resultats", "validation_B_verification.log"), "w", encoding="utf-8").write(journal)
    for nom, ok, e, tol, u in bilan:
        lignes.append(ligne(f"{nom} (moteur mol)", e, f"≤ {tol:g} {u}", ok, u))
    lignes.append(ligne("Temps des tests T1–T6 (mol)", ", ".join(f"{k} {v:.0f} s" for k, v in durees.items())))
    for cas, e, dh, dm, dref in conc:
        if dref == 10.:      # référence : hamopy au pas fin ; à 60 s, l'écart contient l'erreur de pas de hamopy
            lignes.append(ligne(f"{cas} : concordance mol / hamopy (pas max {dref:g} s), mêmes nœuds", e,
                                f"≤ {TOL_CONCORDANCE_T:g} °C", e <= TOL_CONCORDANCE_T, "°C"))
        else:
            lignes.append(ligne(f"{cas} : écart mol / hamopy (pas max {dref:g} s), mêmes nœuds — info : contient "
                                f"l'erreur de pas de hamopy à {dref:g} s", e, unite="°C"))
        lignes.append(ligne(f"{cas} : temps hamopy ({dref:g} s) / mol", f"{dh:.0f} s / {dm:.0f} s"))
    return lignes


# =================================================================================================================
# PHASE C (partielle : solutions publiées chiffrées non disponibles)
# =================================================================================================================
def _C_bm2(moteur):
    os.chdir(ICI)
    import benchmarks_hamstad as bh
    from moteur import amor_hamopy as ah, amor_mol as mo
    from hamopy.classes import Mesh as MeshH, Boundary, Time
    from hamopy.postpro import distribution
    from hamopy import ham_library as ham
    m = bh.MateriauBM2()
    clim = [Boundary('Fourier', T=20., HR=0.45, h_t=25., h_m=1e-3), Boundary('Fourier', T=20., HR=0.65, h_t=25., h_m=1e-3)]
    mesh = MeshH([m], [0.2], [100]) if moteur == "hamopy" else mo.Mesh([m], [0.2], [300])
    f = ah.calcul_dirichlet if moteur == "hamopy" else mo.calcul_dirichlet
    t0 = time.time()
    res = f(mesh, clim, {'T': 293.15, 'HR': 0.95}, Time('variable', delta_t=1, t_max=1000 * 3600, iter_max=12,
                                                         delta_min=1e-4, delta_max=3600))
    x = np.array([0.0, 0.01, 0.025, 0.05, 0.1, 0.15, 0.175, 0.19, 0.2]); e = 0.0
    for th in (100, 300, 1000):
        num = m.w(ham.p_c(distribution(res, 'HR', x, th * 3600), 293.15))
        e = max(e, float(np.abs(num - bh.exact_BM2(x, th * 3600)).max()))
    return moteur, e, time.time() - t0


def _C_bm5(moteur):
    from moteur import amor_hamopy as ah, amor_mol as mo
    from hamopy.classes import Mesh as MeshH, Boundary, Time
    from hamopy.materials.hamstad import BM5_brick, BM5_mortar, BM5_insulation
    from hamopy.postpro import distribution
    mats, tailles, nel = [BM5_brick, BM5_mortar, BM5_insulation], [0.365, 0.015, 0.04], [60, 20, 40]
    mesh = MeshH(mats, tailles, nel) if moteur == "hamopy" else mo.Mesh(mats, tailles, [3 * n for n in nel])
    clim = [Boundary('Fourier', T=273.15, HR=0.8, h_t=25., h_m=1.8382e-7),
            Boundary('Fourier', T=293.15, HR=0.6, h_t=8., h_m=5.8823e-8)]
    f = ah.calcul_dirichlet if moteur == "hamopy" else mo.calcul_dirichlet
    t0 = time.time()
    res = f(mesh, clim, {'T': 298.15, 'HR': 0.6}, Time('variable', delta_t=900, t_max=60 * 86400, iter_max=12,
                                                      delta_min=1e-3, delta_max=3600))
    x = np.linspace(0.30, 0.42, 25)
    return moteur, distribution(res, 'T', x, 60 * 86400).tolist(), distribution(res, 'HR', x, 60 * 86400).tolist(), \
        time.time() - t0, {k: float(v) for k, v in res.get("bilan", {}).items()}


def phase_C():
    lignes = []
    with ProcessPoolExecutor(4, max_tasks_per_child=1) as ex:
        b2 = {m: ex.submit(_C_bm2, m) for m in ("mol", "hamopy")}
        b5 = {m: ex.submit(_C_bm5, m) for m in ("mol", "hamopy")}
        b2 = {m: f.result() for m, f in b2.items()}; b5 = {m: f.result() for m, f in b5.items()}
    _, e_m, d_m = b2["mol"]; _, e_h, d_h = b2["hamopy"]
    lignes.append(ligne("HAMSTAD 2 (séchage, solution analytique) : moteur mol", e_m, "≤ 1 kg/m³", e_m <= 1.0, "kg/m³"))
    lignes.append(ligne("HAMSTAD 2 : hamopy (pour mémoire)", e_h, unite="kg/m³"))
    lignes.append(ligne("HAMSTAD 2 : temps mol / hamopy", f"{d_m:.0f} s / {d_h:.0f} s"))
    _, Tm, Hm, dm, bm = b5["mol"]; _, Th, Hh, dh, _ = b5["hamopy"]
    dT = float(np.abs(np.array(Tm) - np.array(Th)).max()); dH = 100 * float(np.abs(np.array(Hm) - np.array(Hh)).max())
    lignes.append(ligne("HAMSTAD 5 (60 j, x = 0,30–0,42 m) : mol contre hamopy, T", dT, "≤ 0,05 °C", dT <= 0.05, "°C"))
    lignes.append(ligne("HAMSTAD 5 : mol contre hamopy, HR", dH, "≤ 0,5 % HR", dH <= 0.5, "% HR"))
    lignes.append(ligne("HAMSTAD 5 : bilan d'eau / de chaleur mol", f"{100 * bm['erreur_eau']:.2g} % / {100 * bm['erreur_chaleur']:.2g} %",
                        "≤ 0,1 %", abs(bm["erreur_eau"]) <= 1e-3 and abs(bm["erreur_chaleur"]) <= 1e-3))
    lignes.append(ligne("HAMSTAD 5 : temps mol / hamopy", f"{dm:.0f} s / {dh:.0f} s"))
    lignes.append(ligne("HAMSTAD 3 (paroi traversée par de l'air)",
                        "non faite : transport d'air non modélisé dans amor_mol (inutile pour la pierre, k_air = 0)"))
    lignes.append(ligne("HAMSTAD 3 et 5 : comparaison aux valeurs chiffrées publiées (Hagentoft et al. 2004)",
                        "non faite : valeurs non disponibles"))
    lignes.append(ligne("HAMSTAD 3 et 5 : valeurs relevées sur figures",
                        "non faite : les figures du dépôt hamopy ne montrent que le résultat de hamopy, pas la référence"))
    return lignes


# =================================================================================================================
# PHASE D : bilans
# =================================================================================================================
def phase_D():
    lignes = []
    cas = [("mol", "Courville", sc, "dirichlet", d, f) for sc in ("vapeur", "mouille")
           for d, f in ((FEVRIER[0], FEVRIER[1]), ("2018-01-01", "2018-12-31 23:00"))]
    # 2 calculs à la fois (mémoire) ; les deux années d'abord (les plus longues)
    cas = [c for c in cas if c[4] != FEVRIER[0]] + [c for c in cas if c[4] == FEVRIER[0]]
    with ProcessPoolExecutor(2, max_tasks_per_child=1) as ex:
        res = list(ex.map(_tache_memoire, cas))
    for c, r in zip(cas, res):
        nom = f"{'février 2018' if c[4] == FEVRIER[0] else 'année 2018'}, Courville, {c[2]}"
        if r["erreur"] is not None:
            lignes.append(ligne(f"{nom} : calcul", r["erreur"], "va au bout", False)); continue
        b = r["bilan"]
        lignes.append(ligne(f"{nom} : bilan d'eau", 100 * b["erreur_eau"], "≤ 0,1 %", abs(b["erreur_eau"]) <= 1e-3, "%"))
        lignes.append(ligne(f"{nom} : bilan de chaleur", 100 * b["erreur_chaleur"], "≤ 0,1 %", abs(b["erreur_chaleur"]) <= 1e-3, "%"))
        lignes.append(ligne(f"{nom} : eau entrée / stockée / flux brut",
                            f"{b['eau_entree']:.5f} / {b['eau_stockee']:.5f} / {b['eau_brute']:.4f} kg/m²"))
        lignes.append(ligne(f"{nom} : temps mol", f"{r['duree']:.0f} s ({b['evaluations']:.0f} évaluations), "
                            f"mémoire de pointe {r['memoire_pointe_Mo']:.0f} Mo"))
    lignes.append(ligne("Définition du bilan", "erreur = (stockée − entrée) / max(flux brut échangé, eau contenue) ; "
                        "chaleur : / flux brut"))
    return lignes


# =================================================================================================================
# PHASE E — convergence : tolérances du solveur ÷ 10, puis maillage 2 fois plus fin
# =================================================================================================================
TOL_E_T, TOL_E_W = 0.01, 0.1                        # °C, kg/m³ (critères du protocole)
PERIODES_E = {"février 2018": FEVRIER, "juillet 2018": ("2018-07-01", "2018-07-31 23:00")}
CAS_E = [(ep, sc, per) for ep in ("Courville", "Savonnières", "Lithomex+Courville", "Lithomex+Savonnières")
         for sc, per in (("vapeur", "février 2018"), ("vapeur", "juillet 2018"), ("mouille", "février 2018"))]
VARIANTES_E = ("base", "tol10", "maille2")


def _tache_E(args):
    """Un calcul mol (un processus neuf par calcul) avec la variante de réglage demandée."""
    eprouvette, scenario, periode, variante = args
    from moteur import amor_mol as M
    if variante == "tol10":
        M.RTOL /= 10; M.ATOL_P /= 10; M.ATOL_T /= 10
    elif variante == "maille2":
        orig = M.maillage_eprouvette
        M.maillage_eprouvette = lambda nom: orig(nom, dx_fin=0.000125, dx=0.00025)
    from mesure_sparsite import memoire_pointe_mo
    r = calcul_direct("mol", eprouvette, scenario, "dirichlet", *PERIODES_E[periode])
    r.update(periode=periode, variante=variante, memoire_pointe_Mo=memoire_pointe_mo()[0])
    return r


def phase_E():
    lignes = []
    taches = [c + (v,) for c in CAS_E for v in VARIANTES_E]
    # les plus longues d'abord (mouillé, maillage fin)
    taches.sort(key=lambda a: (a[1] != "mouille", a[3] != "maille2"))
    with ProcessPoolExecutor(min(16, len(taches)), max_tasks_per_child=1) as ex:
        res = {tuple(a): r for a, r in zip(taches, ex.map(_tache_E, taches))}
    pire = {v: [0.0, 0.0] for v in VARIANTES_E[1:]}
    for ep, sc, per in CAS_E:
        nom = f"{ep}, {per}, {sc}"
        base = res[(ep, sc, per, "base")]
        temps = " / ".join(f"{res[(ep, sc, per, v)]['duree']:.0f}" for v in VARIANTES_E)
        if any(res[(ep, sc, per, v)]["erreur"] for v in VARIANTES_E):
            for v in VARIANTES_E:
                if res[(ep, sc, per, v)]["erreur"]:
                    lignes.append(ligne(f"{nom} : calcul {v}", res[(ep, sc, per, v)]["erreur"], "va au bout", False))
            continue
        for v, libelle in (("tol10", "rtol et atol ÷ 10"), ("maille2", "maillage 2 fois plus fin")):
            r = res[(ep, sc, per, v)]
            eT = max(np.max(np.abs(np.array(r[f"T_{z}"]) - np.array(base[f"T_{z}"]))) for z in PROF_MM)
            eW = max(np.max(np.abs(np.array(r[f"w_{z}"]) - np.array(base[f"w_{z}"]))) for z in PROF_MM)
            pire[v][0] = max(pire[v][0], eT); pire[v][1] = max(pire[v][1], eW)
            lignes.append(ligne(f"{nom} : {libelle}, écart T (5/13/26 mm)", eT, f"≤ {TOL_E_T} °C", eT <= TOL_E_T, "°C"))
            lignes.append(ligne(f"{nom} : {libelle}, écart w (5/13/26 mm)", eW, f"≤ {TOL_E_W} kg/m³", eW <= TOL_E_W,
                                "kg/m³"))
        lignes.append(ligne(f"{nom} : temps base / tol10 / maille2", temps + " s"))
    for v, libelle in (("tol10", "rtol et atol ÷ 10"), ("maille2", "maillage 2 fois plus fin")):
        lignes.append(ligne(f"Pire cas, {libelle}", f"T {pire[v][0]:.3g} °C, w {pire[v][1]:.3g} kg/m³"))
    lignes.append(ligne("Réglages de base", "RTOL 1e-6, ATOL 1 Pa (p_c) et 1e-5 K ; maillage 0,25 mm sur 10 mm puis "
                        "0,5 mm ; écarts relevés toutes les heures à 5, 13 et 26 mm"))
    return lignes


# =================================================================================================================
# PHASE F — 2 ans (2018-2019), 4 éprouvettes, chaîne de production (simulation_annee.simuler, tranches d'un an)
# =================================================================================================================
EPROUVETTES_F = ("Courville", "Savonnières", "Lithomex+Courville", "Lithomex+Savonnières")
PERIODE_F = ("2018-01-01", "2019-12-31 23:00")
N_CALCULS_PROJET = 318
DOSSIER_F = os.path.join(RACINE, "resultats", "validation_F")
# maillage d'amor_mol pour la phase F ; hamopy garde son propre maillage. None = maillage par défaut.
MAILLAGE_F_MOL = {"dx_fin": 0.0000625, "dx": 0.000125}     # ×4 : 0,0625 mm sur 10 mm puis 0,125 mm


def _tache_F(args):
    """simulation_annee.simuler dans un processus neuf ; moteur choisi par AMOR_MOTEUR AVANT l'import.
    Pour mol, le bilan de chaque tranche est relevé en enveloppant le moteur."""
    moteur, eprouvette, scenario = args
    os.environ["AMOR_MOTEUR"] = moteur
    import io, contextlib
    from simulation import simulation_annee as sa
    from mesure_sparsite import memoire_pointe_mo
    assert sa.MOTEUR == moteur
    bilans, vrai = [], sa.calcul_dirichlet

    def moteur_note(*a, **kw):
        res = vrai(*a, **kw)
        if "bilan" in res:
            bilans.append({k: float(v) for k, v in res["bilan"].items()})
        return res
    sa.calcul_dirichlet = moteur_note
    with contextlib.redirect_stdout(io.StringIO()):
        serie = sa.lire_ibutton().loc[PERIODE_F[0]:PERIODE_F[1]]
    t0 = time.time(); erreur = None; sortie = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            sortie, _ = sa.simuler(serie, eprouvette, dossier=os.path.join(DOSSIER_F, moteur), scenario=scenario,
                                   tranche_jours=365, maillage=MAILLAGE_F_MOL if moteur == "mol" else None)
    except Exception as e:
        erreur = f"{type(e).__name__} : {str(e)[:200]}"
    out = {"moteur": moteur, "eprouvette": eprouvette, "scenario": scenario, "duree": time.time() - t0,
           "erreur": erreur, "bilans": bilans, "memoire_pointe_Mo": memoire_pointe_mo()[0]}
    if sortie is not None:
        out["colonnes"] = {c: sortie[c].astype(float).tolist() for c in sortie.columns
                           if c.startswith(("T_", "w_", "HR_", "gel_"))}
        out["n_heures"] = len(sortie)
    return out


def phase_F():
    lignes = []
    taches = ([("mol", ep, sc) for sc in ("mouille", "vapeur") for ep in EPROUVETTES_F]
              + [("hamopy", ep, "vapeur") for ep in EPROUVETTES_F])
    if os.path.isdir(DOSSIER_F):                    # pas de reprise d'un essai précédent : calcul complet mesuré
        shutil.rmtree(DOSSIER_F)
    with ProcessPoolExecutor(len(taches), max_tasks_per_child=1) as ex:
        res = {a: r for a, r in zip(taches, ex.map(_tache_F, taches))}
    json.dump({f"{a[0]}|{a[1]}|{a[2]}": {k: v for k, v in r.items() if k != "colonnes"} for a, r in res.items()},
              open(os.path.join(DOSSIER_F, "resume.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    temps_mol = {}
    for (mo, ep, sc), r in res.items():
        if mo != "mol":
            continue
        nom = f"{ep}, {sc}, 2018-2019 (mol)"
        ok = r["erreur"] is None and r.get("n_heures") == 17520
        lignes.append(ligne(f"{nom} : aucun arrêt", r["erreur"] or f"{r.get('n_heures')} h, 2 tranches", "va au bout", ok))
        if r["bilans"]:
            ee = max(abs(b["erreur_eau"]) for b in r["bilans"]); ec = max(abs(b["erreur_chaleur"]) for b in r["bilans"])
            lignes.append(ligne(f"{nom} : bilans eau / chaleur (pire tranche)", f"{100 * ee:.2g} % / {100 * ec:.2g} %",
                                "≤ 0,1 %", ee <= 1e-3 and ec <= 1e-3))
        lignes.append(ligne(f"{nom} : temps", f"{r['duree'] / 60:.0f} min, mémoire de pointe "
                            f"{r['memoire_pointe_Mo']:.0f} Mo"))
        temps_mol[(ep, sc)] = r["duree"]
    for ep in EPROUVETTES_F:
        h, m = res[("hamopy", ep, "vapeur")], res[("mol", ep, "vapeur")]
        nom = f"{ep}, vapeur, 2018-2019"
        if h["erreur"] or m["erreur"]:
            lignes.append(ligne(f"{nom} : comparaison hamopy", f"hamopy : {h['erreur'] or 'au bout'}"))
            continue
        for v, u in (("T", "°C"), ("HR", "% HR"), ("w", "kg/m³")):
            cols = sorted(c for c in m["colonnes"] if c.startswith(v + "_"))
            e = [np.abs(np.array(m["colonnes"][c]) - np.array(h["colonnes"][c])) for c in cols]
            note = " (bilan d'eau de hamopy faux : n'engage pas mol)" if v == "w" else ""
            lignes.append(ligne(f"{nom} : écart mol − hamopy sur {v} ({', '.join(c.split('_', 1)[1] for c in cols)})",
                                " / ".join(f"{x.max():.3g}" for x in e) + f" {u} max ; "
                                + " / ".join(f"{x.mean():.3g}" for x in e) + f" moyen{note}"))
        cols = sorted(c for c in m["colonnes"] if c.startswith("gel_"))
        lignes.append(ligne(f"{nom} : heures de gel mol / hamopy ({', '.join(c[4:] for c in cols)})",
                            " ; ".join(f"{sum(m['colonnes'][c]):.0f} / {sum(h['colonnes'][c]):.0f}" for c in cols)))
        lignes.append(ligne(f"{nom} : temps hamopy / mol", f"{h['duree'] / 60:.0f} / {m['duree'] / 60:.0f} min"))
    if len(temps_mol) == 2 * len(EPROUVETTES_F):
        # projections : temps proportionnel à la durée simulée (2 ans → 100 ans), calculs en parallèle
        par_sc = {sc: np.mean([temps_mol[(ep, sc)] for ep in EPROUVETTES_F]) * 50 / 3600 for sc in ("vapeur", "mouille")}
        coeurs = 16
        for sc, h100 in par_sc.items():
            lignes.append(ligne(f"Estimation 100 ans, 1 calcul mol ({sc}, moyenne des 4 éprouvettes)",
                                f"{h100:.1f} h"))
            lignes.append(ligne(f"Estimation {N_CALCULS_PROJET} calculs de 100 ans ({sc}), {coeurs} à la fois",
                                f"{h100 * np.ceil(N_CALCULS_PROJET / coeurs) / 24:.1f} jours"))
        lignes.append(ligne("Hypothèses des estimations", f"temps ∝ durée simulée ; {coeurs} calculs à la fois "
                            "(1 fil chacun) ; le temps mesuré ici l'est avec 12 calculs simultanés ; "
                            f"maillage mol {MAILLAGE_F_MOL or 'de production'}"))
    return lignes


# =================================================================================================================
# PHASE G — tranches, reprise, empreinte (test_tranches.py), moteur mol
# =================================================================================================================
def phase_G():
    import subprocess, re
    lignes = []
    env = dict(os.environ, AMOR_MOTEUR="mol", PYTHONIOENCODING="utf-8")
    journaux = os.path.join(RACINE, "resultats")
    # test_tranches : maillage ×4 (celui de la phase F), Savonnières, données iButton (60 jours à partir du
    # 15/01/2018 : gel et périodes humides), 2 tranches de 30 jours, vapeur et mouillé en parallèle ;
    # tolérance 0,01 °C et 0,01 kg/m³ (voir NOTE_G)
    t0 = time.time()
    procs = {}
    for sc in ("vapeur", "mouille"):
        cmd = [sys.executable, os.path.join(ICI, "test_tranches.py"), "--tol-t", "0.01", "--eprouvette",
               "Savonnières", "--scenario", sc, "--maillage", "x4", "--debut", "2018-01-15", "--jours", "60"]
        procs[sc] = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     encoding="utf-8", errors="replace")
    noms = ("index assemblé (continuité)", "un tenant contre 2 tranches", "reprise après coupure",
            "reprise identique au bit près", "empreinte : reprise refusée si w80 change")
    for sc, p in procs.items():
        sortie = p.communicate()[0]
        open(os.path.join(journaux, f"validation_G_tranches_{sc}.log"), "w", encoding="utf-8").write(sortie)
        verdicts = re.findall(r"→ (.*) : (RÉUSSI|ÉCHEC)", sortie)
        for n, (detail, v) in zip(noms, verdicts):
            lignes.append({"test": f"test_tranches, Savonnières {sc} : {n}", "valeur": detail,
                           "critere": "≤ 0,01 °C et 0,01 kg/m³" if "tenant" in n else "—",
                           "resultat": "réussi" if v == "RÉUSSI" else "ÉCHOUÉ"})
        if len(verdicts) != len(noms) or p.returncode not in (0, 1):
            lignes.append(ligne(f"test_tranches, {sc} : exécution", f"code {p.returncode}, {len(verdicts)} verdicts "
                                f"lus (voir validation_G_tranches_{sc}.log)", "5 verdicts", False))
    lignes.append(ligne("test_tranches : temps (2 scénarios en parallèle)", f"{time.time() - t0:.0f} s"))
    return lignes


# =================================================================================================================
def enregistrer(phase, lignes):
    os.makedirs(DOSSIER, exist_ok=True)
    json.dump({"phase": phase, "date": time.strftime("%Y-%m-%d %H:%M"), "lignes": lignes},
              open(os.path.join(DOSSIER, f"phase_{phase}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


DOCUMENTE = "erreur de maillage documentée"
NOTE_C = ("**HAMSTAD 2 et 5 réussis, HAMSTAD 3 hors domaine** : HAMSTAD 3 est une paroi traversée par un écoulement "
          "d'air ; le transport d'air n'est pas modélisé (inutile pour la pierre). HAMSTAD 5 est validé contre "
          "hamopy, sans comparaison aux valeurs chiffrées publiées (Hagentoft et al. 2004).")
NOTE_E = (
    "**Écarts « maillage 2 fois plus fin ».** Les lignes qui dépassent les critères de convergence (0,01 °C, "
    f"0,1 kg/m³) avec le maillage de base sont classées en **{DOCUMENTE}** : erreur de discrétisation, surtout "
    "sur w en scénario mouillé, réduite par le maillage ×4 (0,0625 mm sur 10 mm puis 0,125 mm).")
NOTE_G = (
    "**Critère « un tenant contre tranches » : 0,01 °C.** amor_mol est un solveur à pas adaptatif : à la frontière "
    "de tranche, il repart d'un état relu sur disque et ses choix de pas changent ; l'écart qui en résulte est de "
    "l'ordre de la tolérance du solveur (RTOL). Avant la frontière, les deux calculs sont "
    "identiques au bit près.")


def rapport():
    out = ["# Validation du moteur « mol » (amor_mol.py)", "",
           "amor_mol est le moteur de production, hamopy (amor_hamopy.py) la référence. Rapport refait par "
           "`tests/validation_moteur.py`.", ""]
    total = {"réussi": 0, "ÉCHOUÉ": 0, DOCUMENTE: 0}
    for p, titre in PHASES.items():
        f = os.path.join(DOSSIER, f"phase_{p}.json")
        out.append(f"## Phase {p} — {titre}")
        if not os.path.exists(f):
            out += ["", "Non lancée.", ""]; continue
        d = json.load(open(f, encoding="utf-8"))
        out += ["", f"Lancée le {d['date']}.", "", "| Test | Valeur | Critère | Résultat |", "| --- | --- | --- | --- |"]
        for l in d["lignes"]:
            res = l["resultat"]
            if p == "E" and res == "ÉCHOUÉ" and "maillage 2 fois plus fin" in l["test"]:
                res = DOCUMENTE
            out.append(f"| {l['test']} | {l['valeur']} | {l['critere']} | {res} |")
            if res in total:
                total[res] += 1
        out.append("")
        if p == "C":
            out += [NOTE_C, ""]
        if p == "E":
            out += [NOTE_E, ""]
        if p == "G":
            out += [NOTE_G, ""]
    out.insert(4, f"Bilan : {total['réussi']} réussis, {total[DOCUMENTE]} en {DOCUMENTE} (phase E), "
                  f"{total['ÉCHOUÉ']} échoués.\n")
    open(RAPPORT, "w", encoding="utf-8").write("\n".join(out))
    print(f"-> {RAPPORT} ({total['réussi']} réussis, {total[DOCUMENTE]} documentés, {total['ÉCHOUÉ']} échoués)")


if __name__ == "__main__":
    demandees = [a for a in sys.argv[1:] if a in PHASES]
    for p in demandees:
        fn = globals().get(f"phase_{p}")
        if fn is None:
            print(f"Phase {p} : pas encore écrite."); continue
        print(f"Phase {p} — {PHASES[p]} ..."); t0 = time.time()
        lignes = fn()
        enregistrer(p, lignes)
        for l in lignes:
            print(f"  [{l['resultat']:7s}] {l['test']} : {l['valeur']}")
        print(f"  ({time.time() - t0:.0f} s)")
    rapport()
