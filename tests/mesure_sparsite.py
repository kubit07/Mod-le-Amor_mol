"""
mesure_sparsite.py — Effet de la structure du jacobien (jac_sparsity de solve_ivp, _Systeme.sparsite) sur amor_mol.
Vérifie que la structure déclarée contient tous les termes non nuls du jacobien complet, puis compare un calcul de
février 2018 (Courville, vapeur, Dirichlet) sans et avec structure : temps, mémoire de pointe, évaluations, écarts.
LANCER : python tests/mesure_sparsite.py          SORTIE : resultats/mesure_sparsite.json
"""
import sys, os, json, time, subprocess
ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.abspath(os.path.join(ICI, ".."))
sys.path.insert(0, ICI)
import numpy as np


def memoire_pointe_mo():
    """(mémoire de pointe du processus, mémoire engagée de pointe) en Mo. Sous Linux : ru_maxrss (pointe résidente),
    pas d'équivalent simple de la mémoire engagée (NaN)."""
    if sys.platform != "win32":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, float("nan")
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    c = PMC(); c.cb = ctypes.sizeof(PMC)
    k32 = ctypes.WinDLL("kernel32"); psapi = ctypes.WinDLL("psapi")
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.PeakWorkingSetSize / 2 ** 20, c.PeakPagefileUsage / 2 ** 20


def un_calcul(mode, fichier):
    from moteur import amor_mol
    if mode == "plein":
        amor_mol._Systeme.sparsite = lambda self: None          # solve_ivp : jacobien plein par différences finies
    from validation_moteur import calcul_direct, FEVRIER
    t0 = time.time()
    r = calcul_direct("mol", "Courville", "vapeur", "dirichlet", FEVRIER[0], FEVRIER[1])
    r["duree_totale"] = time.time() - t0
    r["memoire_pointe_Mo"], r["memoire_engagee_pointe_Mo"] = memoire_pointe_mo()
    with open(fichier, "w", encoding="utf-8") as f:
        json.dump(r, f)


def verifier_structure():
    """Jacobien complet par différences finies, comparé à la structure déclarée."""
    import io, contextlib, tempfile, pandas as pd
    from moteur import amor_mol as M
    from hamopy.classes import Boundary
    from validation_moteur import climat, FEVRIER
    s = climat("vapeur", *FEVRIER)
    t = (s.index - s.index[0]).total_seconds().values.astype(float)
    d = tempfile.mkdtemp(); fcl = os.path.join(d, "surface.txt")
    pd.DataFrame({"t": t, "T": s["T"].values, "HR": s["HR"].values}).to_csv(fcl, sep="\t", index=False)
    sortie = {}
    for cond in ("dirichlet", "fourier"):
        face = (Boundary("Dirichlet", file=fcl, time="t", T="T", HR="HR") if cond == "dirichlet" else
                Boundary("Fourier", file=fcl, time="t", T="T", HR="HR", h_t=1000., h_m=7.45e-6))
        clim = [face, Boundary("Fourier", T=20., HR=0.5, h_t=1e-12, h_m=1e-18)]
        mesh = M.maillage_eprouvette("Courville")
        sy = M._Systeme(mesh, clim)
        sp = sy.sparsite().toarray() != 0
        n = sy.n
        # états : profil uniforme (début) et profil non uniforme (gradient fort près de la face)
        rng = np.random.default_rng(0)
        P0 = M.ham.p_c(np.full(sy.N, 0.7), np.full(sy.N, 278.15))
        etats = [(0.0, np.concatenate((P0[sy.inc], np.full(n, 278.15), np.zeros(4)))),
                 (12 * 86400.0, np.concatenate((P0[sy.inc] * (1 + 0.5 * rng.random(n)),
                                                278.15 + 3 * rng.random(n), np.zeros(4))))]
        hors = 0; maxi = 0.0
        for tt, y in etats:
            f0 = sy.f(tt, y)
            J = np.zeros((y.size, y.size))
            for j in range(y.size):
                h = 1e-7 * max(abs(y[j]), 1.0)
                y2 = y.copy(); y2[j] += h
                J[:, j] = (sy.f(tt, y2) - f0) / h
            nz = np.abs(J) > 0
            hors += int(np.sum(nz & ~sp))
            echelle = np.abs(J).max(axis=0) + 1e-300                 # par colonne
            maxi = max(maxi, float(np.max(np.where(~sp, np.abs(J) / echelle, 0.0))))
        sortie[cond] = {"termes_hors_structure": hors, "plus_grand_hors_structure_relatif": maxi,
                        "termes_declares": int(sp.sum()), "taille": int(sp.shape[0])}
    return sortie


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] in ("plein", "creux"):
        un_calcul(sys.argv[1], sys.argv[2]); sys.exit()
    os.environ["PYTHONIOENCODING"] = "utf-8"
    res = {"structure": verifier_structure()}
    print("structure :", res["structure"])
    tmp = os.path.join(RACINE, "resultats")
    for mode in ("plein", "creux"):                               # l'un après l'autre : mémoire non mélangée
        f = os.path.join(tmp, f"_sparsite_{mode}.json")
        subprocess.run([sys.executable, os.path.abspath(__file__), mode, f], check=True)
        with open(f, encoding="utf-8") as g:
            res[mode] = json.load(g)
        os.remove(f)
        r = res[mode]
        print(f"{mode:6s}: {r['duree']:.0f} s, mémoire de pointe {r['memoire_pointe_Mo']:.0f} Mo "
              f"(engagée {r['memoire_engagee_pointe_Mo']:.0f} Mo), {r['bilan']['evaluations']:.0f} évaluations, "
              f"{r['bilan']['jacobiens']:.0f} jacobiens, erreur {r['erreur']}")
    a, b = res["plein"], res["creux"]
    ec = {}
    for k in a:
        if k[:2] in ("T_", "HR", "w_") and isinstance(a[k], list):
            ec[k] = float(np.max(np.abs(np.array(a[k]) - np.array(b[k]))))
    res["ecarts_max"] = ec
    print("écarts max plein − creux :", {k: f"{v:.2e}" for k, v in ec.items()})
    print("(unités : T en °C, HR en % HR, w en kg/m³)")
    for m in ("plein", "creux"):
        for k in list(res[m]):
            if isinstance(res[m][k], list):
                del res[m][k]
    with open(os.path.join(tmp, "mesure_sparsite.json"), "w", encoding="utf-8") as g:
        json.dump(res, g, indent=1, ensure_ascii=False)
