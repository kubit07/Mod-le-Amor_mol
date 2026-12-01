"""
test_determinisme.py — Mêmes entrées → mêmes sorties au bit près ? Cas A « chaleur » et B « couple », chacun lancé
deux fois avec 1 fil (OMP/MKL/OPENBLAS_NUM_THREADS = 1) et avec le réglage par défaut, dans un processus neuf.
Lancer : python tests/test_determinisme.py [--cas chaleur|couple]   (AMOR_MOTEUR=hamopy : moteur de référence)
         python tests/test_determinisme.py --comparer DOSSIER1 DOSSIER2   (compare deux machines)
Sortie : resultats/determinisme/<machine>[_hamopy]/<cas>_<réglage>_<n°>.npz, versions.txt, bilan.csv
"""
import sys, os, subprocess, platform, json, time
ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.abspath(os.path.join(ICI, ".."))
VARS_FILS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
REGLAGES = {"1fil": {v: "1" for v in VARS_FILS}, "defaut": None}
CAS = ("chaleur", "couple")
MOIS_COUPLE = ("2018-02-01", "2018-02-28 23:00")


# ---------------------------------------------------------------------------------------------------------------
# Les calculs (exécutés dans un processus fils)
# ---------------------------------------------------------------------------------------------------------------
def calcul_chaleur():
    """Cas A : Courville sèche (λ = 1,6, ρ = 2238, c_p = 850), 45 mm, 3 jours, T imposée en surface, arrière isolé,
    delta_max = 300 s. Climat synthétique : T = 9,5 + 8·sin(2πt/86400) °C, valeurs horaires de 0 à 72 h."""
    sys.path.insert(0, ICI)
    import numpy as np, pandas as pd, tempfile
    if os.environ.get("AMOR_MOTEUR", "mol") == "mol":
        from moteur.amor_mol import calcul_dirichlet, Mesh
    else:
        from moteur.amor_hamopy import calcul_dirichlet
        from hamopy.classes import Mesh
    from hamopy.classes import Boundary, Time
    from verification import materiau_thermique
    t_cl = np.arange(73) * 3600.0                          # s : 0 à 72 h, pas horaire
    T_cl = 9.5 + 8.0 * np.sin(2 * np.pi * t_cl / 86400.0)  # °C, période 24 h
    mat = materiau_thermique(lam=1.6, rho=2238.0, cp=850.0)
    mesh = Mesh([mat, mat], [0.010, 0.035], [40, 70])
    with tempfile.TemporaryDirectory() as d:
        fcl = os.path.join(d, "surface.txt")
        pd.DataFrame({"t": t_cl, "T": T_cl, "HR": 0.5}).to_csv(fcl, sep="\t", index=False)
        clim = [Boundary("Dirichlet", file=fcl, time="t", T="T", HR="HR"),
                Boundary("Fourier", T=20., HR=0.5, h_t=1e-12, h_m=1e-18)]
        res = calcul_dirichlet(mesh, clim, {"T": 9.5 + 273.15, "HR": 0.5},
                               Time("variable", delta_t=60, t_max=float(t_cl[-1]), iter_max=12, delta_min=1e-3,
                                    delta_max=300.0), pas_sortie=600.0)
    return {k: np.asarray(v, dtype=float) for k, v in res.items()
            if k in ("x", "t", "T", "HR", "PC", "PV", "U", "delta_suivant")}


def calcul_couple():
    """Cas B : chaleur + humidité, Courville, février 2018 (gel), iButton COL_T / COL_HR de simulation_annee.py,
    scénario « vapeur », réglages de production, d'un seul tenant."""
    import numpy as np, tempfile, glob
    from simulation import simulation_annee as sa
    serie = sa.lire_ibutton().loc[MOIS_COUPLE[0]:MOIS_COUPLE[1]]
    with tempfile.TemporaryDirectory() as d:
        sortie, _ = sa.simuler(serie, "Courville", dossier=d, scenario="vapeur", tranche_jours=None)
        with np.load(glob.glob(os.path.join(d, "Courville_vapeur", "tranche_*.npz"))[0], allow_pickle=True) as etat:
            fin = {f"etat_{k}": np.asarray(etat[k], dtype=float) for k in ("x", "PC", "T", "HR", "t")}   # fermé :
            # sous Windows, un .npz encore ouvert empêche d'effacer le dossier temporaire
    num = sortie.select_dtypes(include=[np.number, bool])
    out = {f"sortie_{c}": num[c].to_numpy(dtype=float) for c in num.columns}
    out["sortie_index_ns"] = sortie.index.asi8.astype(float)
    out.update(fin)
    return out


def versions():
    import numpy as np, scipy, pandas as pd
    v = {"machine": platform.node(), "systeme": platform.platform(), "processeur": platform.processor(),
         "python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
         "pandas": pd.__version__, "moteur": os.environ.get("AMOR_MOTEUR", "mol"),
         **{k: os.environ.get(k, "(non défini)") for k in VARS_FILS}}
    try:
        cfg = np.show_config(mode="dicts")
        blas = cfg.get("Build Dependencies", {}).get("blas", {})
        v["blas_numpy"] = f"{blas.get('name', '?')} {blas.get('version', '')}".strip()
    except Exception:
        v["blas_numpy"] = "?"
    return v


def executer_fils(cas, fichier):
    import numpy as np
    t0 = time.time()
    res = calcul_chaleur() if cas == "chaleur" else calcul_couple()
    res["_duree_s"] = np.array(time.time() - t0)
    np.savez(fichier, **res)
    with open(fichier.replace(".npz", ".json"), "w", encoding="utf-8") as f:
        json.dump(versions(), f, ensure_ascii=False, indent=1)


# ---------------------------------------------------------------------------------------------------------------
# Comparaison
# ---------------------------------------------------------------------------------------------------------------
def comparer_npz(f1, f2):
    """Compare toutes les sorties, NaN compris. Renvoie (identique au bit près ?, écart max absolu, clé où il est
    atteint, nb de valeurs comparées)."""
    import numpy as np
    a, b = np.load(f1), np.load(f2)
    cles = sorted(k for k in set(a.files) | set(b.files) if not k.startswith("_"))
    pire, ou, n, identique = 0.0, "", 0, True
    for k in cles:
        if k not in a.files or k not in b.files:
            return False, float("inf"), f"{k} absent", n
        x, y = a[k], b[k]
        if x.shape != y.shape:
            return False, float("inf"), f"{k} : formes {x.shape} / {y.shape}", n
        n += x.size
        if not np.array_equal(x.view(np.uint64) if x.dtype == np.float64 else x,
                              y.view(np.uint64) if y.dtype == np.float64 else y):
            identique = False
            e = np.nanmax(np.abs(x - y)) if np.isfinite(x).any() else float("nan")
            if np.isnan(x).sum() != np.isnan(y).sum():
                e = float("inf")
            if e > pire or ou == "":
                pire, ou = float(e), k
    return identique, pire, ou, n


def dossier_machine(nom=None):
    # moteur hérité par les processus fils : mol sans suffixe, hamopy « _hamopy »
    suffixe = "" if os.environ.get("AMOR_MOTEUR", "mol") == "mol" else "_" + os.environ["AMOR_MOTEUR"]
    return os.path.join(RACINE, "resultats", "determinisme", (nom or platform.node()) + suffixe)


def lancer(cas_liste):
    import numpy as np, pandas as pd
    d = dossier_machine(); os.makedirs(d, exist_ok=True)
    lignes = []
    for cas in cas_liste:
        for reg, env_reg in REGLAGES.items():
            env = {k: v for k, v in os.environ.items() if k not in VARS_FILS}
            env.update(env_reg or {}); env["PYTHONIOENCODING"] = "utf-8"
            fichiers = []
            for essai in (1, 2):
                f = os.path.join(d, f"{cas}_{reg}_{essai}.npz")
                print(f"  {cas:8s} {reg:7s} essai {essai} ...", end=" ", flush=True)
                t0 = time.time()
                p = subprocess.run([sys.executable, os.path.abspath(__file__), "--fils", cas, f], env=env,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                                   encoding="utf-8", errors="replace")
                if p.returncode != 0:
                    print("ÉCHEC\n" + p.stderr[-3000:]); sys.exit(1)
                print(f"{time.time() - t0:6.1f} s", flush=True)
                fichiers.append(f)
            ident, e, ou, n = comparer_npz(*fichiers)
            lignes.append({"cas": cas, "reglage": reg, "comparaison": "essai 1 / essai 2", "identique_bit": ident,
                           "ecart_max": e, "ou": ou or "-", "valeurs": n})
        # entre réglages (1 fil / défaut), essai 1
        ident, e, ou, n = comparer_npz(os.path.join(d, f"{cas}_1fil_1.npz"), os.path.join(d, f"{cas}_defaut_1.npz"))
        lignes.append({"cas": cas, "reglage": "1fil/defaut", "comparaison": "1 fil / défaut", "identique_bit": ident,
                       "ecart_max": e, "ou": ou or "-", "valeurs": n})
    tab = pd.DataFrame(lignes)
    tab.to_csv(os.path.join(d, "bilan.csv"), index=False)
    with open(os.path.join(d, "versions.txt"), "w", encoding="utf-8") as f:
        f.write(json.dumps(versions(), ensure_ascii=False, indent=1))
    print("\nVersions :", json.dumps(versions(), ensure_ascii=False, indent=1))
    print("\n" + tab.to_string(index=False))
    print("\nDéterministe sur cette machine :", "OUI" if tab.identique_bit.all() else "NON")


def comparer_machines(d1, d2):
    import pandas as pd
    lignes = []
    for f in sorted(os.listdir(d1)):
        if f.endswith(".npz") and os.path.exists(os.path.join(d2, f)):
            ident, e, ou, n = comparer_npz(os.path.join(d1, f), os.path.join(d2, f))
            lignes.append({"fichier": f, "identique_bit": ident, "ecart_max": e, "ou": ou or "-", "valeurs": n})
    for d in (d1, d2):
        v = os.path.join(d, "versions.txt")
        print(f"\n{d} :\n" + (open(v, encoding="utf-8").read() if os.path.exists(v) else "(pas de versions.txt)"))
    print("\n" + pd.DataFrame(lignes).to_string(index=False))


if __name__ == "__main__":
    if "--fils" in sys.argv:
        i = sys.argv.index("--fils"); executer_fils(sys.argv[i + 1], sys.argv[i + 2])
    elif "--comparer" in sys.argv:
        i = sys.argv.index("--comparer"); comparer_machines(sys.argv[i + 1], sys.argv[i + 2])
    else:
        cas = [sys.argv[sys.argv.index("--cas") + 1]] if "--cas" in sys.argv else list(CAS)
        print(f"Test de déterminisme sur {platform.node()} : cas {cas}, réglages {list(REGLAGES)}, 2 essais chacun")
        lancer(cas)
