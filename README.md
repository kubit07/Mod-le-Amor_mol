# AMOR — transferts couplés de chaleur et d'humidité dans la pierre

Modèle 1D d'une éprouvette de pierre de 4,5 cm : la face exposée reçoit une série horaire de température et
d'humidité relative mesurées, la face arrière est isolée et étanche. Le modèle calcule la température, l'humidité,
la teneur en eau, la déformation et les heures de gel à 0,5 / 1,3 / 2,6 cm de profondeur.

- Lois des matériaux : Künzel (1995) ; paramètres des pierres (Courville, Savonnières, Lithomex) dans
  `moteur/amor_modele.py`, chacun avec son étiquette ([MESURÉ], [DÉDUIT], [LITTÉRATURE], [ESTIMÉ]) et sa source.
- Moteur de production : `amor_mol` (méthode des lignes, `scipy.integrate.solve_ivp` BDF).
- Moteur de référence : `amor_hamopy`, fondé sur une copie corrigée de hamopy (© Simon Rouchier, GNU GPL v3).

## Structure

```
moteur/
  amor_modele.py     physique de la pierre : paramètres, isotherme, perméabilités, conductivité, déformation
  amor_mol.py        moteur de production (méthode des lignes)
  amor_hamopy.py     moteur de référence (hamopy corrigé)
  hamopy/            copie locale de hamopy (GPL v3) ; modifications listées dans MODIFICATIONS_AMOR.md
simulation/
  simulation_annee.py  simulation d'une période réelle, par tranches avec points de sauvegarde
tests/               tests et protocole de validation (voir ci-dessous)
donnees/             fichier de mesures (non fourni)
resultats/           sorties (non versionnées)
```

## Installation

Python ≥ 3.13.

```
python -m venv venv
source venv/bin/activate          # Windows : venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Les imports deviennent : `from moteur import amor_mol`, `from simulation import simulation_annee`, `import hamopy`.

## Tests

À lancer depuis la racine du projet, de préférence avec `OPENBLAS_NUM_THREADS=1` (moins de mémoire, mêmes résultats).
Le moteur testé est `mol` par défaut ; `AMOR_MOTEUR=hamopy` teste le moteur de référence.

Sans fichier de mesures :

| Commande | Contenu |
| --- | --- |
| `python tests/verification.py` | T1–T6 : cas à solution connue (chaleur, vapeur, eau liquide) |
| `python tests/benchmarks_hamstad.py` | HAMSTAD n° 2 (solution analytique) et n° 5 (contre hamopy d'origine) |
| `python tests/ref_absorption_kunzel.py` | la loi de Künzel redonne l'absorption mesurée A·√t (sans moteur) |
| `python tests/test_tranches.py --jours 4` | points de sauvegarde sur une année fictive (essai rapide) |
| `python tests/comp_chaleur.py` | chaleur seule : schéma explicite contre amor_hamopy |
| `python tests/test_determinisme.py --cas chaleur` | mêmes entrées → mêmes sorties au bit près (climat synthétique) |
| `python tests/validation_moteur.py B` / `C` | phases B (T1–T6) et C (HAMSTAD) du protocole de validation |

**Avec un fichier de mesures** (non fourni, voir le format ci-dessous) :

| Commande | Ce qui lit les mesures |
| --- | --- |
| `python tests/test_determinisme.py` (cas « couple ») | février 2018 |
| `python tests/test_tranches.py --debut AAAA-MM-JJ` | 60 jours à partir de la date donnée |
| `python tests/validation_moteur.py A`, `D`, `E`, `F`, `G` | février et juillet 2018, années 2018–2019 |
| `python tests/mesure_sparsite.py` | février 2018 |

## Format du fichier de mesures

`donnees/mesures_surface.xlsx` (réglages en tête de `simulation/simulation_annee.py` : `FICHIER_DONNEES`, `FEUILLE`,
`COL_DATE`, `COL_T`, `COL_HR`) :

| Colonne | Contenu | Unité |
| --- | --- | --- |
| `Date Heure` | date et heure de la mesure | lisible par `pandas.to_datetime` |
| `T` | température au contact de la surface | °C |
| `HR` | humidité relative au contact de la surface | % (ou fraction 0–1, détectée automatiquement) |

La série est ramenée au pas horaire ; les trous de moins de 6 h sont comblés par interpolation (les plus longs sont
signalés). Les tests de validation utilisent les périodes de 2018–2019.

## Lancer une simulation

```
python simulation/simulation_annee.py --demo --jours 4     # année fictive, 4 jours (vérification rapide)
python simulation/simulation_annee.py                      # fichier de mesures, période DEBUT–FIN
python simulation/simulation_annee.py --moteur hamopy      # moteur de référence
```

Réglages en tête du script : période (`DEBUT`, `FIN`), éprouvettes, scénario d'eau (`SCENARIO` : « vapeur » ou
« mouille »), durée des tranches (`TRANCHE_JOURS`), plafond d'HR du scénario vapeur (`HR_MAX_VAPEUR`).

Sorties dans `resultats/` : `<éprouvette>_<scénario>.csv` (résultats horaires), `.png` (figure de contrôle), et
`<éprouvette>_<scénario>/` (tranches et états de reprise). Relancer reprend après la dernière tranche complète ; si
les données ou les réglages ont changé, la reprise est refusée : supprimer le dossier de l'éprouvette.

## Licence

GNU GPL v3 ou ultérieure (le moteur reprend du code de hamopy, GPL v3).
