# Copie locale de hamopy modifiée

- Original : hamopy 0.4.0, © 2014 Simon Rouchier — https://github.com/srouchier/hamopy
  (DOI du code : https://doi.org/10.5281/zenodo.18399). Licence GNU GPL v3 (voir les en-têtes des fichiers).
- Modifié en 2026.

## Modifications (repérées par le commentaire `# [AMOR]`)

| Fichier | Modification | Raison |
| --- | --- | --- |
| `classes.py` | la température `t` est transmise à `w`, `c_w` et `k_l` dans `system_matrices`, `system_matrices_hygro` et `system_conserv` | sans elle, l'eau était toujours évaluée à 20 °C |
| `classes.py` | `Material.k_l(self, p_c, T=293.15)` accepte la température | idem |

Les autres modifications (condition imposée, limite à la saturation, sauvegarde à pas fixe, calage des pas)
sont dans `moteur/amor_hamopy.py`.
