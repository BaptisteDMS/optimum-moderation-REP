# Optimum de modération REP

Projet M2EN (méthodes numériques). On étudie comment le facteur de multiplication k∞ d'un crayon REP
varie avec le **rapport de modération Vm/Vf** (volume d'eau / volume de combustible), pour trouver
l'**optimum de modération** et situer le REP nominal par rapport à lui (sous-modéré ou sur-modéré).

## Organisation

| Dossier | Contenu |
|---|---|
| `calculs/` | Scripts OpenMC (un script par étude) |
| `analyse/` | Post-traitement : courbes, comparaisons, ajustements |
| `resultats/` | Figures `.png` et tableaux `.txt` produits par les scripts |

Les sorties OpenMC (`*.h5`, `*.xml`, `calculs/runs/`) ne sont **pas** versionnées : elles se régénèrent.

## Lancer un calcul

OpenMC n'est installé que dans la VM apptainer :

```bash
bash /net/etudiant/lib/meth-num/M2EN/sing/run_etudiant.txt   # entrer dans la VM
cd ~/optimum-moderation-REP/calculs
python3 scan_pas_reseau.py
```

`scan_pas_reseau.py` fait varier le pas du réseau de 0,95 à 2,20 cm (Vm/Vf de 0,5 à 8,7), lance un
calcul OpenMC par pas (sans relancer ceux déjà faits) puis écrit `resultats/kinf_vs_moderation.png` et `.txt`.
Le REP nominal (pas 1,26 cm) correspond à Vm/Vf ≈ 1,9.

## Pistes d'étude

- [ ] k∞ = f(Vm/Vf) en faisant varier le pas du réseau (`calculs/scan_pas_reseau.py`)
- [ ] Même étude en faisant varier la densité de l'eau (température, vide)
- [ ] Effet de l'enrichissement (3 %, 4 %, 5 %) sur la position de l'optimum
- [ ] Effet du bore soluble : l'optimum se déplace vers les faibles Vm/Vf
- [ ] Décomposition en facteurs (formule des 4 facteurs) : p et f en fonction de Vm/Vf
- [ ] Lien avec la sûreté : coefficient de vide / de température modérateur

## Répartition

| Qui | Quoi |
|---|---|
| Baptiste | |
| Collègue | |

## Travailler à deux

```bash
git pull                         # toujours avant de commencer
# ... modifications ...
git add -A
git commit -m "message clair"
git push
```

Pour éviter les conflits : chacun travaille sur des fichiers différents.
