"""
Optimum de moderation REP - balayage du pas du reseau
=====================================================
Crayon REP infini (reflexion sur toutes les faces) : on fait varier le pas du reseau
-> donc le rapport de moderation Vm/Vf (volume d'eau / volume de combustible)
-> et on trace k_inf = f(Vm/Vf) pour trouver l'optimum de moderation.

Base : calc_omc.py du TD-EX2 (memes materiaux et meme geometrie de crayon).
A lancer DANS la VM apptainer (openmc n'est installe que la) :
    cd ~/optimum-moderation-REP/calculs
    python3 scan_pas_reseau.py
Les calculs deja faits ne sont pas relances (statepoint deja present dans runs/).
"""
import os
import numpy as np
import openmc
import matplotlib.pyplot as plt

DOSSIER   = os.path.dirname(os.path.abspath(__file__))
DIR_RUNS  = os.path.join(DOSSIER, "runs")                                # un sous-dossier par calcul (ignore par git)
DIR_RES   = os.path.join(DOSSIER, "..", "resultats")                     # figures et tableaux (versionnes)
XS        = "/media/xsdata/omc/jeff33_all/_cross_sections.xml"

#################################################### Parametres de l'etude
r0, r1, r2 = 0.39, 0.40, 0.46                                            # rayons combustible / gaine int / gaine ext (cm)
hauteur    = 3                                                           # hauteur du motif (cm), reflexion en haut/bas
l_pitch    = np.round(np.linspace(0.95, 2.20, 12), 3)                    # pas du reseau (cm) ; doit rester > 2*r2 = 0.92
pitch_ref  = 1.26                                                        # pas d'un REP standard (pour reperer le point nominal)
BATCHES, INACTIVE, PARTICULES = 100, 30, 5000                            # statistique Monte Carlo


def vm_sur_vf(pitch):                                                    # rapport de moderation Vm / Vf
    return (pitch**2 - np.pi*r2**2) / (np.pi*r0**2)


def construit_modele(pitch):
    #################################################### Materiaux (identiques au TD-EX2)
    mat_fuel = openmc.Material(name="fuel", temperature=300)
    mat_fuel.set_density("g/cm3", 10)
    mat_fuel.add_components({"U235": 0.03, "U238": 0.97, "O16": 2}, percent_type="ao")

    mat_gaine = openmc.Material(name="gaine", temperature=300)
    mat_gaine.set_density("g/cm3", 6.6)
    mat_gaine.add_components({"Zr": 1}, percent_type="ao")

    mat_eau = openmc.Material(name="eau", temperature=300)
    mat_eau.set_density("g/cm3", 1)
    mat_eau.add_components({"H1": 2, "O16": 1}, percent_type="ao")

    materials = openmc.Materials([mat_fuel, mat_gaine, mat_eau])
    materials.cross_sections = XS

    #################################################### Geometrie : crayon dans un carre de cote pitch
    box     = openmc.model.RectangularPrism(width=pitch, height=pitch, boundary_type="reflective")
    s_fuel  = openmc.ZCylinder(r=r0)
    s_g_int = openmc.ZCylinder(r=r1)
    s_g_ext = openmc.ZCylinder(r=r2)
    z_bas   = openmc.ZPlane(-hauteur/2, boundary_type="reflective")
    z_haut  = openmc.ZPlane(+hauteur/2, boundary_type="reflective")
    z = +z_bas & -z_haut
    cells = [openmc.Cell(name="fuel",  fill=mat_fuel,  region=-s_fuel & z),
             openmc.Cell(name="gap",                   region=+s_fuel & -s_g_int & z),
             openmc.Cell(name="gaine", fill=mat_gaine, region=+s_g_int & -s_g_ext & z),
             openmc.Cell(name="eau",   fill=mat_eau,   region=-box & +s_g_ext & z)]
    geometry = openmc.Geometry(cells)

    #################################################### Parametres du calcul
    settings = openmc.Settings()
    settings.run_mode  = "eigenvalue"
    settings.batches   = BATCHES
    settings.inactive  = INACTIVE
    settings.particles = PARTICULES
    settings.seed      = 42
    settings.source    = openmc.IndependentSource(space=openmc.stats.Point((0., 0., 0.)))

    return openmc.Model(geometry=geometry, materials=materials, settings=settings)


def calcule_kinf(pitch):                                                 # lance (si besoin) et relit k_inf +- ecart-type
    dossier = os.path.join(DIR_RUNS, f"pitch_{pitch:.3f}")
    statepoint = os.path.join(dossier, f"statepoint.{BATCHES}.h5")
    if not os.path.exists(statepoint):
        os.makedirs(dossier, exist_ok=True)
        construit_modele(pitch).export_to_xml(directory=dossier)
        openmc.run(cwd=dossier, output=False)
    with openmc.StatePoint(statepoint) as sp:
        return sp.keff.nominal_value, sp.keff.std_dev


if __name__ == "__main__":
    os.makedirs(DIR_RES, exist_ok=True)
    l_k, l_dk = [], []
    for pitch in l_pitch:
        k, dk = calcule_kinf(pitch)
        l_k.append(k); l_dk.append(dk)
        print(f"pitch = {pitch:.3f} cm   Vm/Vf = {vm_sur_vf(pitch):5.2f}   k_inf = {k:.5f} +- {dk:.5f}")
    l_k, l_dk = np.array(l_k), np.array(l_dk)
    l_r = vm_sur_vf(l_pitch)

    #################################################### Sauvegarde du tableau de resultats
    np.savetxt(os.path.join(DIR_RES, "kinf_vs_moderation.txt"),
               np.column_stack([l_pitch, l_r, l_k, l_dk]),
               header="pitch_cm  Vm_sur_Vf  k_inf  sigma_k", fmt="%.5f")

    #################################################### Figure k_inf = f(Vm/Vf)
    i_opt = np.argmax(l_k)
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.errorbar(l_r, l_k, yerr=l_dk, fmt="o-", capsize=3, label="OpenMC (crayon infini)")
    ax.axvline(vm_sur_vf(pitch_ref), color="gray", ls="--", label=f"REP nominal (pas {pitch_ref} cm)")
    ax.plot(l_r[i_opt], l_k[i_opt], "r*", ms=14, label=f"optimum ~ Vm/Vf = {l_r[i_opt]:.2f}")
    ax.text(0.03, 0.05, "sous-modere", transform=ax.transAxes)
    ax.text(0.97, 0.05, "sur-modere", transform=ax.transAxes, ha="right")
    ax.set_xlabel(r"Rapport de moderation $V_m/V_f$")
    ax.set_ylabel(r"$k_\infty$")
    ax.set_title("Optimum de moderation - crayon REP UO2 3 %")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(os.path.join(DIR_RES, "kinf_vs_moderation.png"), dpi=150)
    plt.show()
