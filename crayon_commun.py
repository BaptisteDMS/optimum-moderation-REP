"""
Modele OpenMC commun : crayon REP infini (reflexion sur toutes les faces)
=========================================================================
Utilise par scan_pas_reseau.py.
Crayon recopie de TD-EX2/q1_crayon/calc_omc.py (memes materiaux, rayons, hauteur, conditions aux limites,
source). Seule difference : statistique Monte Carlo plus elevee (TD-EX2 : 150 batches, 50 inactifs, 1000 part.).
"""
import os
import sys
import shutil
import time
import xml.etree.ElementTree as ET
import numpy as np
import openmc

DOSSIER  = os.path.dirname(os.path.abspath(__file__))
DIR_RUNS = os.path.join(DOSSIER, "runs")                                 # un sous-dossier par calcul
DIR_RES  = DOSSIER                                                      # figures et tableaux ecrits a cote des scripts
XS       = "/media/xsdata/omc/jeff33_all/_cross_sections.xml"

#################################################### Crayon (fixe)
r0, r1, r2 = 0.39, 0.40, 0.46                                            # rayons combustible / gaine int / gaine ext (cm), TD-EX2
hauteur    = 3                                                           # hauteur du motif (cm), reflexion en haut/bas
PITCH_REF  = 1.26                                                        # pas d'un REP standard (cm)
ENR_REF    = 0.03                                                        # enrichissement en U235 du TD-EX2 (fraction atomique)
BATCHES, INACTIVE, PARTICULES = 100, 30, 5000                            # statistique Monte Carlo (350 000 histoires actives)

M_H, M_O, M_B = 1.008, 15.999, 10.811                                    # masses molaires (g/mol)

#################################################### Conditions thermiques (temperatures en KELVIN)
# froid         : exactement le TD-EX2 (tout a 300 K, eau a 1 g/cm3)
# chaud_densite : eau a la densite de fonctionnement d'un REP (0,72 g/cm3, ~305 C a 155 bar), tout a 300 K
#                 -> isole l'effet de la densite de l'eau
# chaud         : idem + materiaux a 600 K (effet Doppler sur U238/U235, eau a ~600 K).
#                 Bibliotheque jeff33_all : 300 K et 600 K pour U235, U238, H1, B10, B11 ; 300 K seulement pour
#                 O16 et Zr (peu sensibles a la temperature : OpenMC prend alors 300 K, cf. tolerance) ; pas de S(a,b).
#                 Valeurs reelles d'un REP : combustible ~900 K, gaine ~600 K, eau ~580 K.
CONDITIONS = {"froid":         dict(T_fuel=300, T_gaine=300, T_eau=300, rho_eau=1.00, sab=False),
              "chaud_densite": dict(T_fuel=300, T_gaine=300, T_eau=300, rho_eau=0.72, sab=False),
              "chaud":         dict(T_fuel=600, T_gaine=600, T_eau=600, rho_eau=0.72, sab=False)}
TOLERANCE_T = 400                                                        # ecart max (K) a la temperature tabulee la plus proche
SAB_EAU = "c_H_in_H2O"


def vm_sur_vf(pitch):                                                    # rapport de moderation Vm / Vf
    return (np.asarray(pitch)**2 - np.pi*r2**2) / (np.pi*r0**2)


def verifie_donnees(cond="froid", bore=True):
    """Verifie que la bibliotheque contient ce qu'il faut et affiche, pour chaque noyau, la temperature utilisee."""
    import h5py
    libs = {m: lib.get("path") for lib in ET.parse(XS).getroot().iter("library") for m in lib.get("materials").split()}
    C = CONDITIONS[cond]
    besoin = (["B10", "B11"] if bore else []) + ([SAB_EAU] if C["sab"] else [])
    manquants = [m for m in besoin if m not in libs]
    if manquants:
        sys.exit(f"ERREUR : {manquants} absent(s) de {XS}")
    print(f"Conditions '{cond}' : T_fuel = {C['T_fuel']} K, T_gaine = {C['T_gaine']} K, T_eau = {C['T_eau']} K, "
          f"rho_eau = {C['rho_eau']} g/cm3, S(a,b) = {C['sab']}")
    if {C["T_fuel"], C["T_gaine"], C["T_eau"]} == {300}:
        return
    zr = ["Zr90", "Zr91", "Zr92", "Zr94", "Zr96"]
    for T, noyaux in [(C["T_fuel"], ["U235", "U238", "O16"]), (C["T_gaine"], zr),
                      (C["T_eau"], ["H1", "O16"] + (["B10", "B11"] if bore else []))]:
        for m in noyaux:
            with h5py.File(os.path.join(os.path.dirname(XS), libs[m]), "r") as f:
                l_T = [float(t[:-1]) for t in f[m]["kTs"].keys()]
            T_util = min(l_T, key=lambda t: abs(t - T))
            if abs(T_util - T) > TOLERANCE_T:
                sys.exit(f"ERREUR : {m} n'a pas de donnees a moins de {TOLERANCE_T} K de {T} K (dispo : {sorted(l_T)})")
            note = "" if abs(T_util - T) < 1 else "   <- temperature la plus proche disponible"
            print(f"  {m:5s} demande {T:5.0f} K -> donnees a {T_util:5.0f} K{note}")


def densite_eau(cond="froid", f_rho=1.0):                                # densite de l'eau (g/cm3) ; f_rho < 1 : eau dilatee
    return CONDITIONS[cond]["rho_eau"] * f_rho


def suffixe_enr(enr):                                                   # "" pour 3 % (calculs existants), "_enr4" pour 4 %...
    return "" if abs(enr - ENR_REF) < 1e-9 else f"_enr{enr*100:g}"


def construit_modele(pitch=PITCH_REF, bore_ppm=0, f_rho=1.0, cond="froid", enr=ENR_REF):
    """Crayon de TD-EX2/q1_crayon/calc_omc.py, recopie a l'identique.
    Seuls changent : le pas (quantite d'eau), le bore dans l'eau, la densite de l'eau
    (f_rho x densite nominale, pour le MTC) et les conditions thermiques (cond = 'froid' ou 'chaud').
    Avec pitch=1.26, bore_ppm=0, f_rho=1, cond='froid' -> exactement le crayon de l'exercice 2."""
    C = CONDITIONS[cond]
    rho_eau = densite_eau(cond, f_rho)
    if pitch <= 2*r2:
        raise ValueError(f"pas {pitch} cm <= diametre gaine {2*r2} cm")

    #################################################### Materiaux (calc_omc.py TD-EX2)
    mat_fuel = openmc.Material( name          = 'fuel',
                                temperature   = C["T_fuel"],
                                density       = 10,
                                density_units = "g/cm3",
                                components    = {"U235": enr,                    # TD-EX2 : 0.03
                                                 "U238": 1 - enr,                # TD-EX2 : 0.97
                                                 "O16" : 2},
                                percent_type  = "ao")

    mat_gaine = openmc.Material(name          = 'gaine',
                                temperature   = C["T_gaine"],
                                density       = 6.6,
                                density_units = "g/cm3",
                                components    = {"Zr"  : 1,},
                                percent_type  = "ao")

    # Eau du TD-EX2 (H1 2, O16 1, 1 g/cm3) ; ajouts : densite rho_eau et bore naturel (19,9 % B10) a bore_ppm.
    # Le bore est en ppm massique de l'eau : quand l'eau se dilate, il se dilue avec elle.
    w_b = bore_ppm * 1e-6                                                # fraction massique de bore
    n_b = w_b / (1 - w_b) * (2*M_H + M_O) / M_B                          # atomes de B par molecule d'eau
    comp_eau = {"H1": 2, "O16": 1}
    if bore_ppm > 0:
        comp_eau.update({"B10": 0.199*n_b, "B11": 0.801*n_b})
    mat_eau = openmc.Material(  name          = 'eau',
                                temperature   = C["T_eau"],
                                density       = rho_eau / (1 - w_b),
                                density_units = "g/cm3",
                                components    = comp_eau,
                                percent_type  = "ao")
    if C["sab"]:
        mat_eau.add_s_alpha_beta(SAB_EAU)                                # diffusion des neutrons sur H lie dans H2O

    materials = openmc.Materials([mat_fuel, mat_gaine, mat_eau])
    materials.cross_sections = XS

    #################################################### Surfaces (calc_omc.py TD-EX2)
    box = openmc.model.RectangularPrism(width=pitch, height=pitch, boundary_type='reflective')
    surf_fuel      = openmc.ZCylinder(r=r0)
    surf_zirc_int  = openmc.ZCylinder(r=r1)
    surf_zirc_ext  = openmc.ZCylinder(r=r2)
    z_bas  = openmc.ZPlane(-hauteur/2, boundary_type='reflective')
    z_haut = openmc.ZPlane(+hauteur/2, boundary_type='reflective')

    #################################################### Regions (calc_omc.py TD-EX2)
    reg_fuel  = -surf_fuel                          & +z_bas & -z_haut
    reg_gap   = +surf_fuel & -surf_zirc_int         & +z_bas & -z_haut
    reg_gaine = +surf_zirc_int & -surf_zirc_ext     & +z_bas & -z_haut
    reg_eau   = -box & +surf_zirc_ext               & +z_bas & -z_haut

    #################################################### Cellules (calc_omc.py TD-EX2)
    cell_fuel  = openmc.Cell(name='fuel',  fill=mat_fuel,  region=reg_fuel)
    cell_gap   = openmc.Cell(name='gap',                   region=reg_gap)
    cell_gaine = openmc.Cell(name='gaine', fill=mat_gaine, region=reg_gaine)
    cell_eau   = openmc.Cell(name='eau',   fill=mat_eau,   region=reg_eau)
    geometry = openmc.Geometry([cell_fuel, cell_gap, cell_gaine, cell_eau])

    #################################################### Parametres (calc_omc.py TD-EX2, statistique augmentee)
    entropy_mesh = openmc.RegularMesh()
    entropy_mesh.lower_left, entropy_mesh.upper_right = geometry.bounding_box
    entropy_mesh.dimension = (8, 8, 8)

    settings = openmc.Settings(
                        batches      = BATCHES,
                        inactive     = INACTIVE,
                        particles    = PARTICULES,
                        seed         = 42,
                        run_mode     = 'eigenvalue',
                        entropy_mesh = entropy_mesh,
                        source       = openmc.IndependentSource(space=openmc.stats.Point(xyz=(0.0, 0.0, 0.0))),
                        )
    if C["T_fuel"] != 300 or C["T_gaine"] != 300 or C["T_eau"] != 300:
        # chaque noyau prend ses donnees a la temperature tabulee la plus proche (ecart max TOLERANCE_T, sinon erreur)
        settings.temperature = {"method": "nearest", "tolerance": TOLERANCE_T}

    return openmc.Model(geometry=geometry, materials=materials, settings=settings)


def trace_geometrie(pitch, bore_ppm=0):
    """Coupe xy du crayon (couleur par materiau) -> geometrie_crayon_pitch_X.png a cote des scripts."""
    dossier = os.path.join(DIR_RUNS, f"plot_pitch_{pitch:.3f}")
    nom = f"geometrie_crayon_pitch_{pitch:.3f}"
    if os.path.exists(os.path.join(DIR_RES, nom + ".png")):              # deja trace
        return
    os.makedirs(dossier, exist_ok=True)
    model = construit_modele(pitch, bore_ppm)
    mat = {m.name: m for m in model.materials}
    plot = openmc.SlicePlot(name=nom)
    plot.basis, plot.origin, plot.width, plot.pixels = "xy", (0, 0, 0), (pitch, pitch), (800, 800)
    plot.color_by = "material"
    plot.colors = {mat["fuel"]: (220, 40, 40), mat["gaine"]: (110, 110, 110), mat["eau"]: (60, 120, 220)}
    plot.background = (255, 255, 255)                                    # gap (vide) en blanc
    plot.filename = nom
    model.plots = openmc.Plots([plot])
    model.export_to_xml(directory=dossier)
    openmc.plot_geometry(cwd=dossier, output=False)
    for f in os.listdir(dossier):                                        # .png (ou .ppm selon la version d'openmc)
        if f.startswith(nom) and f.endswith((".png", ".ppm")):
            os.replace(os.path.join(dossier, f), os.path.join(DIR_RES, f))
            print(f"Geometrie tracee : {f}  (rouge = UO2, blanc = gap, gris = gaine Zr, bleu = eau)")


def statepoint_valide(statepoint):
    """True si le statepoint existe et se lit ; s'il est corrompu (ecriture interrompue), on le supprime."""
    if not os.path.exists(statepoint):
        return False
    try:
        with openmc.StatePoint(statepoint) as sp:
            sp.keff
        return True
    except Exception:
        print(f"Resultat corrompu, recalcul : {statepoint}")
        shutil.rmtree(os.path.dirname(statepoint), ignore_errors=True)
        return False


def calcule_kinf(pitch, bore_ppm=0, f_rho=1.0, cond="froid", enr=ENR_REF, n_essais=3):
    """Lance le calcul (s'il n'a pas deja ete fait) et renvoie k_inf, ecart-type.
    En cas d'echec (fichier mal ecrit, interruption...), on repart d'un dossier propre et on reessaie."""
    suffixe = "" if cond == "froid" else f"_{cond}"
    dossier = os.path.join(DIR_RUNS, f"pitch_{pitch:.3f}_bore_{bore_ppm:g}_rho_{densite_eau(cond, f_rho):g}"
                                     f"{suffixe_enr(enr)}{suffixe}")
    statepoint = os.path.join(dossier, f"statepoint.{BATCHES}.h5")
    for essai in range(1, n_essais + 1):
        if statepoint_valide(statepoint):
            break
        try:
            shutil.rmtree(dossier, ignore_errors=True)                   # on repart d'un dossier propre
            os.makedirs(dossier)
            construit_modele(pitch, bore_ppm, f_rho, cond, enr).export_to_xml(directory=dossier)
            for nom in ("materials.xml", "geometry.xml", "settings.xml"):  # verifie que les entrees sont bien ecrites
                if os.path.getsize(os.path.join(dossier, nom)) == 0:
                    raise IOError(f"{nom} vide apres ecriture")
            openmc.run(cwd=dossier, output=False)
        except Exception as err:
            print(f"\n!!! ECHEC du calcul {os.path.basename(dossier)} (essai {essai}/{n_essais}) :\n    {err!r}")
            time.sleep(2)
    if not statepoint_valide(statepoint):
        sys.exit(f"\nARRET : le calcul {dossier} echoue {n_essais} fois de suite.\n"
                 f"Pour voir le message d'OpenMC :  cd {dossier} && openmc")
    with openmc.StatePoint(statepoint) as sp:
        return sp.keff.nominal_value, sp.keff.std_dev


def calcule_facteurs(pitch, cond="froid", bore_ppm=0, enr=ENR_REF, e_th=0.625, n_essais=3):
    """Calcul avec tallies (coupure thermique e_th en eV) -> k_inf, sigma, eta, epsilon, p, f.
    Milieu infini (reflexion partout) : pas de fuites, k_eff = k_inf = eta * epsilon * p * f.
      epsilon = nu-fission totale / nu-fission thermique                  (fission rapide)
      p       = absorptions thermiques / absorptions totales              (antitrappe)
      f       = absorptions thermiques combustible / absorptions thermiques totales (utilisation thermique)
      eta     = nu-fission thermique / absorptions thermiques combustible (reproduction)"""
    bore = "" if bore_ppm == 0 else f"_bore_{bore_ppm:g}"
    dossier = os.path.join(DIR_RUNS, f"facteurs_pitch_{pitch:.3f}{bore}{suffixe_enr(enr)}_{cond}")
    statepoint = os.path.join(dossier, f"statepoint.{BATCHES}.h5")
    for essai in range(1, n_essais + 1):
        if statepoint_valide(statepoint):
            break
        try:
            shutil.rmtree(dossier, ignore_errors=True)
            os.makedirs(dossier)
            model = construit_modele(pitch, bore_ppm, 1.0, cond, enr)
            cell_fuel = [c for c in model.geometry.get_all_cells().values() if c.name == "fuel"][0]
            f_e = openmc.EnergyFilter([0.0, e_th, 20.0e6])               # bin 0 = thermique, bin 1 = rapide
            t_tot = openmc.Tally(name="total")
            t_tot.filters, t_tot.scores = [f_e], ["absorption", "nu-fission"]
            t_fuel = openmc.Tally(name="fuel")
            t_fuel.filters, t_fuel.scores = [openmc.CellFilter([cell_fuel]), f_e], ["absorption"]
            model.tallies = openmc.Tallies([t_tot, t_fuel])
            model.export_to_xml(directory=dossier)
            openmc.run(cwd=dossier, output=False)
        except Exception as err:
            print(f"\n!!! ECHEC du calcul {os.path.basename(dossier)} (essai {essai}/{n_essais}) :\n    {err!r}")
            time.sleep(2)
    if not statepoint_valide(statepoint):
        sys.exit(f"\nARRET : le calcul {dossier} echoue {n_essais} fois de suite.\n"
                 f"Pour voir le message d'OpenMC :  cd {dossier} && openmc")
    with openmc.StatePoint(statepoint) as sp:
        k, dk = sp.keff.nominal_value, sp.keff.std_dev
        tot  = sp.get_tally(name="total").mean                           # [bin energie, nuclide, score]
        fuel = sp.get_tally(name="fuel").mean
    abs_th, abs_rap = tot[0, 0, 0], tot[1, 0, 0]
    nf_th,  nf_rap  = tot[0, 0, 1], tot[1, 0, 1]
    abs_th_fuel     = fuel[0, 0, 0]
    return (k, dk, nf_th / abs_th_fuel, (nf_th + nf_rap) / nf_th,
            abs_th / (abs_th + abs_rap), abs_th_fuel / abs_th)
