"""
Optimum de moderation REP - crayon seul : quantite d'eau x bore, avec MTC
========================================================================
COND = "froid"         : conditions du TD-EX2 (eau a 1 g/cm3, tout a 300 K)
COND = "chaud_densite" : eau a la densite de fonctionnement d'un REP (0,72 g/cm3), tout a 300 K
COND = "chaud"         : idem + combustible, gaine et eau a 600 K (effet Doppler)
(voir CONDITIONS dans crayon_commun.py)
La geometrie du crayon est FIXE (pastille r0, gaine r1-r2). Seule la quantite d'eau
autour du crayon change, via le pas du reseau -> rapport de moderation Vm/Vf.
Pour chaque concentration de bore de l_bore et chaque pas :
  - k_inf avec l'eau nominale (densite d)      -> courbe k_inf(Vm/Vf) et optimum de moderation
  - k_inf avec l'eau dilatee (F_PERT x d)      -> MTC (coefficient de temperature du moderateur)
       MTC ~ [rho(F_PERT x d) - rho(d)] / (F_PERT - 1) * (1/d) dd/dT
    avec (1/d) dd/dT la dilatation relative de l'eau aux conditions REP (~300 C, 155 bar).
    Quand l'eau se dilate, le bore dissous se dilue avec elle.
On en deduit, pour chaque bore, le Vm/Vf limite (MTC = 0) et le MTC au point nominal REP.
Hypothese : seul l'effet de densite est pris en compte dans le MTC (composante dominante).
Le script trace aussi la geometrie du crayon (png) au pas min, nominal et max, et les facteurs
p (antitrappe) et f (utilisation thermique) a BORE_BASE ppm (formule des 4 facteurs, k_eff = k_inf sans fuite).
Enfin, a BORE_BASE ppm, il refait k_inf, les 4 facteurs et le MTC pour plusieurs enrichissements (L_ENR).

A lancer DANS la VM apptainer (openmc n'est installe que la) :
    cd ~/optimum-moderation-REP
    python3 scan_pas_reseau.py
Les calculs deja faits ne sont pas relances (statepoint deja present dans runs/).
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from crayon_commun import (calcule_kinf, calcule_facteurs, trace_geometrie, vm_sur_vf, verifie_donnees,
                           densite_eau, PITCH_REF, ENR_REF, DIR_RES, r0, r2)

#################################################### Parametres de l'etude
COND     = "chaud"                                                       # "froid", "chaud_densite" ou "chaud"
l_bore   = [0, 500, 1000, 1500, 2000]                                    # concentrations en bore (ppm massique)
l_pitch  = np.unique(np.append(np.round(np.linspace(0.95, 2.20, 12), 3), PITCH_REF))   # pas (cm), > 2*r2 = 0.92
F_PERT   = 0.90                                                          # eau dilatee : densite x F_PERT (pour le MTC)
DILAT    = -2.7e-3                                                       # (1/d) dd/dT de l'eau a ~300 C, 155 bar (1/K)
BORE_BASE = 1500                                                        # bore (ppm) des etudes 4 facteurs et enrichissement
L_ENR    = [0.02, 0.03, 0.04]                                            # enrichissements en U235 (fraction atomique)


def pitch_de(r):                                                         # pas (cm) correspondant a un Vm/Vf
    return np.sqrt(r*np.pi*r0**2 + np.pi*r2**2)


def reactivite(k, dk):                                                   # rho = (k-1)/k en pcm, et son ecart-type
    return (k - 1) / k * 1e5, dk / k**2 * 1e5


def optimum(l_r, l_k, l_dk):
    """Max de k_inf : parabole ponderee sur les 5 points autour du max (plus fin que le pas de la grille)."""
    i = int(np.argmax(l_k))
    if i in (0, len(l_r) - 1):
        print(f"  ATTENTION : optimum au bord de la grille (Vm/Vf = {l_r[i]:.2f}), elargir l_pitch")
        return l_r[i], l_k[i]
    j0 = min(max(i - 2, 0), len(l_r) - 5)
    coef = np.polyfit(l_r[j0:j0+5], l_k[j0:j0+5], 2, w=1/l_dk[j0:j0+5])
    r_opt = -coef[1] / (2*coef[0])
    return r_opt, np.polyval(coef, r_opt)


def limite_mtc(l_r, l_mtc):
    """Vm/Vf ou le MTC passe de negatif a positif (interpolation lineaire), nan si pas de changement de signe."""
    for i in range(len(l_r) - 1):
        if l_mtc[i] < 0 <= l_mtc[i+1]:
            return l_r[i] - l_mtc[i] * (l_r[i+1] - l_r[i]) / (l_mtc[i+1] - l_mtc[i])
    return np.nan


def trace_facteurs(l_r, ETA, EPS, P, Fu, K, DK, r_ref, cond, fichier, bore=0):
    """Figure de la formule des 4 facteurs : k_eff = k_inf = eta * epsilon * p * f (milieu infini, sans fuite).
    En haut : tous les termes et k_eff sur le meme graphe ; en bas : zoom sur p, f et p x f."""
    i_k, i_pf = int(np.argmax(K)), int(np.argmax(P*Fu))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 11), sharex=True, layout="constrained",
                                   gridspec_kw={"height_ratios": [3, 2]})
    courbes = [(ETA, r"$\eta$ : reproduction",          "#7b3fa0", "D"),
               (EPS, r"$\varepsilon$ : fission rapide",  "#2e8b57", "v"),
               (P,   r"$p$ : antitrappe",                "#2a6fb0", "o"),
               (Fu,  r"$f$ : utilisation thermique",     "#c0392b", "s")]
    for y, nom, c, m in courbes:
        ax1.plot(l_r, y, marker=m, ms=5, color=c, lw=1.8, label=nom)
        ax1.annotate(nom.split(" :")[0], (l_r[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                     color=c, fontsize=12, va="center")
    ax1.errorbar(l_r, K, yerr=DK, fmt="o-", ms=6, lw=3, capsize=3, color="k",
                 label=r"$k_{eff} = k_\infty$ OpenMC (sans fuite)")
    ax1.plot(l_r, ETA*EPS*P*Fu, "x", color="#e67e22", ms=9, mew=2, label=r"$\eta\,\varepsilon\,p\,f$ (verification)")
    ax1.annotate(r"$k_{eff}$", (l_r[-1], K[-1]), xytext=(6, 0), textcoords="offset points", fontsize=12,
                 fontweight="bold", va="center")
    ax1.plot(l_r[i_k], K[i_k], "*", color="gold", mec="k", ms=18, zorder=5)
    ax1.annotate(f"optimum de moderation\nVm/Vf ~ {l_r[i_k]:.2f}, k = {K[i_k]:.3f}", (l_r[i_k], K[i_k]),
                 xytext=(10, 22), textcoords="offset points", fontsize=9)
    ax1.set_ylabel("Valeur du facteur")
    ax1.set_title(r"$k_{eff} = \eta \cdot \varepsilon \cdot p \cdot f$  -  crayon UO2 3 %, "
                  f"bore {bore} ppm, conditions {cond}")

    ax2.plot(l_r, P,    "o-", color="#2a6fb0", lw=2, label=r"$p$ : antitrappe (augmente avec l'eau)")
    ax2.plot(l_r, Fu,   "s-", color="#c0392b", lw=2, label=r"$f$ : utilisation thermique (diminue avec l'eau)")
    ax2.plot(l_r, P*Fu, "^--", color="k", lw=1.5, label=r"produit $p \times f$")
    ax2.plot(l_r[i_pf], (P*Fu)[i_pf], "*", color="k", ms=14)
    ax2.set_ylabel("Facteur")
    ax2.set_xlabel(r"Rapport de moderation $V_m/V_f$")
    ax2.text(0.02, 0.04, "sous-modere : p limite", transform=ax2.transAxes, fontsize=9)
    ax2.text(0.98, 0.04, "sur-modere : f limite", transform=ax2.transAxes, ha="right", fontsize=9)

    for ax in (ax1, ax2):
        ax.axvline(r_ref, color="gray", ls="--", label="REP nominal (pas 1.26 cm)")
        ax.grid(alpha=0.3)
    ax1.set_ylim(bottom=min(P.min(), Fu.min()) - 0.25)                   # place en bas pour la legende
    ax1.legend(loc="lower right", fontsize=9, ncol=2)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.55, 0.03), fontsize=9)
    ax1.set_xlim(right=l_r[-1] * 1.07)                                   # place pour les etiquettes en bout de courbe
    fig.savefig(fichier, dpi=150)
    return fig


if __name__ == "__main__":
    verifie_donnees(COND, bore=any(l_bore))
    SUF = f"_{COND}"                                                     # suffixe des fichiers de resultats

    #################################################### Geometrie du crayon (png) : seul le carre d'eau change
    for p in (l_pitch[0], PITCH_REF, l_pitch[-1]):
        trace_geometrie(p)

    #################################################### Calculs
    l_r = vm_sur_vf(l_pitch)
    i_ref = int(np.where(l_pitch == PITCH_REF)[0][0])
    nb, npi = len(l_bore), len(l_pitch)
    K, DK, KP, DKP = (np.zeros((nb, npi)) for _ in range(4))             # [i_bore, i_pitch]
    for ib, ppm in enumerate(l_bore):
        for ip, pitch in enumerate(l_pitch):
            K[ib, ip],  DK[ib, ip]  = calcule_kinf(pitch, ppm, 1.0,    COND)   # eau nominale
            KP[ib, ip], DKP[ib, ip] = calcule_kinf(pitch, ppm, F_PERT, COND)   # eau dilatee (pour le MTC)
            n_fait = ib*npi + ip + 1
            print(f"[{n_fait:3d}/{nb*npi}] bore {ppm:4d} ppm, pas {pitch:.3f} cm : k_inf = {K[ib, ip]:.5f}", flush=True)

    rho,  drho  = reactivite(K,  DK)
    rhop, drhop = reactivite(KP, DKP)
    MTC  = (rhop - rho) / (F_PERT - 1.0) * DILAT                         # (variation relative de densite) x dilatation
    DMTC = np.hypot(drho, drhop) / abs(F_PERT - 1.0) * abs(DILAT)

    #################################################### Resultats par concentration de bore
    l_opt, l_lim = [], []
    for ib, ppm in enumerate(l_bore):
        print(f"\n===== bore = {ppm} ppm =====")
        print(f"{'pitch (cm)':>10} {'Vm/Vf':>7} {'k_inf':>19} {'MTC (pcm/K)':>17}")
        for ip in range(npi):
            print(f"{l_pitch[ip]:10.3f} {l_r[ip]:7.2f}   {K[ib, ip]:.5f} +- {DK[ib, ip]:.5f}"
                  f" {MTC[ib, ip]:+9.1f} +- {DMTC[ib, ip]:4.1f}")
        l_opt.append(optimum(l_r, K[ib], DK[ib]))
        l_lim.append(limite_mtc(l_r, MTC[ib]))

    print(f"\n===== Synthese - conditions '{COND}' (eau a {densite_eau(COND)} g/cm3) - "
          f"REP nominal : pas {PITCH_REF} cm, Vm/Vf = {l_r[i_ref]:.2f} =====")
    print(" bore (ppm) | optimum k_inf : Vm/Vf (pas)  k_inf | MTC = 0 : Vm/Vf (pas) | MTC nominal (pcm/K)")
    for ib, ppm in enumerate(l_bore):
        r_opt, k_opt = l_opt[ib]
        etat = "OK" if MTC[ib, i_ref] + 2*DMTC[ib, i_ref] < 0 else "MTC >= 0 !"
        print(f" {ppm:10d} | {r_opt:5.2f} ({pitch_de(r_opt):.3f} cm)  {k_opt:.5f} | "
              f"{l_lim[ib]:5.2f} ({pitch_de(l_lim[ib]):.3f} cm) | {MTC[ib, i_ref]:+6.1f} +- {DMTC[ib, i_ref]:4.1f}  {etat}")

    #################################################### Sauvegarde des tableaux de resultats
    np.savetxt(os.path.join(DIR_RES, f"resultats_kinf_mtc{SUF}.txt"),
               [(ppm, l_pitch[ip], l_r[ip], K[ib, ip], DK[ib, ip], KP[ib, ip], DKP[ib, ip], MTC[ib, ip], DMTC[ib, ip])
                for ib, ppm in enumerate(l_bore) for ip in range(npi)],
               header=f"conditions {COND}, eau {densite_eau(COND)} g/cm3, f_pert = {F_PERT}, dilatation = {DILAT} /K\n"
                      "bore_ppm  pitch_cm  Vm_sur_Vf  k_inf  sigma_k  k_inf_pert  sigma_k_pert  MTC_pcm_K  sigma_MTC",
               fmt="%.5f")
    np.savetxt(os.path.join(DIR_RES, f"synthese_bore{SUF}.txt"),
               [(ppm, l_opt[ib][0], pitch_de(l_opt[ib][0]), l_opt[ib][1], l_lim[ib], pitch_de(l_lim[ib]),
                 MTC[ib, i_ref], DMTC[ib, i_ref]) for ib, ppm in enumerate(l_bore)],
               header="bore_ppm  Vm_sur_Vf_opt  pas_opt_cm  k_inf_max  Vm_sur_Vf_MTC0  pas_MTC0_cm  "
                      "MTC_nominal_pcm_K  sigma_MTC", fmt="%.5f")

    #################################################### Figure 1 : k_inf et MTC = f(Vm/Vf), une courbe par bore
    couleurs = plt.cm.viridis(np.linspace(0, 0.9, nb))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 9), sharex=True, layout="constrained")
    for ib, ppm in enumerate(l_bore):
        ax1.errorbar(l_r, K[ib], yerr=DK[ib], fmt="o-", ms=4, capsize=3, color=couleurs[ib], label=f"{ppm} ppm")
        ax1.plot(*l_opt[ib], "*", color=couleurs[ib], ms=14, mec="k")
        ax2.errorbar(l_r, MTC[ib], yerr=DMTC[ib], fmt="s-", ms=4, capsize=3, color=couleurs[ib], label=f"{ppm} ppm")
    ax1.set_ylabel(r"$k_\infty$")
    ax1.set_title(f"Optimum de moderation et MTC - crayon REP UO2 3 % - conditions {COND} (etoiles = optimum)")
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_ylabel("MTC (pcm/K)")
    ax2.set_xlabel(r"Rapport de moderation $V_m/V_f$")
    ax2.text(0.03, 0.05, "MTC < 0 : stable", transform=ax2.transAxes)
    ax2.text(0.97, 0.92, "MTC > 0 : interdit", transform=ax2.transAxes, ha="right")
    for ax in (ax1, ax2):
        ax.axvline(l_r[i_ref], color="gray", ls="--", label=f"REP nominal (pas {PITCH_REF} cm)")
        ax.grid(alpha=0.3)
    ax1.legend(title="Bore", loc="upper right")
    fig.savefig(os.path.join(DIR_RES, f"resultats_kinf_mtc{SUF}.png"), dpi=150)

    #################################################### Figure 2 : synthese en fonction du bore
    fig2, (bx1, bx2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True, layout="constrained")
    bx1.plot(l_bore, [o[0] for o in l_opt], "o-", color="k", label=r"optimum de $k_\infty$")
    bx1.plot(l_bore, l_lim, "s--", color="#b2182b", label="limite MTC = 0 (ne pas depasser)")
    bx1.axhline(l_r[i_ref], color="gray", ls="--", label=f"REP nominal (pas {PITCH_REF} cm)")
    bx1.set_ylabel(r"$V_m/V_f$")
    bx1.set_title(f"Quantite d'eau admissible en fonction du bore - conditions {COND}")
    bx1.legend()
    bx2.errorbar(l_bore, MTC[:, i_ref], yerr=DMTC[:, i_ref], fmt="o-", capsize=3, color="#2a6fb0")
    bx2.axhline(0, color="k", lw=0.8)
    bx2.set_ylabel(f"MTC au REP nominal (pcm/K)")
    bx2.set_xlabel("Concentration en bore (ppm)")
    for bx in (bx1, bx2):
        bx.grid(alpha=0.3)
    fig2.savefig(os.path.join(DIR_RES, f"synthese_bore{SUF}.png"), dpi=150)

    #################################################### Figure 3 : facteurs p et f a BORE_BASE ppm (formule des 4 facteurs)
    print(f"\nFacteurs de la formule des 4 facteurs (bore {BORE_BASE} ppm) :")
    FAC = np.array([calcule_facteurs(p, COND, BORE_BASE) for p in l_pitch])         # colonnes : k, dk, eta, eps, p, f
    Kf, DKf, ETA, EPS, P, Fu = FAC.T
    print(f"{'pas (cm)':>8} {'Vm/Vf':>6} {'eta':>7} {'eps':>7} {'p':>7} {'f':>7} {'p*f':>7} "
          f"{'eta.eps.p.f':>11} {'k_eff OpenMC':>20}")
    for i in range(npi):
        print(f"{l_pitch[i]:8.3f} {l_r[i]:6.2f} {ETA[i]:7.4f} {EPS[i]:7.4f} {P[i]:7.4f} {Fu[i]:7.4f} "
              f"{P[i]*Fu[i]:7.4f} {ETA[i]*EPS[i]*P[i]*Fu[i]:11.5f} {Kf[i]:11.5f} +- {DKf[i]:.5f}")
    np.savetxt(os.path.join(DIR_RES, f"facteurs_4_bore{BORE_BASE}{SUF}.txt"),
               np.column_stack([l_pitch, l_r, ETA, EPS, P, Fu, P*Fu, Kf, DKf]),
               header=f"conditions {COND}, eau {densite_eau(COND)} g/cm3, bore {BORE_BASE} ppm, coupure thermique 0.625 eV\n"
                      "pitch_cm  Vm_sur_Vf  eta  epsilon  p  f  p*f  k_eff(=k_inf)  sigma_k", fmt="%.5f")

    trace_facteurs(l_r, ETA, EPS, P, Fu, Kf, DKf, l_r[i_ref], COND,
                   os.path.join(DIR_RES, f"facteurs_4_bore{BORE_BASE}{SUF}.png"), BORE_BASE)
    #################################################### Figure 4 : effet de l'enrichissement a BORE_BASE ppm
    print(f"\n===== Effet de l'enrichissement (bore {BORE_BASE} ppm) =====")
    ne = len(L_ENR)
    KE, DKE, ETAE, EPSE, PE, FE, KPE, DKPE = (np.zeros((ne, npi)) for _ in range(8))
    for ie, enr in enumerate(L_ENR):
        for ip, pitch in enumerate(l_pitch):
            KE[ie, ip], DKE[ie, ip], ETAE[ie, ip], EPSE[ie, ip], PE[ie, ip], FE[ie, ip] = \
                calcule_facteurs(pitch, COND, BORE_BASE, enr)                     # eau nominale + 4 facteurs
            KPE[ie, ip], DKPE[ie, ip] = calcule_kinf(pitch, BORE_BASE, F_PERT, COND, enr)   # eau dilatee (MTC)
            print(f"[{ie*npi + ip + 1:3d}/{ne*npi}] enrichissement {enr*100:g} %, pas {pitch:.3f} cm : "
                  f"k_inf = {KE[ie, ip]:.5f}", flush=True)
    rhoE,  drhoE  = reactivite(KE,  DKE)
    rhopE, drhopE = reactivite(KPE, DKPE)
    MTCE  = (rhopE - rhoE) / (F_PERT - 1.0) * DILAT
    DMTCE = np.hypot(drhoE, drhopE) / abs(F_PERT - 1.0) * abs(DILAT)
    l_optE = [optimum(l_r, KE[ie], DKE[ie]) for ie in range(ne)]
    l_limE = [limite_mtc(l_r, MTCE[ie]) for ie in range(ne)]

    print(f"\n enrich. | optimum k_inf : Vm/Vf (pas)  k_inf | MTC = 0 : Vm/Vf | au REP nominal : k_inf   MTC (pcm/K)")
    for ie, enr in enumerate(L_ENR):
        r_opt, k_opt = l_optE[ie]
        print(f" {enr*100:5.1f} % | {r_opt:5.2f} ({pitch_de(r_opt):.3f} cm)  {k_opt:.5f} | {l_limE[ie]:15.2f} | "
              f"{KE[ie, i_ref]:.5f}  {MTCE[ie, i_ref]:+6.1f} +- {DMTCE[ie, i_ref]:.1f}")
    np.savetxt(os.path.join(DIR_RES, f"enrichissement_bore{BORE_BASE}{SUF}.txt"),
               [(enr, l_pitch[ip], l_r[ip], KE[ie, ip], DKE[ie, ip], ETAE[ie, ip], EPSE[ie, ip], PE[ie, ip],
                 FE[ie, ip], MTCE[ie, ip], DMTCE[ie, ip]) for ie, enr in enumerate(L_ENR) for ip in range(npi)],
               header=f"conditions {COND}, bore {BORE_BASE} ppm\n"
                      "enrichissement  pitch_cm  Vm_sur_Vf  k_inf  sigma_k  eta  epsilon  p  f  MTC_pcm_K  sigma_MTC",
               fmt="%.5f")

    coulE = ["#2a6fb0", "#e67e22", "#c0392b"] + list(plt.cm.tab10.colors)  # une couleur par enrichissement
    fig4, (ex1, ex2, ex3) = plt.subplots(3, 1, figsize=(9, 12), sharex=True, layout="constrained")
    for ie, enr in enumerate(L_ENR):
        c, nom = coulE[ie], f"{enr*100:g} %"
        ex1.errorbar(l_r, KE[ie], yerr=DKE[ie], fmt="o-", ms=4, capsize=2, color=c, label=nom)
        ex1.plot(*l_optE[ie], "*", color=c, ms=15, mec="k")
        ex2.errorbar(l_r, MTCE[ie], yerr=DMTCE[ie], fmt="s-", ms=4, capsize=2, color=c, label=nom)
        ex3.plot(l_r, PE[ie], "o-", ms=4, color=c, label=f"p ({nom})")
        ex3.plot(l_r, FE[ie], "s--", ms=4, color=c, label=f"f ({nom})")
    ex1.set_ylabel(r"$k_{eff} = k_\infty$ (sans fuite)")
    ex1.set_title(f"Effet de l'enrichissement - crayon UO2, bore {BORE_BASE} ppm, conditions {COND} (etoiles = optimum)")
    ex1.legend(title="Enrichissement U235", loc="lower right")
    ex2.axhline(0, color="k", lw=0.8)
    ex2.set_ylabel("MTC (pcm/K)")
    ex2.legend(title="Enrichissement U235", loc="upper left")
    ex3.set_ylabel("Facteur")
    ex3.set_xlabel(r"Rapport de moderation $V_m/V_f$")
    ex3.legend(ncol=2, fontsize=8, loc="lower right")
    for ex in (ex1, ex2, ex3):
        ex.axvline(l_r[i_ref], color="gray", ls="--")
        ex.grid(alpha=0.3)
    ex1.text(l_r[i_ref], 0.02, " REP nominal", transform=ex1.get_xaxis_transform(), color="gray", fontsize=9)
    fig4.savefig(os.path.join(DIR_RES, f"enrichissement_bore{BORE_BASE}{SUF}.png"), dpi=150)
    plt.show()
