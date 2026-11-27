"""Vérifie l'environnement du projet avant de lancer le balayage."""

import shutil
import sys
from pathlib import Path

BIBLIOTHEQUE = Path("/media/xsdata/omc/jeff33_all/_cross_sections.xml")


def main():
    """Affiche les vérifications et renvoie 1 si un prérequis manque."""
    print(f"Python {sys.version.split()[0]}")

    try:
        import openmc
    except ImportError as erreur:
        print(f"Module Python OpenMC indisponible : {erreur}")
        module_ok = False
    else:
        print(f"Module Python OpenMC : {openmc.__version__}")
        module_ok = True

    executable = shutil.which("openmc")
    print(f"Exécutable OpenMC : {executable or 'introuvable'}")

    donnees_ok = BIBLIOTHEQUE.is_file()
    etat = "trouvé" if donnees_ok else "introuvable"
    print(f"Index JEFF 3.3 : {BIBLIOTHEQUE} ({etat})")

    if module_ok and executable and donnees_ok:
        print("Les prérequis du balayage sont présents.")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
