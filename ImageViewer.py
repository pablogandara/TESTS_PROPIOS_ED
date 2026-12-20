# -*- coding: utf-8 -*-
"""
ImageViewer.py : ** REQUIRED ** El vostre codi de la classe ImageViewer.

Aquesta classe s'encarrega de visualitzar imatges i mostrar les seves metadades.

Funcionalitat:
    - Imprimir per pantalla les metadades d'una imatge
    - Mostrar la imatge en pantalla
    - Combinar ambdues accions segons la configuració

Mètodes a implementar:
    - print_image(uuid: str) -> None
        Imprimeix per pantalla totes les metadades de la imatge identificada
        per l'UUID. Ha de mostrar:
        - Dimensions (width x height)
        - Prompt (truncat si és molt llarg)
        - Model
        - Seed
        - CFG Scale
        - Steps
        - Sampler
        - Generated
        - Created Date
        - UUID
        - Path de l'arxiu

    - show_file(file: str) -> None
        Mostra la imatge especificada utilitzant PIL.
        Aquesta funció NO espera que la imatge es tanqui (asíncrona).

    - show_image(uuid: str, mode: int) -> None
        Combina print_image() i show_file() segons el mode especificat:
        - mode 0: només metadades
        - mode 1: metadades + imatge
        - mode 2: només imatge

        Aquesta funció ha d'esperar que l'usuari tanqui la imatge abans
        de retornar (síncrona). Podeu utilitzar input() per fer una pausa.

Notes:
    - Utilitzeu cfg.DISPLAY_MODE per determinar el comportament per defecte
    - Per mostrar imatges: img.show() de PIL
    - Gestioneu les excepcions si la imatge no es pot mostrar
    - El format de sortida ha de ser llegible i ben organitzat
"""

import os
import sys
import subprocess
import cfg


class ImageViewer:
    """Visualitzador: consulta les metadades a ImageData (memòria)."""

    def __init__(self, image_data):
        self._image_data = image_data

    def print_image(self, uuid: str) -> None:
        """Imprimeix les metadades de la imatge des de la memòria."""
        data = self._image_data
        if uuid not in data:
            print("ERROR: Imatge {} inexistent!".format(uuid))
            return
        width, height = data.get_dimensions(uuid)
        prompt = data.get_prompt(uuid)
        if len(prompt) > 100:
            prompt = prompt[:100] + "..."
        print("Visualitzant [{}]".format(data.get_file(uuid)))
        print(" Dimensions: {}x{} pixels".format(width, height))
        print(" Prompt:     {}".format(prompt))
        print(" Model:      {}".format(data.get_model(uuid)))
        print(" Seed:       {}".format(data.get_seed(uuid)))
        print(" CFG Scale:  {}".format(data.get_cfg_scale(uuid)))
        print(" Steps:      {}".format(data.get_steps(uuid)))
        print(" Sampler:    {}".format(data.get_sampler(uuid)))
        print(" Generated:  {}".format(data.get_generated(uuid)))
        print(" Created:    {}".format(data.get_created_date(uuid)))
        print(" UUID:       {}".format(uuid))
        print(" Arxiu:      {}".format(data.get_file(uuid)))

    def show_file(self, file: str) -> None:
        """Obre la imatge amb un visualitzador extern (no espera)."""
        if not os.path.isfile(file):
            print("ERROR: Arxiu {} inexistent!".format(file))
            return
        try:
            try:
                from PIL import Image
                Image.open(file).show()
            except ImportError:
                if sys.platform.startswith("win"):
                    os.startfile(file)
                elif sys.platform == "darwin":
                    subprocess.Popen(["open", file])
                else:
                    subprocess.Popen(["xdg-open", file])
        except Exception as e:
            print("No es pot mostrar la imatge: {}".format(e))

    def show_image(self, uuid: str, mode: int = None) -> None:
        """Mostra metadades i/o imatge segons el mode (0, 1, 2)."""
        if mode is None:
            mode = cfg.DISPLAY_MODE
        if mode < 2:
            self.print_image(uuid)
        if mode > 0:
            file = self._image_data.get_full_path(uuid)
            if file is None:
                print("ERROR: Imatge {} inexistent!".format(uuid))
                return
            self.show_file(file)
            print("Imatge mostrada. Premi Enter per continuar...")
            try:
                input()
            except EOFError:
                pass
