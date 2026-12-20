# -*- coding: utf-8 -*-
"""
Gallery.py : ** REQUIRED ** El vostre codi de la classe Gallery.

Aquesta classe s'encarrega de gestionar galeries d'imatges en format JSON.

Funcionalitat:
    - Llegir galeries des d'arxius JSON
    - Visualitzar totes les imatges d'una galeria
    - Afegir i eliminar imatges de la galeria

Format JSON d'una galeria:
{
  "gallery_name": "Cyberpunk Cities",
  "description": "Collection of futuristic urban landscapes",
  "created_date": "2025-09-30",
  "images": [
    "generated_images/city_001.png",
    "generated_images/city_neon_12.png",
    "generated_images/urban_street_45.png"
  ]
}

Mètodes a implementar:
    - load_file(file: str) -> None
        Llegeix un arxiu JSON amb la definició de la galeria.
        Ha de validar que cada imatge referenciada existeix a la col·lecció.
        Si una imatge no existeix, l'ignora i continua processant.
        Emmagatzema internament els UUID de les imatges vàlides.

    - show() -> None
        Visualitza totes les imatges de la galeria en ordre utilitzant
        ImageViewer.show_image().

    - add_image_at_end(uuid: str) -> None
        Afegeix una imatge al final de la galeria.

    - remove_first_image() -> None
        Elimina la primera imatge de la galeria.

    - remove_last_image() -> None
        Elimina l'última imatge de la galeria.

Notes:
    - Utilitzeu la llibreria json per llegir els arxius
    - Els paths dins el JSON són relatius a ROOT_DIR
    - Cada galeria és un objecte independent (instància de Gallery)
    - Podeu tenir múltiples galeries actives simultàniament
    - Les operacions d'afegir/eliminar no fan cap cerca a la llista
"""

import json
import os
import cfg


class Gallery:
    """
    Estructura interna:
        images : llista de UUIDs (ordre de visualització). Afegir al final és
                 immediat; treure el primer o l'últim també, perquè les
                 galeries són petites.
    """

    def __init__(self, image_id=None, viewer=None):
        self._image_id = image_id
        self._viewer = viewer
        # Les metadades (per validar UUIDs) s'obtenen del visualitzador
        self._image_data = getattr(viewer, "_image_data", None)
        self.name = ""
        self.description = ""
        self.created_date = ""
        self.images = []

    def _find_uuid(self, path: str):
        """Cerca el UUID d'un path del JSON provant-ne formes equivalents."""
        if self._image_id is None:
            return None
        candidates = [path]
        try:
            candidates.append(cfg.get_canonical_pathfile(path))
        except ValueError:
            pass
        prefix = os.path.basename(os.path.normpath(cfg.ROOT_DIR)) + '/'
        normalized = path.replace('\\', '/')
        if normalized.startswith(prefix):
            candidates.append(normalized[len(prefix):])
        for candidate in candidates:
            uuid = self._image_id.get_uuid(candidate)
            if uuid is not None and (self._image_data is None or uuid in self._image_data):
                return uuid
        return None

    def load_file(self, file: str) -> None:
        """Carrega una galeria JSON, ignorant les imatges inexistents."""
        try:
            with open(file, 'r', encoding='utf-8') as f:
                content = json.load(f)
        except OSError as e:
            print("ERROR: No es pot llegir la galeria {}: {}".format(file, e))
            raise
        except ValueError as e:
            print("ERROR: Galeria {} amb format JSON incorrecte: {}".format(file, e))
            return

        self.name = content.get("gallery_name", "")
        self.description = content.get("description", "")
        self.created_date = content.get("created_date", "")
        self.images = []
        for path in content.get("images", []):
            uuid = self._find_uuid(path)
            if uuid is None:
                print("WARNING: Imatge [{}] no trobada a la col·lecció; s'ignora.".format(path))
            else:
                self.images.append(uuid)

    def show(self) -> None:
        """Visualitza en ordre totes les imatges de la galeria."""
        if self._viewer is None:
            print("ERROR: Galeria sense visualitzador!")
            return
        print("Galeria: {} ({} imatges)".format(self.name, len(self.images)))
        for uuid in self.images:
            self._viewer.show_image(uuid, cfg.DISPLAY_MODE)

    def add_image_at_end(self, uuid: str) -> None:
        self.images.append(uuid)

    def remove_first_image(self) -> None:
        if self.images:
            self.images.pop(0)

    def remove_last_image(self) -> None:
        if self.images:
            self.images.pop()

    def __len__(self) -> int:
        return len(self.images)
