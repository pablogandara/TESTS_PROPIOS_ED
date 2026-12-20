# -*- coding: utf-8 -*-
"""
ImageFiles.py : ** REQUIRED ** El vostre codi de la classe ImageFiles.

Aquesta classe s'encarrega de gestionar el llistat d'arxius PNG dins la col·lecció d'imatges.

Funcionalitat:
    - Recórrer el filesystem a partir de ROOT_DIR per trobar tots els arxius PNG
    - Mantenir una representació en memòria dels arxius presents
    - Detectar quins arxius s'han afegit o eliminat des de l'última lectura

Mètodes a implementar:
    - reload_fs(path: str) -> None
        Recorre el directori especificat i actualitza la llista d'arxius PNG.
        Detecta els arxius nous i els que s'han eliminat.

    - files_added() -> list
        Retorna una llista (de strings) amb els paths relatius dels arxius
        que s'han afegit des de l'última crida a reload_fs().

    - files_removed() -> list
        Retorna una llista (de strings) amb els paths relatius dels arxius
        que s'han eliminat des de l'última crida a reload_fs().

Notes:
    - Els paths han de ser sempre relatius a ROOT_DIR
    - Només considereu arxius amb extensió .png (case-insensitive)
    - Heu de recórrer tots els subdirectoris recursivament
"""

import os


class ImageFiles:
    """
    Estructures internes:
        _files   : set amb els paths relatius dels arxius presents al disc
                   (darrera lectura). Permet calcular diferències en O(n).
        _added   : llista d'arxius nous des de la lectura anterior
        _removed : llista d'arxius eliminats des de la lectura anterior
    """

    def __init__(self):
        self._files = set()
        self._added = []
        self._removed = []

    def reload_fs(self, path: str) -> None:
        current = set()
        for root, dirs, files in os.walk(path):
            for filename in files:
                if filename.lower().endswith('.png'):
                    full = os.path.join(root, filename)
                    rel = os.path.relpath(full, path).replace(os.sep, '/')
                    current.add(rel)

        self._added = sorted(current - self._files)
        self._removed = sorted(self._files - current)
        self._files = current

    def files_added(self) -> list:
        return list(self._added)

    def files_removed(self) -> list:
        return list(self._removed)

    def __len__(self) -> int:
        return len(self._files)
