# -*- coding: utf-8 -*-
"""
ImageID.py : ** REQUIRED ** El vostre codi de la classe ImageID.

Aquesta classe s'encarrega de generar i gestionar identificadors únics (UUID)
per a cada imatge de la col·lecció.

Funcionalitat:
    - Generar un UUID únic a partir del path canònic d'un arxiu
    - Mantenir un registre dels UUID generats per evitar col·lisions
    - Permetre consultar i eliminar UUID

Mètodes a implementar:
    - generate_uuid(file: str) -> str
        Genera un UUID únic per a l'arxiu especificat.
        Ha de comprovar que el UUID no estigui ja en ús.
        Si hi ha col·lisió (cas extremadament improbable), retorna None i
        mostra un missatge d'error.

    - get_uuid(file: str) -> str
        Retorna el UUID associat a l'arxiu, si ja ha estat generat.
        Si no existeix, retorna None.

    - remove_uuid(uuid: str) -> None
        Elimina el UUID del registre d'identificadors actius.
        Després d'eliminar-lo, aquest UUID es podrà tornar a utilitzar.

Notes:
    - Els UUID han de seguir el format estàndard (128 bits)
    - Podeu utilitzar la funció cfg.get_uuid() com a base
    - Els UUID s'emmagatzemen com a strings
    - Un UUID només es pot generar una vegada (fins que s'elimini)
"""

import cfg


class ImageID:
    """
    Estructures internes (taules hash, accés O(1)):
        _file_to_uuid : dict  path relatiu -> UUID
        _uuid_to_file : dict  UUID -> path relatiu (UUIDs actius)
    """

    def __init__(self):
        self._file_to_uuid = {}
        self._uuid_to_file = {}

    @staticmethod
    def _key(file: str) -> str:
        """Clau de _file_to_uuid: el path sense "..", "." ni separadors buits,
        perquè "../x.png", "./x.png" i "x.png" trobin el mateix UUID."""
        parts = [p for p in file.replace('\\', '/').split('/') if p not in ('', '.', '..')]
        return '/'.join(parts)

    def generate_uuid(self, file: str) -> str:
        uuid = str(cfg.get_uuid(file))
        if uuid in self._uuid_to_file:
            print("WARNING: UUID %s ja utilitzat; l'arxiu %s no s'utilitzarà." % (uuid, file))
            return None
        self._uuid_to_file[uuid] = file
        self._file_to_uuid[self._key(file)] = uuid
        return uuid

    def get_uuid(self, file: str) -> str:
        return self._file_to_uuid.get(self._key(file))

    def remove_uuid(self, uuid: str) -> None:
        file = self._uuid_to_file.pop(uuid, None)
        if file is not None and self._file_to_uuid.get(self._key(file)) == uuid:
            del self._file_to_uuid[self._key(file)]

    def get_file(self, uuid: str) -> str:
        return self._uuid_to_file.get(uuid)

    def __len__(self) -> int:
        return len(self._uuid_to_file)
