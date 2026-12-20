# -*- coding: utf-8 -*-
"""
ImageData.py : ** REQUIRED ** El vostre codi de la classe ImageData.
"""

import os
import cfg


FIELDS = {
    "prompt":       "Prompt",
    "seed":         "Seed",
    "cfg_scale":    "CFG_Scale",
    "steps":        "Steps",
    "sampler":      "Sampler",
    "model":        "Model",
    "generated":    "Generated",
    "created_date": "Created_Date",
}

_PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'


def _read_png(filename: str):
    metadata = {}
    width = height = -1
    try:
        with open(filename, 'rb') as f:
            if f.read(8) != _PNG_SIGNATURE:
                return None
            while True:
                header = f.read(8)
                if len(header) < 8:
                    break
                length = int.from_bytes(header[:4], 'big')
                ctype = header[4:]

                if ctype == b'IEND':
                    break

                if ctype == b'IHDR' or ctype == b'tEXt' or ctype == b'iTXt':
                    data = f.read(length)
                    if len(data) < length:
                        break
                    f.seek(4, 1)  # CRC

                    if ctype == b'IHDR':
                        width = int.from_bytes(data[0:4], 'big')
                        height = int.from_bytes(data[4:8], 'big')
                    elif ctype == b'tEXt':
                        pos = data.find(b'\x00')
                        if pos >= 0:
                            key = data[:pos].decode('latin-1')
                            metadata[key] = data[pos + 1:].decode('latin-1')
                    else:
                        pos = data.find(b'\x00')
                        if pos >= 0 and len(data) >= pos + 3:
                            key = data[:pos].decode('latin-1')
                            flag = data[pos + 1]
                            rest = data[pos + 3:]
                            p1 = rest.find(b'\x00')
                            p2 = rest.find(b'\x00', p1 + 1) if p1 >= 0 else -1
                            if p2 >= 0 and flag == 0:
                                metadata[key] = rest[p2 + 1:].decode('utf-8', errors='ignore')
                else:
                    f.seek(length + 4, 1)  # dades + CRC
    except FileNotFoundError:
        raise
    except OSError as e:
        print("ERROR llegint {}: {}".format(filename, e))
        return None
    return metadata, width, height


class ImageData:
    def __init__(self):
        self._images = {}
        self._version = 0
        self._p_uuids = []
        self._p_vals = []
        self._p_uni = {}
        self._p_bi = {}
        self._p_tri = {}
        self._p_non_none = []
        self._p_active = 0
        self._p_none_mask = 0
        self._p_loaded_count = 0
        self._p_dirty = False

    @staticmethod
    def _empty_record(file: str) -> dict:
        record = {field: "None" for field in FIELDS}
        record["file"] = file
        record["path"] = None
        record["width"] = -1
        record["height"] = -1
        record["loaded"] = False
        return record

    def _index_prompt_record(self, pos: int, prompt: str) -> None:
        bit = 1 << pos
        self._p_active |= bit
        if prompt == "None":
            self._p_none_mask |= bit
            return
        self._p_vals[pos] = prompt
        self._p_non_none.append(pos)
        uni = self._p_uni
        for ch in set(prompt):
            prev = uni.get(ch)
            uni[ch] = bit if prev is None else (prev | bit)
        n = len(prompt)
        if n >= 2:
            bi = self._p_bi
            for i in range(n - 1):
                g = prompt[i:i + 2]
                prev = bi.get(g)
                bi[g] = bit if prev is None else (prev | bit)
        if n >= 3:
            tri = self._p_tri
            for i in range(n - 2):
                g = prompt[i:i + 3]
                prev = tri.get(g)
                tri[g] = bit if prev is None else (prev | bit)

    def add_image(self, uuid: str, file: str) -> None:
        if not uuid or not isinstance(uuid, str) or not file or not isinstance(file, str):
            return
        if uuid in self._images:
            return
        record = self._empty_record(file)
        record["path"] = self._find_path(file)
        pos = len(self._p_uuids)
        self._p_uuids.append(uuid)
        self._p_vals.append(None)
        record["pos"] = pos
        self._images[uuid] = record
        self._version += 1

    def remove_image(self, uuid: str) -> None:
        record = self._images.pop(uuid, None)
        if record is not None:
            self._version += 1
            self._p_active &= ~(1 << record["pos"])
            if record["loaded"]:
                self._p_loaded_count -= 1

    @staticmethod
    def _candidate_paths(file: str):
        root = cfg.get_root()
        parts = [p for p in file.replace('\\', '/').split('/') if p not in ('', '.', '..')]
        if parts:
            yield os.path.join(root, *parts)
        yield os.path.join(root, file)
        yield file
        for i in range(1, len(parts)):
            yield os.path.join(root, *parts[i:])

    @classmethod
    def _find_path(cls, file: str):
        for candidate in cls._candidate_paths(file):
            if os.path.isfile(candidate):
                return candidate
        return None

    @classmethod
    def _resolve_path(cls, file: str) -> str:
        path = cls._find_path(file)
        return path if path is not None else os.path.join(cfg.get_root(), file)

    def load_metadata(self, uuid: str) -> None:
        record = self._images.get(uuid)
        if record is None:
            return
        was_loaded = record["loaded"]
        old_prompt = record["prompt"]
        pos = record["pos"]
        fresh = self._empty_record(record["file"])
        fresh["pos"] = pos
        candidates = self._candidate_paths(record["file"])
        if record["path"] is not None:
            candidates = [record["path"]] + list(candidates)
        result = None
        for candidate in candidates:
            try:
                result = _read_png(candidate)
            except FileNotFoundError:
                continue
            fresh["path"] = candidate
            break
        if fresh["path"] is None:
            print("ERROR: Arxiu {} no trobat".format(record["file"]))
            fresh["loaded"] = True
            record.update(fresh)
            if was_loaded:
                if old_prompt != "None":
                    self._p_dirty = True
            else:
                self._p_loaded_count += 1
                self._index_prompt_record(pos, "None")
            self._version += 1
            raise FileNotFoundError(record["file"])
        if result is not None:
            metadata, fresh["width"], fresh["height"] = result
            for field, key in FIELDS.items():
                value = metadata.get(key)
                if value:
                    fresh[field] = value
        fresh["loaded"] = True
        record.update(fresh)
        if was_loaded:
            if old_prompt != fresh["prompt"]:
                self._p_dirty = True
        else:
            self._p_loaded_count += 1
            self._index_prompt_record(pos, fresh["prompt"])
        self._version += 1

    def _record(self, uuid: str):
        record = self._images.get(uuid)
        if record is not None and not record["loaded"]:
            try:
                self.load_metadata(uuid)
            except FileNotFoundError:
                pass
        return record

    def _loaded(self, uuid: str):
        record = self._images.get(uuid)
        return record if record is not None and record["loaded"] else None

    def _get(self, uuid: str, field: str) -> str:
        record = self._loaded(uuid)
        return record[field] if record is not None else None

    def get_prompt(self, uuid: str) -> str:
        return self._get(uuid, "prompt")

    def get_model(self, uuid: str) -> str:
        return self._get(uuid, "model")

    def get_seed(self, uuid: str) -> str:
        return self._get(uuid, "seed")

    def get_cfg_scale(self, uuid: str) -> str:
        return self._get(uuid, "cfg_scale")

    def get_steps(self, uuid: str) -> str:
        return self._get(uuid, "steps")

    def get_sampler(self, uuid: str) -> str:
        return self._get(uuid, "sampler")

    def get_generated(self, uuid: str) -> str:
        return self._get(uuid, "generated")

    def get_created_date(self, uuid: str) -> str:
        return self._get(uuid, "created_date")

    def get_dimensions(self, uuid: str) -> tuple:
        record = self._loaded(uuid)
        return None if record is None else (record["width"], record["height"])

    def get_filename(self, uuid: str) -> str:
        record = self._images.get(uuid)
        return record["file"] if record is not None else None

    def get_file(self, uuid: str) -> str:
        return self.get_filename(uuid)

    def get_full_path(self, uuid: str) -> str:
        record = self._images.get(uuid)
        if record is None:
            return None
        if record["path"] is not None:
            return record["path"]
        return self._resolve_path(record["file"])

    def iter_field(self, field: str):
        for uuid in list(self._images):
            yield uuid, self._record(uuid)[field]

    def iter_dimensions(self):
        for uuid in list(self._images):
            record = self._record(uuid)
            yield uuid, (record["width"], record["height"])

    def uuids(self) -> list:
        return list(self._images)

    def __len__(self) -> int:
        return len(self._images)

    def __contains__(self, uuid) -> bool:
        return uuid in self._images
