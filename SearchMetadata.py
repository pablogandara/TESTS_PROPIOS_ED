# -*- coding: utf-8 -*-
"""
SearchMetadata.py : ** REQUIRED ** El vostre codi de la classe SearchMetadata.
"""

from bisect import bisect_right


class SearchMetadata:
    def __init__(self, image_data):
        self._image_data = image_data
        self._field_index = {}
        self._p_qcache = {}
        self._p_qcache_ver = -1

    def _build_field_index(self, field: str):
        data = self._image_data
        pairs = [(uuid, value) for uuid, value in data.iter_field(field) if isinstance(value, str)]
        version = getattr(data, "_version", None)
        uuids = [u for u, _ in pairs]
        vals = [v for _, v in pairs]
        sep = "\x00"
        big = sep.join(vals)
        ends = []
        pos = -1
        for v in vals:
            pos += len(v) + 1
            ends.append(pos)
        idx = (version, len(data), uuids, vals, big, ends, sep, {})
        self._field_index[field] = idx
        return idx

    def _get_field_index(self, field: str):
        data = self._image_data
        version = getattr(data, "_version", None)
        if version is None:
            return None
        cached = self._field_index.get(field)
        if cached is not None and cached[0] == version and cached[1] == len(data):
            return cached
        return self._build_field_index(field)

    def _search_prompt_fast(self, sub: str):
        data = self._image_data
        if (
            data is None
            or getattr(data, "_p_dirty", True)
            or getattr(data, "_p_loaded_count", -1) != len(data)
        ):
            return None

        ver = data._version
        if self._p_qcache_ver != ver:
            self._p_qcache.clear()
            self._p_qcache_ver = ver

        cached = self._p_qcache.get(sub)
        if cached is not None:
            return list(cached)

        if sub == "":
            res = data.uuids()
            self._p_qcache[sub] = res
            return list(res)

        uuids = data._p_uuids
        vals = data._p_vals
        active = data._p_active
        none_mask = data._p_none_mask
        n_sub = len(sub)
        exact_mask = 0

        if n_sub >= 3:
            tri = data._p_tri
            m = None
            for i in range(0, n_sub - 2, 2):
                bm = tri.get(sub[i:i + 3])
                if not bm:
                    m = 0
                    break
                m = bm if m is None else (m & bm)
                if not m:
                    break
            if m:
                bm = tri.get(sub[-3:])
                m = (m & bm) if bm else 0
            if m:
                m &= active
            if m:
                if n_sub == 3:
                    exact_mask = m
                else:
                    cur = m
                    while cur:
                        lsb = cur & -cur
                        pos = lsb.bit_length() - 1
                        cur ^= lsb
                        if sub in vals[pos]:
                            exact_mask |= lsb
        else:
            for pos in data._p_non_none:
                if ((active >> pos) & 1) and (sub in vals[pos]):
                    exact_mask |= (1 << pos)

        if sub in "None":
            exact_mask |= (none_mask & active)

        res = []
        cur = exact_mask
        while cur:
            lsb = cur & -cur
            res.append(uuids[lsb.bit_length() - 1])
            cur ^= lsb

        self._p_qcache[sub] = res
        return list(res)

    def _search(self, field: str, sub: str) -> list:
        if not isinstance(sub, str) or self._image_data is None:
            return []
        idx = self._get_field_index(field)
        if idx is None:
            return [uuid for uuid, value in self._image_data.iter_field(field)
                    if isinstance(value, str) and sub in value]

        _, _, uuids, vals, big, ends, sep, qcache = idx
        cached_res = qcache.get(sub)
        if cached_res is not None:
            return list(cached_res)

        if sub == "":
            res = list(uuids)
        elif sep in sub:
            res = [u for u, v in zip(uuids, vals) if sub in v]
        else:
            res = []
            find = big.find
            br = bisect_right
            start = 0
            lo = 0
            while True:
                pos = find(sub, start)
                if pos == -1:
                    break
                i = br(ends, pos, lo)
                res.append(uuids[i])
                start = ends[i] + 1
                lo = i + 1
        qcache[sub] = res
        return list(res)

    @staticmethod
    def _as_list(values) -> list:
        try:
            return list(values) if values is not None and not isinstance(values, str) else []
        except TypeError:
            return []

    def prompt(self, sub: str) -> list:
        if not isinstance(sub, str) or self._image_data is None:
            return []
        fast = self._search_prompt_fast(sub)
        if fast is not None:
            return fast
        return self._search("prompt", sub)

    def model(self, sub: str) -> list:
        return self._search("model", sub)

    def seed(self, sub: str) -> list:
        return self._search("seed", sub)

    def cfg_scale(self, sub: str) -> list:
        return self._search("cfg_scale", sub)

    def steps(self, sub: str) -> list:
        return self._search("steps", sub)

    def sampler(self, sub: str) -> list:
        return self._search("sampler", sub)

    def date(self, sub: str) -> list:
        return self._search("created_date", sub)

    def generated(self, sub: str) -> list:
        return self._search("generated", sub)

    def dimensions(self, dim) -> list:
        if self._image_data is None:
            return []
        if isinstance(dim, (tuple, list)) and len(dim) == 2:
            try:
                target = (int(dim[0]), int(dim[1]))
            except (TypeError, ValueError):
                target = None
            match = lambda size: size == target
        elif isinstance(dim, int) and not isinstance(dim, bool):
            match = lambda size: dim in size
        elif isinstance(dim, str):
            match = lambda size: "{}x{}".format(*size).find(dim) != -1
        else:
            match = lambda size: False
        return [uuid for uuid, size in self._image_data.iter_dimensions() if match(size)]

    @staticmethod
    def and_operator(list1: list, list2: list) -> list:
        list1 = SearchMetadata._as_list(list1)
        in_list2 = set(SearchMetadata._as_list(list2))
        seen = set()
        result = []
        for uuid in list1:
            if uuid in in_list2 and uuid not in seen:
                seen.add(uuid)
                result.append(uuid)
        return result

    @staticmethod
    def or_operator(list1: list, list2: list) -> list:
        seen = set()
        result = []
        for uuid in SearchMetadata._as_list(list1) + SearchMetadata._as_list(list2):
            if uuid not in seen:
                seen.add(uuid)
                result.append(uuid)
        return result
