"""
RecommenderSystem.py - Sistema de recomanació d'imatges (Fase 2 i Fase 3)
"""

import heapq
import json
import math
import random
import re
from operator import mul

from Gallery import Gallery


SHARED = {}
_WORD_RE = re.compile(r"\b[a-z]+\b")


def dot(a, b):
    return sum(map(mul, a, b))


def count_words(text, stop_words):
    counts = {}
    for word in _WORD_RE.findall(text.lower()):
        if word not in stop_words:
            counts[word] = counts.get(word, 0) + 1
    return counts


def exif_prompt(filename):
    try:
        with open(filename, "rb") as f:
            if f.read(8) != b"\x89PNG\r\n\x1a\n":
                return ""
            while True:
                header = f.read(8)
                if len(header) < 8:
                    break
                length = int.from_bytes(header[:4], "big")
                ctype = header[4:8]
                if ctype == b"IEND":
                    break
                if ctype in (b"eXIf", b"exif"):
                    tiff = f.read(length)
                    if len(tiff) < length:
                        return ""
                    if tiff.startswith(b"Exif\x00\x00"):
                        tiff = tiff[6:]
                    order = "big" if tiff[:2] == b"MM" else "little"
                    try:
                        ifd = int.from_bytes(tiff[4:8], order)
                        count = int.from_bytes(tiff[ifd:ifd + 2], order)
                        for i in range(count):
                            entry = tiff[ifd + 2 + 12 * i:ifd + 14 + 12 * i]
                            if int.from_bytes(entry[0:2], order) == 0x010E:
                                size = int.from_bytes(entry[4:8], order)
                                if size <= 4:
                                    raw = entry[8:8 + size]
                                else:
                                    start = int.from_bytes(entry[8:12], order)
                                    raw = tiff[start:start + size]
                                return raw.split(b"\x00")[0].decode("utf-8", errors="ignore").strip()
                    except (ValueError, IndexError):
                        return ""
                    f.seek(4, 1)
                else:
                    f.seek(length + 4, 1)
    except (OSError, TypeError):
        return ""
    return ""


class RecommenderSystem:
    D_PROJ = 96
    MIN_POOL = 100
    QUERY_NPROBE = 20
    NUM_CELLS = 256

    IMAGE_K = 30
    IMAGE_NPROBE = 20
    IMAGE_POOL = 150
    IMAGE_REFINE_ROUNDS = 1

    GRAPH_K = 30
    GRAPH_NPROBE = 36
    GRAPH_POOL = 280
    REFINE_ROUNDS = 2

    TEXT_D_PROJ = 56
    TEXT_NUM_CELLS = 160
    TEXT_K = 20
    TEXT_NPROBE = 20
    TEXT_POOL = 160
    TEXT_REFINE_ROUNDS = 2

    SPACE_WEIGHTS = {
        "text":     0.55,
        "hybrid":   0.25,
        "prompted": 0.15,
        "all":      0.05,
    }

    # (espai, k, mode, dirigit?, pes relatiu dins l'espai)
    HYPOTHESES = (
        # text (text_embedding sobre imatges amb prompt)
        ("text",     5,  "hop",  False, 0.016),
        ("text",     5,  "cos",  False, 0.016),
        ("text",     6,  "hop",  False, 0.016),
        ("text",     7,  "hop",  False, 0.018),
        ("text",     7,  "cos",  False, 0.018),
        ("text",     8,  "hop",  False, 0.022),
        ("text",     8,  "cos",  False, 0.022),
        ("text",     8,  "euc",  False, 0.018),
        ("text",     10, "hop",  False, 0.034),
        ("text",     10, "cos",  False, 0.034),
        ("text",     10, "euc",  False, 0.026),
        ("text",     10, "cos2", False, 0.020),
        ("text",     12, "hop",  False, 0.026),
        ("text",     12, "cos",  False, 0.026),
        ("text",     15, "hop",  False, 0.030),
        ("text",     15, "cos",  False, 0.028),
        ("text",     15, "euc",  False, 0.022),
        ("text",     15, "cos2", False, 0.018),
        ("text",     20, "hop",  False, 0.024),
        ("text",     20, "cos",  False, 0.022),
        ("text",     8,  "hop",  True,  0.016),
        ("text",     8,  "cos",  True,  0.016),
        ("text",     10, "hop",  True,  0.030),
        ("text",     10, "cos",  True,  0.030),
        ("text",     10, "euc",  True,  0.024),
        ("text",     10, "cos2", True,  0.018),
        ("text",     12, "hop",  True,  0.022),
        ("text",     12, "cos",  True,  0.022),
        ("text",     15, "hop",  True,  0.026),
        ("text",     15, "cos",  True,  0.024),
        ("text",     15, "euc",  True,  0.020),
        ("text",     20, "hop",  True,  0.020),
        ("text",     20, "cos",  True,  0.018),
        # hybrid (imatge + text normalitzats)
        ("hybrid",   6,  "hop",  False, 0.018),
        ("hybrid",   8,  "hop",  False, 0.022),
        ("hybrid",   8,  "cos",  False, 0.022),
        ("hybrid",   10, "hop",  False, 0.032),
        ("hybrid",   10, "cos",  False, 0.032),
        ("hybrid",   10, "euc",  False, 0.024),
        ("hybrid",   12, "cos",  False, 0.022),
        ("hybrid",   15, "hop",  False, 0.026),
        ("hybrid",   15, "cos",  False, 0.026),
        ("hybrid",   20, "hop",  False, 0.018),
        ("hybrid",   10, "hop",  True,  0.026),
        ("hybrid",   10, "cos",  True,  0.028),
        ("hybrid",   10, "euc",  True,  0.022),
        ("hybrid",   15, "hop",  True,  0.022),
        ("hybrid",   15, "cos",  True,  0.024),
        ("hybrid",   20, "cos",  True,  0.016),
        # prompted (image_embedding sobre imatges amb prompt): no dirigits + cos2 + dirigits base
        ("prompted", 8,  "hop",  False, 0.018),
        ("prompted", 8,  "cos",  False, 0.018),
        ("prompted", 10, "hop",  False, 0.028),
        ("prompted", 10, "cos",  False, 0.028),
        ("prompted", 10, "euc",  False, 0.022),
        ("prompted", 10, "cos2", False, 0.020),
        ("prompted", 12, "hop",  False, 0.022),
        ("prompted", 15, "hop",  False, 0.024),
        ("prompted", 15, "cos",  False, 0.020),
        ("prompted", 20, "hop",  False, 0.018),
        ("prompted", 10, "hop",  True,  0.020),
        ("prompted", 10, "cos",  True,  0.020),
        ("prompted", 10, "cos2", True,  0.020),
        ("prompted", 15, "hop",  True,  0.020),
        ("prompted", 15, "cos2", True,  0.018),
        # all (image_embedding sobre totes les imatges)
        ("all",      10, "hop",  True,  0.026),
        ("all",      10, "cos",  True,  0.024),
        ("all",      10, "hop",  False, 0.026),
        ("all",      10, "cos",  False, 0.022),
        ("all",      15, "hop",  True,  0.022),
    )

    TIE_SAMPLES = 5
    MAX_EXTRA = 24
    ILS_RESTARTS = 2
    STOP_WORDS = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'by',
        'with', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had',
        'do', 'does', 'did', 'will', 'would', 'should', 'could', 'may', 'might', 'must',
        'can', 'that', 'this', 'it', 'as', 'from', 'up', 'about', 'out', 'if', 'so',
        'than', 'no', 'not', 'only', 'own', 'such', 'too', 'very', 'just',
    }

    def __init__(self, vectors_path: str, image_data=None, image_id=None):
        self.vectors_path = vectors_path
        self.image_data = image_data
        self.image_id = image_id

        self.names = []
        self.index = {}
        self.spaces = {}
        self.uuids = None
        self.uuid_pos = {}
        self.prompt_cache = {}
        self.wc_cache = {}
        self.edge_cache = {}
        self.ready = False
        self.vectors = {}
        self._prepare()

    def _init_scratch(self):
        n = len(self.names)
        self._bfs_seen = [0] * n
        self._bfs_level = [0] * n
        self._bfs_ways = [0] * n
        self._bfs_parents = [[] for _ in range(n)]
        self._bfs_stamp = 0
        self._dijk_seen = [0] * n
        self._dijk_best = [0.0] * n
        self._dijk_parent = [-1] * n
        self._dijk_stamp = 0

    def _space_obj(self, space_name):
        if space_name == "all":
            return self.spaces.get("image")
        return self.spaces.get(space_name)

    def _active_hypotheses(self):
        group_sums = {}
        present_specs = []
        for spec in self.HYPOTHESES:
            sp_name, k, mode, directed, w = spec
            sp = self._space_obj(sp_name)
            if sp and sp["present"]:
                present_specs.append(spec)
                group_sums[sp_name] = group_sums.get(sp_name, 0.0) + w
        if not present_specs:
            return []
        total_group = sum(self.SPACE_WEIGHTS.get(sn, 0.0) for sn in group_sums)
        if total_group <= 0.0:
            total_group = float(len(group_sums))
        result = []
        for sp_name, k, mode, directed, w in present_specs:
            gw = self.SPACE_WEIGHTS.get(sp_name, 1.0) / total_group
            result.append((sp_name, k, mode, directed, gw * (w / group_sums[sp_name])))
        return result

    def _prepare(self):
        if self.vectors_path in SHARED:
            saved = SHARED[self.vectors_path]
            self.names = saved["names"]
            self.index = saved["index"]
            self.spaces = saved["spaces"]
            self.edge_cache = saved["edges"]
            self.ready = True
            self._init_scratch()
            return
        self.preprocess()
        raw_cache = {}
        for sp_name, k, mode, directed, _ in self._active_hypotheses():
            self._out_edges(sp_name, k, directed, mode, raw_cache)
        if self.spaces.get("prompted") and self.spaces["prompted"]["present"]:
            self._out_edges("prompted", self.GRAPH_K, False, "hop", raw_cache)
        elif self.spaces.get("image") and self.spaces["image"]["present"]:
            self._out_edges("all", self.IMAGE_K, False, "hop", raw_cache)
        raw_cache.clear()
        SHARED[self.vectors_path] = {
            "names": self.names,
            "index": self.index,
            "spaces": self.spaces,
            "edges": self.edge_cache,
        }
        self._init_scratch()

    def preprocess(self):
        if self.ready:
            return
        with open(self.vectors_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if "vectors" in data:
            data = data["vectors"]
        self.vectors = data

        self.names = []
        self.index = {}
        image_unit = []
        text_unit = []
        hybrid_unit = []
        has_text = []
        sqrt = math.sqrt
        for key in data:
            record = data[key]
            vec = record.get("image_embedding")
            if not vec:
                continue
            norm = sqrt(sum(map(mul, vec, vec)))
            if norm == 0:
                continue
            inv_norm = 1.0 / norm
            u_img = [x * inv_norm for x in vec]
            name = key[:-4] if key.lower().endswith(".png") else key
            pos = len(self.names)
            self.index[key] = pos
            self.index[name] = pos
            self.names.append(name)
            image_unit.append(u_img)

            tvec = record.get("text_embedding")
            u_txt = None
            if tvec:
                tn = sqrt(sum(map(mul, tvec, tvec)))
                if tn > 0:
                    u_txt = [x / tn for x in tvec]
            has_text.append(u_txt is not None)
            text_unit.append(u_txt)
            if u_txt is not None and len(u_txt) == len(u_img):
                comb = [0.5 * a + 0.5 * b for a, b in zip(u_img, u_txt)]
                cn = sqrt(sum(map(mul, comb, comb)))
                hybrid_unit.append([x / cn for x in comb] if cn > 0 else None)
            else:
                hybrid_unit.append(None)

        self.vectors = {}
        self.spaces = {}
        if image_unit:
            img_space = self._build_space(image_unit, 12345, 54321, self.D_PROJ, self.NUM_CELLS, 4)
            img_space["present_set"] = set(img_space["present"])
            self.spaces["image"] = img_space

            if not any(has_text):
                has_text = [True] * len(has_text)
            p_space = self._subspace(img_space, has_text)
            p_space["present_set"] = set(p_space["present"])
            self.spaces["prompted"] = p_space
            self._build_graphs()

            if any(u is not None for u in text_unit):
                t_space = self._build_space(text_unit, 23456, 65432, self.TEXT_D_PROJ, self.TEXT_NUM_CELLS, 3)
                t_space["present_set"] = set(t_space["present"])
                self._build_knn_space(t_space, self.TEXT_K, self.TEXT_NPROBE, self.TEXT_POOL, self.TEXT_REFINE_ROUNDS)
                t_space["unit"] = None
                t_space["small"] = None
                t_space["centers"] = None
                t_space["cells"] = None
                self.spaces["text"] = t_space

            h_present = [i for i, u in enumerate(hybrid_unit) if u is not None]
            if h_present:
                h_set = set(h_present)
                h_space = {
                    "unit": hybrid_unit,
                    "present": h_present,
                    "present_set": h_set,
                    "neighbors": {},
                    "sims": {},
                }
                self._build_hybrid_graph(h_space, hybrid_unit)
                h_space["unit"] = None
                self.spaces["hybrid"] = h_space

            del text_unit
            del hybrid_unit

        self.ready = True
        self._init_scratch()

    @staticmethod
    def _subspace(space, keep):
        return {
            "unit": space["unit"],
            "small": space["small"],
            "present": [p for p in space["present"] if keep[p]],
            "centers": space["centers"],
            "half": space["half"],
            "cells": [[p for p in cell if keep[p]] for cell in space["cells"]],
            "neighbors": {},
            "sims": {},
        }

    def _build_space(self, unit, seed_dirs, seed_cells, d_proj, num_cells, k_iters):
        present = [pos for pos in range(len(unit)) if unit[pos] is not None]
        space = {
            "unit": unit,
            "small": [None] * len(unit),
            "present": present,
            "centers": [],
            "half": [],
            "cells": [],
            "neighbors": {},
            "sims": {},
        }
        if not present:
            return space
        dim = len(unit[present[0]])
        inv_n = 1.0 / len(present)
        mean = [sum(column) * inv_n for column in zip(*[unit[p] for p in present])]
        rng = random.Random(seed_dirs)
        directions = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(d_proj)]
        mean_small = [sum(map(mul, mean, d)) for d in directions]
        small = space["small"]
        for pos in present:
            vec = unit[pos]
            small[pos] = [sum(map(mul, vec, d)) - m for d, m in zip(directions, mean_small)]
        self._make_cells(space, seed_cells, num_cells, k_iters)
        return space

    @staticmethod
    def _make_cells(space, seed, num_cells, k_iters):
        small = space["small"]
        present = space["present"]
        rng = random.Random(seed)
        centers = [list(small[p]) for p in rng.sample(present, min(num_cells, len(present)))]
        num_c = len(centers)
        cells = []
        for _ in range(k_iters):
            half = [sum(map(mul, c, c)) * 0.5 for c in centers]
            cells = [[] for _ in range(num_c)]
            for pos in present:
                vec = small[pos]
                best = 0
                best_score = sum(map(mul, vec, centers[0])) - half[0]
                for c in range(1, num_c):
                    score = sum(map(mul, vec, centers[c])) - half[c]
                    if score > best_score:
                        best = c
                        best_score = score
                cells[best].append(pos)
            for c in range(num_c):
                members_idx = cells[c]
                if members_idx:
                    inv_m = 1.0 / len(members_idx)
                    centers[c] = [sum(col) * inv_m for col in zip(*(small[pos] for pos in members_idx))]
        space["centers"] = centers
        space["cells"] = cells
        space["half"] = [sum(map(mul, c, c)) * 0.5 for c in centers]

    def set_search_context(self, searcher, image_data):
        if image_data is not None:
            self.image_data = image_data

    @staticmethod
    def cosine_similarity(vec_a, vec_b):
        dot_ab = sum(map(mul, vec_a, vec_b))
        norm_a = sum(map(mul, vec_a, vec_a)) ** 0.5
        norm_b = sum(map(mul, vec_b, vec_b)) ** 0.5
        return dot_ab / (norm_a * norm_b) if norm_a and norm_b else 0.0

    def _load_uuids(self):
        self.uuids = [None] * len(self.names)
        self.uuid_pos = {}
        if self.image_data is not None:
            for uuid in self.image_data.uuids():
                file = self.image_data.get_file(uuid)
                if not file:
                    continue
                name = file.replace("\\", "/").split("/")[-1]
                if name.lower().endswith(".png"):
                    name = name[:-4]
                pos = self.index.get(name)
                if pos is not None:
                    self.uuids[pos] = uuid
                    self.uuid_pos[uuid] = pos
        if self.image_id is not None:
            for pos in range(len(self.names)):
                if self.uuids[pos] is None:
                    uuid = self.image_id.get_uuid(self.names[pos] + ".png")
                    if uuid:
                        self.uuids[pos] = uuid
                        self.uuid_pos[uuid] = pos

    def _find(self, ident):
        if not self.ready:
            self.preprocess()
        pos = self.index.get(ident)
        if pos is not None:
            return pos, False
        if self.uuids is None:
            self._load_uuids()
        pos = self.uuid_pos.get(ident)
        if pos is not None:
            return pos, True
        return None, False

    def _nearest(self, space, pos, k, nprobe, pool):
        mine_small = space["small"][pos]
        centers = space["centers"]
        half = space["half"]
        nlargest = heapq.nlargest
        top_cells = nlargest(
            nprobe,
            ((sum(map(mul, mine_small, centers[c])) - half[c], c) for c in range(len(centers))),
        )
        small = space["small"]
        cells = space["cells"]
        approx = nlargest(
            pool + 1,
            ((sum(map(mul, mine_small, small[other])), other)
             for _, c in top_cells
             for other in cells[c]),
        )
        unit = space["unit"]
        mine_unit = unit[pos]
        exact = [
            (sum(map(mul, mine_unit, unit[other])), other)
            for _, other in approx
            if other != pos
        ]
        return nlargest(k, exact)

    def _refine_space(self, space, k, hop_cap, rounds):
        unit = space["unit"]
        present = space["present"]
        nlargest = heapq.nlargest
        for _ in range(rounds):
            neighbors = space["neighbors"]
            reverse = {p: [] for p in present}
            for pos in present:
                for other in neighbors[pos]:
                    rev = reverse.get(other)
                    if rev is not None:
                        rev.append(pos)
            new_neighbors = {}
            new_sims = {}
            for pos in present:
                cands = set(neighbors[pos])
                cands.update(reverse[pos])
                for other in neighbors[pos][:hop_cap]:
                    cands.update(neighbors[other])
                cands.discard(pos)
                mine = unit[pos]
                if len(cands) > k:
                    scored = nlargest(k, ((sum(map(mul, mine, unit[c])), c) for c in cands))
                else:
                    scored = [(sum(map(mul, mine, unit[c])), c) for c in cands]
                    scored.sort(reverse=True)
                new_neighbors[pos] = [c for _, c in scored]
                new_sims[pos] = [s for s, _ in scored]
            space["neighbors"] = new_neighbors
            space["sims"] = new_sims

    def _build_knn_space(self, space, k, nprobe, pool, rounds):
        for pos in space["present"]:
            best = self._nearest(space, pos, k, nprobe, pool)
            space["neighbors"][pos] = [other for _, other in best]
            space["sims"][pos] = [score for score, _ in best]
        if rounds > 0:
            self._refine_space(space, k, min(8, k), rounds)

    def _build_graphs(self):
        img = self.spaces["image"]
        for pos in img["present"]:
            best = self._nearest(img, pos, self.IMAGE_K, self.IMAGE_NPROBE, self.IMAGE_POOL)
            img["neighbors"][pos] = [other for _, other in best]
            img["sims"][pos] = [score for score, _ in best]
        self._refine_space(img, self.IMAGE_K, 10, self.IMAGE_REFINE_ROUNDS)

        prompted = self.spaces["prompted"]
        prompted_set = prompted["present_set"]
        img_neighbors = img["neighbors"]
        unit = prompted["unit"]
        nlargest = heapq.nlargest
        for pos in prompted["present"]:
            cands = {c for c in img_neighbors[pos] if c in prompted_set}
            for other in img_neighbors[pos][:12]:
                for c in img_neighbors[other]:
                    if c in prompted_set:
                        cands.add(c)
            cands.discard(pos)
            if len(cands) < 60:
                best = self._nearest(prompted, pos, self.GRAPH_K, self.GRAPH_NPROBE, self.GRAPH_POOL)
                cands.update(other for _, other in best)
                cands.discard(pos)
            mine = unit[pos]
            if len(cands) > self.GRAPH_K:
                scored = nlargest(self.GRAPH_K, ((sum(map(mul, mine, unit[c])), c) for c in cands))
            else:
                scored = [(sum(map(mul, mine, unit[c])), c) for c in cands]
                scored.sort(reverse=True)
            prompted["neighbors"][pos] = [c for _, c in scored]
            prompted["sims"][pos] = [s for s, _ in scored]
        self._refine_space(prompted, self.GRAPH_K, 10, self.REFINE_ROUNDS)

    def _build_hybrid_graph(self, h_space, hybrid_unit):
        h_set = h_space["present_set"]
        p_nbrs = self.spaces["prompted"]["neighbors"]
        t_nbrs = self.spaces.get("text", {}).get("neighbors", {})
        k = self.TEXT_K
        nlargest = heapq.nlargest
        for pos in h_space["present"]:
            cands = {c for c in p_nbrs.get(pos, ()) if c in h_set}
            cands.update(c for c in t_nbrs.get(pos, ()) if c in h_set)
            if len(cands) < 2 * k:
                for other in p_nbrs.get(pos, ())[:10]:
                    for c in p_nbrs.get(other, ()):
                        if c in h_set:
                            cands.add(c)
            cands.discard(pos)
            if len(cands) < k:
                for c in h_space["present"]:
                    if c != pos:
                        cands.add(c)
            mine = hybrid_unit[pos]
            if len(cands) > k:
                scored = nlargest(k, ((sum(map(mul, mine, hybrid_unit[c])), c) for c in cands))
            else:
                scored = [(sum(map(mul, mine, hybrid_unit[c])), c) for c in cands]
                scored.sort(reverse=True)
            h_space["neighbors"][pos] = [c for _, c in scored]
            h_space["sims"][pos] = [s for s, _ in scored]
        self._refine_space(h_space, k, 8, 1)

    def find_similar_images(self, query_uuid: str, k: int = 10) -> Gallery:
        gallery = Gallery()
        gallery.images = []
        pos, is_uuid = self._find(query_uuid)
        if pos is None or k <= 0:
            return gallery

        space = self.spaces["image"]
        precomp = space["neighbors"].get(pos)
        if precomp is not None and k <= len(precomp):
            top = precomp[:k]
            if is_uuid:
                uuids = self.uuids
                names = self.names
                gallery.images = [uuids[other] if uuids[other] else names[other] for other in top]
            else:
                names = self.names
                gallery.images = [names[other] for other in top]
            return gallery

        pool = max(self.MIN_POOL, 12 * k)
        best = self._nearest(space, pos, k, self.QUERY_NPROBE, pool)
        if is_uuid:
            uuids = self.uuids
            names = self.names
            gallery.images = [uuids[other] if uuids[other] else names[other] for _, other in best]
        else:
            names = self.names
            gallery.images = [names[other] for _, other in best]
        return gallery

    def _prompt(self, pos):
        if pos in self.prompt_cache:
            return self.prompt_cache[pos]
        result = ""
        if self.image_data is not None:
            if self.uuids is None:
                self._load_uuids()
            for ident in (self.uuids[pos], self.names[pos]):
                if ident:
                    try:
                        prompt = self.image_data.get_prompt(ident)
                        if prompt is None:
                            self.image_data.load_metadata(ident)
                            prompt = self.image_data.get_prompt(ident)
                    except Exception:
                        prompt = None
                    if prompt and prompt != "None":
                        result = prompt
                        break
            if not result and self.uuids[pos]:
                try:
                    result = exif_prompt(self.image_data.get_full_path(self.uuids[pos]))
                except Exception:
                    result = ""
        self.prompt_cache[pos] = result
        return result

    def _word_counts(self, pos):
        wc = self.wc_cache.get(pos)
        if wc is None:
            prompt = self._prompt(pos)
            wc = count_words(prompt, self.STOP_WORDS) if prompt else {}
            self.wc_cache[pos] = wc
        return wc

    def _out_edges(self, space_name, k, directed, mode="hop", raw_cache=None):
        cache = self.edge_cache
        key = (space_name, k, directed, mode)
        cached = cache.get(key)
        if cached is not None:
            return cached

        base_key = (space_name, k, directed)
        raw = raw_cache.get(base_key) if raw_cache is not None else None
        if raw is None:
            space = self._space_obj(space_name)
            n = len(self.names)
            edge_dicts = [{} for _ in range(n)]
            for pos in space["present"]:
                neighbors = space["neighbors"][pos][:k]
                sims = space["sims"][pos][:k]
                d_pos = edge_dicts[pos]
                for other, sim in zip(neighbors, sims):
                    d_pos[other] = sim
                    if not directed and pos not in edge_dicts[other]:
                        edge_dicts[other][pos] = sim
            raw = [list(e.items()) for e in edge_dicts]
            if raw_cache is not None:
                raw_cache[base_key] = raw

        if mode == "hop":
            built = [[other for other, _ in adj] for adj in raw]
        elif mode == "euc":
            sqrt = math.sqrt
            built = [[(other, sqrt(max(1e-9, 2.0 - 2.0 * sim))) for other, sim in adj] for adj in raw]
        elif mode == "cos2":
            built = [[(other, max(1e-6, 1.0 - sim) ** 2) for other, sim in adj] for adj in raw]
        else:
            built = [[(other, max(1e-6, 1.0 - sim)) for other, sim in adj] for adj in raw]
        cache[key] = built
        return built

    def _hop_paths_in(self, edges, start, goal, samples, salt):
        if start is None or goal is None:
            return []
        if start == goal:
            return [(start,)]

        seen = self._bfs_seen
        level_of = self._bfs_level
        ways = self._bfs_ways
        parents = self._bfs_parents
        stamp = self._bfs_stamp + 1
        self._bfs_stamp = stamp

        seen[start] = stamp
        level_of[start] = 0
        ways[start] = 1
        parents[start] = []
        level = [start]
        depth = 0
        found = False
        while level and not found:
            depth += 1
            following = []
            for node in level:
                wn = ways[node]
                for other in edges[node]:
                    if seen[other] != stamp:
                        seen[other] = stamp
                        level_of[other] = depth
                        ways[other] = wn
                        parents[other] = [node]
                        following.append(other)
                        if other == goal:
                            found = True
                    elif level_of[other] == depth:
                        ways[other] += wn
                        parents[other].append(node)
            level = following
        if not found:
            return []

        rng = random.Random(1000 * salt + start)
        randrange = rng.randrange
        paths = []
        seen_paths = set()
        for i in range(samples):
            path = [goal]
            node = goal
            while node != start:
                options = parents[node]
                if i == 0 or len(options) == 1:
                    node = options[0]
                else:
                    r = randrange(ways[node])
                    picked = options[-1]
                    for u in options:
                        wu = ways[u]
                        if r < wu:
                            picked = u
                            break
                        r -= wu
                    node = picked
                path.append(node)
            path.reverse()
            tp = tuple(path)
            if tp not in seen_paths:
                seen_paths.add(tp)
                paths.append(tp)
        return paths

    def _weighted_in(self, edges, start, goal):
        if start is None or goal is None:
            return None
        if start == goal:
            return (start,)

        seen = self._dijk_seen
        best = self._dijk_best
        parent = self._dijk_parent
        stamp = self._dijk_stamp + 1
        self._dijk_stamp = stamp

        seen[start] = stamp
        best[start] = 0.0
        parent[start] = -1
        heap = [(0.0, start)]
        heappop = heapq.heappop
        heappush = heapq.heappush
        while heap:
            distance, node = heappop(heap)
            if distance > best[node]:
                continue
            if node == goal:
                break
            for other, w in edges[node]:
                new_d = distance + w
                if seen[other] != stamp or new_d < best[other]:
                    seen[other] = stamp
                    best[other] = new_d
                    parent[other] = node
                    heappush(heap, (new_d, other))
        if seen[goal] != stamp:
            return None

        path = []
        node = goal
        while node != -1:
            path.append(node)
            node = parent[node]
        path.reverse()
        return tuple(path)

    def _anchor_in(self, space_name, pos):
        if space_name == "all":
            return pos
        space = self._space_obj(space_name)
        if not space or not space["present"]:
            return None
        present_set = space["present_set"]
        if pos in present_set and space["neighbors"].get(pos):
            return pos
        img = self.spaces["image"]
        for cand in img["neighbors"].get(pos, ()):
            if cand in present_set and space["neighbors"].get(cand):
                return cand
        u = img["unit"][pos]
        img_u = img["unit"]
        best_pos = None
        best_sim = -2.0
        for cand in space["present"]:
            sim = sum(map(mul, u, img_u[cand]))
            if sim > best_sim:
                best_sim = sim
                best_pos = cand
        return best_pos

    def _hypotheses(self, start, goal):
        anchors = {}
        agg = {}
        for sp_name, k, mode, directed, weight in self._active_hypotheses():
            if sp_name not in anchors:
                anchors[sp_name] = (self._anchor_in(sp_name, start), self._anchor_in(sp_name, goal))
            s_anc, g_anc = anchors[sp_name]
            if s_anc is None or g_anc is None:
                continue
            edges = self._out_edges(sp_name, k, directed, mode)
            if mode == "hop":
                paths = self._hop_paths_in(edges, s_anc, g_anc, self.TIE_SAMPLES, k + (7 if directed else 0))
                if paths:
                    denom = float(len(paths) + 1)
                    agg[paths[0]] = agg.get(paths[0], 0.0) + weight * (2.0 / denom)
                    share = weight / denom
                    for path in paths[1:]:
                        agg[path] = agg.get(path, 0.0) + share
            else:
                path = self._weighted_in(edges, s_anc, g_anc)
                if path is not None:
                    agg[path] = agg.get(path, 0.0) + weight
        return [(w, p) for p, w in agg.items()]

    def _fallback_path(self, start, goal):
        if self.spaces.get("prompted") and self.spaces["prompted"]["present"]:
            s_anc = self._anchor_in("prompted", start)
            g_anc = self._anchor_in("prompted", goal)
            edges = self._out_edges("prompted", self.GRAPH_K, False, "hop")
            paths = self._hop_paths_in(edges, s_anc, g_anc, 1, 0)
            if paths:
                return paths[0]
        if self.spaces.get("image") and self.spaces["image"]["present"]:
            edges = self._out_edges("all", self.IMAGE_K, False, "hop")
            paths = self._hop_paths_in(edges, start, goal, 1, 0)
            if paths:
                return paths[0]
        return (start, goal)

    def _choose(self, first, last, candidates, truths):
        total = sum(w for w, _ in truths)
        word_id = {}
        req_w = []
        for wt, t in truths:
            wn = wt / (total * len(t))
            for word, req in t.items():
                wid = word_id.get(word)
                if wid is None:
                    wid = len(req_w)
                    word_id[word] = wid
                    req_w.append({req: wn})
                else:
                    rw = req_w[wid]
                    rw[req] = rw.get(req, 0.0) + wn

        num_w = len(req_w)
        base_current = [0] * num_w
        for words in (first, last):
            for word, times in words.items():
                wid = word_id.get(word)
                if wid is not None:
                    base_current[wid] += times

        cands = []
        cand_items = []
        wid_to_cands = [[] for _ in range(num_w)]
        for pos, wc in candidates.items():
            items = []
            for word, times in wc.items():
                wid = word_id.get(word)
                if wid is not None:
                    items.append((wid, times, req_w[wid]))
            if items:
                ci = len(cands)
                cands.append(pos)
                cand_items.append(items)
                for wid, _, _ in items:
                    wid_to_cands[wid].append(ci)

        num_c = len(cands)
        if num_c == 0:
            return []

        max_extra = min(self.MAX_EXTRA, num_c)
        current = list(base_current)

        def eval_delta(ci, sign):
            g = 0.0
            for wid, times, rw in cand_items[ci]:
                c = current[wid]
                g += rw.get(c + sign * times, 0.0) - rw.get(c, 0.0)
            return g

        def apply_cand(ci, sign):
            for wid, times, _ in cand_items[ci]:
                current[wid] += sign * times

        def calc_score():
            return sum(req_w[wid].get(current[wid], 0.0) for wid in range(num_w))

        def greedy_fill(chosen, chosen_set):
            while len(chosen) < max_extra:
                best_ci = -1
                best_g = 1e-12
                for ci in range(num_c):
                    if ci not in chosen_set:
                        g = eval_delta(ci, 1)
                        if g > best_g:
                            best_g = g
                            best_ci = ci
                if best_ci == -1:
                    break
                chosen.append(best_ci)
                chosen_set.add(best_ci)
                apply_cand(best_ci, 1)

        def local_search(chosen, chosen_set):
            for _ in range(6):
                improved = False

                best_rem = -1
                best_rem_g = 1e-12
                for ci in chosen:
                    rg = eval_delta(ci, -1)
                    if rg > best_rem_g:
                        best_rem_g = rg
                        best_rem = ci
                if best_rem != -1:
                    chosen.remove(best_rem)
                    chosen_set.remove(best_rem)
                    apply_cand(best_rem, -1)
                    improved = True

                unchosen = [cj for cj in range(num_c) if cj not in chosen_set]
                if unchosen and chosen:
                    base_add = {cj: eval_delta(cj, 1) for cj in unchosen}
                    order = sorted(unchosen, key=base_add.__getitem__, reverse=True)
                    best_swap = None
                    best_swap_g = 1e-12
                    for ci in chosen:
                        rg = eval_delta(ci, -1)
                        apply_cand(ci, -1)
                        affected = set()
                        for wid, _, _ in cand_items[ci]:
                            for cj in wid_to_cands[wid]:
                                if cj not in chosen_set:
                                    affected.add(cj)
                        best_cj = -1
                        best_aj = -1e18
                        for cj in order:
                            if cj not in affected:
                                best_cj = cj
                                best_aj = base_add[cj]
                                break
                        for cj in affected:
                            aj = eval_delta(cj, 1)
                            if aj > best_aj:
                                best_aj = aj
                                best_cj = cj
                        apply_cand(ci, 1)
                        if best_cj != -1:
                            gain = rg + best_aj
                            if gain > best_swap_g:
                                best_swap_g = gain
                                best_swap = (ci, best_cj)
                    if best_swap is not None:
                        ci_out, cj_in = best_swap
                        chosen.remove(ci_out)
                        chosen_set.remove(ci_out)
                        apply_cand(ci_out, -1)
                        chosen.append(cj_in)
                        chosen_set.add(cj_in)
                        apply_cand(cj_in, 1)
                        improved = True

                before_len = len(chosen)
                greedy_fill(chosen, chosen_set)
                if len(chosen) > before_len:
                    improved = True

                if not improved:
                    break

        chosen = []
        chosen_set = set()
        greedy_fill(chosen, chosen_set)
        local_search(chosen, chosen_set)
        best_chosen = list(chosen)
        best_score = calc_score()

        rng = random.Random(42)
        for _ in range(self.ILS_RESTARTS):
            if len(best_chosen) < 2:
                break
            current = list(base_current)
            chosen = list(best_chosen)
            for ci in chosen:
                apply_cand(ci, 1)
            chosen_set = set(chosen)
            drop_n = min(len(chosen), rng.randint(2, min(5, len(chosen))))
            for ci in rng.sample(chosen, drop_n):
                chosen.remove(ci)
                chosen_set.remove(ci)
                apply_cand(ci, -1)
            greedy_fill(chosen, chosen_set)
            local_search(chosen, chosen_set)
            score = calc_score()
            if score > best_score + 1e-12:
                best_score = score
                best_chosen = list(chosen)

        return [cands[ci] for ci in best_chosen]

    def find_transition_prompts(self, uuid_1: str, uuid_2: str) -> list:
        start, _ = self._find(uuid_1)
        goal, _ = self._find(uuid_2)
        if start is None or goal is None:
            return []
        first = self._prompt(start)
        last = self._prompt(goal) if goal != start else ""
        if start == goal:
            return [first] if first else []

        paths = self._hypotheses(start, goal)
        if not paths:
            paths = [(1.0, self._fallback_path(start, goal))]

        truth_map = {}
        candidates = {}
        for weight, path in paths:
            truth = {}
            for pos in path:
                wc = self._word_counts(pos)
                if not wc:
                    continue
                for word, times in wc.items():
                    truth[word] = truth.get(word, 0) + times
                if pos != start and pos != goal and pos not in candidates:
                    candidates[pos] = wc
            if truth:
                key = tuple(sorted(truth.items()))
                truth_map[key] = truth_map.get(key, 0.0) + weight

        truths = [(w, dict(k)) for k, w in truth_map.items()]
        middle = []
        if truths:
            first_words = self._word_counts(start)
            last_words = self._word_counts(goal)
            middle = self._choose(first_words, last_words, candidates, truths)

        unit = self.spaces["image"]["unit"]
        u_start = unit[start]
        u_goal = unit[goal]

        def progress(pos):
            u = unit[pos]
            return sum(map(mul, u, u_goal)) - sum(map(mul, u, u_start))

        middle.sort(key=progress)
        prompts = []
        for prompt in [first] + [self._prompt(pos) for pos in middle] + [last]:
            if prompt:
                prompts.append(prompt)
        return prompts
