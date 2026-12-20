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

    HYPOTHESES = {
        (10, "euc", True): 0.041, (15, "hop", True): 0.034, (10, "cos", True): 0.034,
        (20, "hop", True): 0.034, (30, "hop", True): 0.034, (10, "hop", True): 0.033,
        (25, "hop", True): 0.032, (15, "cos", True): 0.032, (12, "euc", True): 0.03,
        (12, "cos", True): 0.03, (15, "euc", True): 0.029, (20, "cos", True): 0.029,
        (9, "hop", True): 0.028, (9, "euc", True): 0.027, (12, "hop", True): 0.025,
        (20, "euc", True): 0.024, (5, "cos", False): 0.024, (9, "cos", True): 0.024,
        (25, "euc", True): 0.022, (6, "cos", False): 0.022, (5, "euc", False): 0.022,
        (6, "hop", False): 0.022, (4, "euc", False): 0.021, (5, "hop", False): 0.021,
        (30, "cos", True): 0.02, (7, "hop", False): 0.019, (6, "euc", False): 0.019,
        (25, "cos", True): 0.018, (4, "hop", False): 0.017, (30, "euc", True): 0.017,
        (8, "euc", True): 0.016, (8, "cos", True): 0.016, (7, "euc", True): 0.015,
        (4, "cos", False): 0.015, (8, "hop", True): 0.014, (7, "cos", True): 0.011,
        (7, "hop", True): 0.01,
    }
    PROBE = None
    # Valors possibles per a PROBE_MODE:
    #   "off" (normal), "only_ends",
    #   "text_k10_undir_hop", "text_k10_dir_hop", "text_k10_undir_cos", "text_k15_dir_hop", "text_k20_undir_hop",
    #   "hybrid_k10_undir_hop", "hybrid_k10_dir_cos",
    #   "img_k10_undir_hop", "img_k10_undir_cos", "img_k15_undir_hop", "img_k20_undir_hop",
    #   "img_k10_dir_hop", "img_k10_dir_cos", "img_k10_dir_euc",
    #   "img_thr_0.65_undir_hop", "img_thr_0.7_undir_hop", "img_thr_0.75_undir_hop", "img_thr_0.8_undir_hop",
    #   "all_k10_dir_hop", "all_k10_undir_hop", "all_k10_undir_cos", "all_k15_dir_hop",
    #   "greedy_to_goal", "interp_5", "interp_8", "interp_10", "mst_k30"
    PROBE_MODE = "off"
    TIE_SAMPLES = 32
    MAX_EXTRA = 14
    ILS_RESTARTS = 4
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
        self._p_nodes = []
        self._p_local = {}
        self.uuids = None
        self.uuid_pos = {}
        self.prompt_cache = {}
        self.wc_cache = {}
        self.edge_cache = {}
        self.ready = False
        self.vectors = {}
        self._prepare()

    def _init_scratch(self):
        m = len(self._p_nodes)
        self._bfs_seen = [0] * m
        self._bfs_level = [0] * m
        self._bfs_ways = [0] * m
        self._bfs_parents = [[] for _ in range(m)]
        self._bfs_stamp = 0
        self._dijk_seen = [0] * m
        self._dijk_best = [0.0] * m
        self._dijk_parent = [-1] * m
        self._dijk_stamp = 0

    def _prepare(self):
        cache_key = (self.vectors_path, self.PROBE_MODE)
        if cache_key in SHARED:
            saved = SHARED[cache_key]
            self.names = saved["names"]
            self.index = saved["index"]
            self.spaces = saved["spaces"]
            self._p_nodes = saved["p_nodes"]
            self._p_local = saved["p_local"]
            self.edge_cache = saved["edges"]
            self.ready = True
            self._init_scratch()
            return
        self.preprocess()
        if self.PROBE_MODE == "off":
            for k, kind, directed in self.HYPOTHESES:
                self._out_edges(k, directed, "knn", kind)
            self._out_edges(self.GRAPH_K, False, "knn", "hop")
            for key in [k for k in self.edge_cache if len(k) == 2 or (len(k) == 3 and k[2] == "thr")]:
                del self.edge_cache[key]
        if self.PROBE is not None:
            self._out_edges(self.PROBE[0], self.PROBE[2], self.PROBE[1], self.PROBE[3])
        SHARED[cache_key] = {
            "names": self.names,
            "index": self.index,
            "spaces": self.spaces,
            "p_nodes": self._p_nodes,
            "p_local": self._p_local,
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

        need_text = self.PROBE_MODE.startswith("text_")
        need_hybrid = self.PROBE_MODE.startswith("hybrid_")

        self.names = []
        self.index = {}
        image_unit = []
        text_unit = [] if need_text else None
        hybrid_unit = [] if need_hybrid else None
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
            has_t = bool(tvec)
            has_text.append(has_t)
            if need_text or need_hybrid:
                if has_t:
                    tn = sqrt(sum(map(mul, tvec, tvec)))
                    u_txt = [x / tn for x in tvec] if tn > 0 else None
                else:
                    u_txt = None
                if need_text:
                    text_unit.append(u_txt)
                if need_hybrid:
                    if u_txt is not None and len(u_txt) == len(u_img):
                        comb = [0.5 * a + 0.5 * b for a, b in zip(u_img, u_txt)]
                        cn = sqrt(sum(map(mul, comb, comb)))
                        hybrid_unit.append([x / cn for x in comb] if cn > 0 else None)
                    else:
                        hybrid_unit.append(None)

        self.vectors = {}

        self.spaces = {}
        self._p_nodes = []
        self._p_local = {}
        if image_unit:
            self.spaces["image"] = self._build_space(image_unit, 12345, 54321)
            if not any(has_text):
                has_text = [True] * len(has_text)
            self.spaces["prompted"] = self._subspace(self.spaces["image"], has_text)
            self._p_nodes = list(self.spaces["prompted"]["present"])
            self._p_local = {g: i for i, g in enumerate(self._p_nodes)}
            k_max = 80 if self.PROBE_MODE.startswith("img_thr_") else self.GRAPH_K
            self._build_graphs(k_max)

            if need_text:
                sp_t = self._build_space(text_unit, 23456, 65432)
                self._build_knn_space(sp_t, self.GRAPH_K, self.GRAPH_NPROBE, self.GRAPH_POOL, self.REFINE_ROUNDS)
                self.spaces["text"] = sp_t
            if need_hybrid:
                sp_h = self._build_space(hybrid_unit, 34567, 76543)
                self._build_knn_space(sp_h, self.GRAPH_K, self.GRAPH_NPROBE, self.GRAPH_POOL, self.REFINE_ROUNDS)
                self.spaces["hybrid"] = sp_h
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

    def _build_space(self, unit, seed_dirs, seed_cells):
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
        directions = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(self.D_PROJ)]
        mean_small = [sum(map(mul, mean, d)) for d in directions]
        small = space["small"]
        for pos in present:
            vec = unit[pos]
            small[pos] = [sum(map(mul, vec, d)) - m for d, m in zip(directions, mean_small)]
        self._make_cells(space, seed_cells)
        return space

    def _make_cells(self, space, seed):
        small = space["small"]
        present = space["present"]
        rng = random.Random(seed)
        centers = [list(small[p]) for p in rng.sample(present, min(self.NUM_CELLS, len(present)))]
        num_c = len(centers)
        cells = []
        for _ in range(4):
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
        self._refine_space(space, k, min(15, k), rounds)

    def _build_graphs(self, p_k_max=None):
        if p_k_max is None:
            p_k_max = self.GRAPH_K
        img = self.spaces["image"]
        for pos in img["present"]:
            best = self._nearest(img, pos, self.IMAGE_K, self.IMAGE_NPROBE, self.IMAGE_POOL)
            img["neighbors"][pos] = [other for _, other in best]
            img["sims"][pos] = [score for score, _ in best]
        self._refine_space(img, self.IMAGE_K, 10, self.IMAGE_REFINE_ROUNDS)

        prompted = self.spaces["prompted"]
        prompted_set = set(prompted["present"])
        img_neighbors = img["neighbors"]
        unit = prompted["unit"]
        nlargest = heapq.nlargest
        nprobe = 60 if p_k_max > self.GRAPH_K else self.GRAPH_NPROBE
        pool = 400 if p_k_max > self.GRAPH_K else self.GRAPH_POOL
        for pos in prompted["present"]:
            cands = {c for c in img_neighbors[pos] if c in prompted_set}
            for other in img_neighbors[pos][:12]:
                for c in img_neighbors[other]:
                    if c in prompted_set:
                        cands.add(c)
            cands.discard(pos)
            if len(cands) < max(60, 2 * p_k_max):
                best = self._nearest(prompted, pos, p_k_max, nprobe, pool)
                cands.update(other for _, other in best)
                cands.discard(pos)
            mine = unit[pos]
            if len(cands) > p_k_max:
                scored = nlargest(p_k_max, ((sum(map(mul, mine, unit[c])), c) for c in cands))
            else:
                scored = [(sum(map(mul, mine, unit[c])), c) for c in cands]
                scored.sort(reverse=True)
            prompted["neighbors"][pos] = [c for _, c in scored]
            prompted["sims"][pos] = [s for s, _ in scored]
        self._refine_space(prompted, p_k_max, 15, self.REFINE_ROUNDS)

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

    def _out_edges(self, k, directed, kind="knn", mode="hop"):
        cache = self.edge_cache
        key = (k, directed, mode) if kind == "knn" else (k, directed, kind, mode)
        cached = cache.get(key)
        if cached is not None:
            return cached

        base_key = (k, directed) if kind == "knn" else (k, directed, kind)
        raw = cache.get(base_key)
        if raw is None:
            space = self.spaces["prompted"]
            p_local = self._p_local
            edge_dicts = [{} for _ in range(len(self._p_nodes))]
            for pos in space["present"]:
                lp = p_local[pos]
                neighbors = space["neighbors"][pos]
                sims = space["sims"][pos]
                if kind == "knn":
                    neighbors = neighbors[:k]
                    sims = sims[:k]
                else:
                    keep = 0
                    for x in sims:
                        if x >= k:
                            keep += 1
                    neighbors = neighbors[:keep]
                    sims = sims[:keep]
                for other, sim in zip(neighbors, sims):
                    lo = p_local[other]
                    edge_dicts[lp][lo] = sim
                    if not directed and lp not in edge_dicts[lo]:
                        edge_dicts[lo][lp] = sim
            raw = [list(e.items()) for e in edge_dicts]
            cache[base_key] = raw

        if mode == "hop":
            built = [[other for other, _ in adj] for adj in raw]
        elif mode == "euc":
            sqrt = math.sqrt
            built = [[(other, sqrt(max(1e-6, 2.0 - 2.0 * sim))) for other, sim in adj] for adj in raw]
        else:
            built = [[(other, max(1e-6, 1.0 - sim)) for other, sim in adj] for adj in raw]
        cache[key] = built
        return built

    def _hop_paths(self, k, directed, start, goal, samples):
        return self._hop_paths_in(
            self._out_edges(k, directed, "knn", "hop"),
            start, goal, samples, k + (7 if directed else 0),
        )

    def _hop_paths_in(self, edges, g_start, g_goal, samples, salt):
        p_local = self._p_local
        s = p_local.get(g_start)
        g = p_local.get(g_goal)
        if s is None or g is None:
            return []
        if s == g:
            return [(g_start,)]

        seen = self._bfs_seen
        level_of = self._bfs_level
        ways = self._bfs_ways
        parents = self._bfs_parents
        stamp = self._bfs_stamp + 1
        self._bfs_stamp = stamp

        seen[s] = stamp
        level_of[s] = 0
        ways[s] = 1
        parents[s] = []
        level = [s]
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
                        if other == g:
                            found = True
                    elif level_of[other] == depth:
                        ways[other] += wn
                        parents[other].append(node)
            level = following
        if not found:
            return []

        p_nodes = self._p_nodes
        rng = random.Random(1000 * salt + g_start)
        randrange = rng.randrange
        paths = []
        for i in range(samples):
            path = [p_nodes[g]]
            node = g
            while node != s:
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
                path.append(p_nodes[node])
            path.reverse()
            paths.append(tuple(path))
        return paths

    def _weighted_path(self, k, directed, start, goal, mode="cos"):
        return self._weighted_in(self._out_edges(k, directed, "knn", mode), start, goal)

    def _weighted_in(self, edges, g_start, g_goal):
        p_local = self._p_local
        s = p_local.get(g_start)
        g = p_local.get(g_goal)
        if s is None or g is None:
            return None
        if s == g:
            return (g_start,)

        seen = self._dijk_seen
        best = self._dijk_best
        parent = self._dijk_parent
        stamp = self._dijk_stamp + 1
        self._dijk_stamp = stamp

        seen[s] = stamp
        best[s] = 0.0
        parent[s] = -1
        heap = [(0.0, s)]
        heappop = heapq.heappop
        heappush = heapq.heappush
        while heap:
            distance, node = heappop(heap)
            if distance > best[node]:
                continue
            if node == g:
                break
            for other, w in edges[node]:
                new_d = distance + w
                if seen[other] != stamp or new_d < best[other]:
                    seen[other] = stamp
                    best[other] = new_d
                    parent[other] = node
                    heappush(heap, (new_d, other))
        if seen[g] != stamp:
            return None

        p_nodes = self._p_nodes
        path = []
        node = g
        while node != -1:
            path.append(p_nodes[node])
            node = parent[node]
        path.reverse()
        return tuple(path)

    def _build_adj_space(self, space, k, directed, kind="knn", mode="hop"):
        adj = {p: {} for p in space["present"]}
        for pos in space["present"]:
            neighbors = space["neighbors"][pos]
            sims = space["sims"][pos]
            if kind == "knn":
                neighbors = neighbors[:k]
                sims = sims[:k]
            else:
                keep = 0
                for x in sims:
                    if x >= k:
                        keep += 1
                neighbors = neighbors[:keep]
                sims = sims[:keep]
            for other, sim in zip(neighbors, sims):
                if mode == "hop":
                    w = 1.0
                elif mode == "euc":
                    w = math.sqrt(max(1e-6, 2.0 - 2.0 * sim))
                else:
                    w = max(1e-6, 1.0 - sim)
                adj[pos][other] = w
                if not directed and pos not in adj[other]:
                    adj[other][pos] = w
        return adj

    @staticmethod
    def _bfs_generic(adj, start, goal):
        if start == goal:
            return [start]
        parent = {start: None}
        level = [start]
        while level and goal not in parent:
            nxt = []
            for u in level:
                for v in adj.get(u, ()):
                    if v not in parent:
                        parent[v] = u
                        nxt.append(v)
                        if v == goal:
                            break
                if goal in parent:
                    break
            level = nxt
        if goal not in parent:
            return None
        path = []
        cur = goal
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        return path

    @staticmethod
    def _dijk_generic(adj, start, goal):
        if start == goal:
            return [start]
        best = {start: 0.0}
        parent = {start: None}
        heap = [(0.0, start)]
        while heap:
            d, u = heapq.heappop(heap)
            if d > best[u]:
                continue
            if u == goal:
                break
            for v, w in adj.get(u, {}).items():
                nd = d + w
                if nd < best.get(v, 1e18):
                    best[v] = nd
                    parent[v] = u
                    heapq.heappush(heap, (nd, v))
        if goal not in parent:
            return None
        path = []
        cur = goal
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        return path

    def _anchor_in(self, space, pos):
        if pos in space["neighbors"] and space["neighbors"][pos]:
            return pos
        img = self.spaces["image"]
        if pos in img["neighbors"]:
            for cand in img["neighbors"][pos]:
                if cand in space["neighbors"]:
                    return cand
        u = img["unit"][pos]
        img_u = img["unit"]
        best_pos = pos
        best_sim = -2.0
        for cand in space["present"]:
            sim = sum(map(mul, u, img_u[cand]))
            if sim > best_sim:
                best_sim = sim
                best_pos = cand
        return best_pos

    def _run_probe_mode(self, start, goal):
        pm = self.PROBE_MODE
        if pm == "only_ends":
            return []

        if pm.startswith("text_") or pm.startswith("hybrid_") or pm.startswith("all_") or pm.startswith("img_"):
            if pm.startswith("text_"):
                sp = self.spaces["text"]
                rest = pm[len("text_"):]
            elif pm.startswith("hybrid_"):
                sp = self.spaces["hybrid"]
                rest = pm[len("hybrid_"):]
            elif pm.startswith("all_"):
                sp = self.spaces["image"]
                rest = pm[len("all_"):]
            else:
                sp = self.spaces["prompted"]
                rest = pm[len("img_"):]

            parts = rest.split("_")
            if parts[0] == "thr":
                kind = "thr"
                k = float(parts[1])
                directed = parts[2] == "dir"
                mode = parts[3]
            else:
                kind = "knn"
                k = int(parts[0][1:])
                directed = parts[1] == "dir"
                mode = parts[2]

            s = self._anchor_in(sp, start)
            g = self._anchor_in(sp, goal)
            adj = self._build_adj_space(sp, k, directed, kind, mode)
            path = self._bfs_generic(adj, s, g) if mode == "hop" else self._dijk_generic(adj, s, g)
            if not path:
                path = self._fallback_path(self._anchor(start), self._anchor(goal))
            return path

        sp = self.spaces["prompted"]
        s = self._anchor(start)
        g = self._anchor(goal)

        if pm == "greedy_to_goal":
            unit = sp["unit"]
            u_goal = unit[g]
            cur = s
            visited = {cur}
            path = [cur]
            for _ in range(25):
                if cur == g:
                    break
                nbrs = sp["neighbors"].get(cur, [])
                if g in nbrs:
                    path.append(g)
                    break
                best_n = None
                best_sim = -2.0
                for n in nbrs:
                    if n not in visited:
                        sim = sum(map(mul, unit[n], u_goal))
                        if sim > best_sim:
                            best_sim = sim
                            best_n = n
                if best_n is None:
                    tail = self._fallback_path(cur, g)
                    path.extend(tail[1:])
                    break
                visited.add(best_n)
                path.append(best_n)
                cur = best_n
            return path

        if pm.startswith("interp_"):
            steps = int(pm.split("_")[1])
            unit = sp["unit"]
            u_s = unit[s]
            u_g = unit[g]
            seen = {start, goal}
            path = []
            sqrt = math.sqrt
            for i in range(1, steps - 1):
                t = i / float(steps - 1)
                target = [(1.0 - t) * a + t * b for a, b in zip(u_s, u_g)]
                tn = sqrt(sum(map(mul, target, target)))
                if tn == 0:
                    continue
                inv_t = 1.0 / tn
                target = [x * inv_t for x in target]
                best_p = None
                best_sim = -2.0
                for cand in sp["present"]:
                    if cand in seen:
                        continue
                    sim = sum(map(mul, target, unit[cand]))
                    if sim > best_sim:
                        best_sim = sim
                        best_p = cand
                if best_p is not None:
                    seen.add(best_p)
                    path.append(best_p)
            return path

        if pm == "mst_k30":
            adj = self._build_adj_space(sp, self.GRAPH_K, False, "knn", "cos")
            tree = {p: {} for p in sp["present"]}
            in_tree = set()
            for root in sp["present"]:
                if root in in_tree:
                    continue
                in_tree.add(root)
                heap = []
                for v, w in adj[root].items():
                    heapq.heappush(heap, (w, root, v))
                while heap:
                    w, u, v = heapq.heappop(heap)
                    if v in in_tree:
                        continue
                    in_tree.add(v)
                    tree[u][v] = 1.0
                    tree[v][u] = 1.0
                    for nv, nw in adj[v].items():
                        if nv not in in_tree:
                            heapq.heappush(heap, (nw, v, nv))
            path = self._bfs_generic(tree, s, g)
            return path if path else self._fallback_path(s, g)

        return self._fallback_path(s, g)

    def _hypotheses(self, start, goal):
        agg = {}
        for (k, kind, directed), weight in self.HYPOTHESES.items():
            if kind == "hop":
                paths = self._hop_paths(k, directed, start, goal, self.TIE_SAMPLES)
            else:
                path = self._weighted_path(k, directed, start, goal, kind)
                paths = (path,) if path is not None else ()
            if paths:
                share = weight / len(paths)
                for path in paths:
                    agg[path] = agg.get(path, 0.0) + share
        return [(w, p) for p, w in agg.items()]

    def _probe(self, start, goal):
        k, kind, directed, mode = self.PROBE
        edges = self._out_edges(k, directed, kind, mode)
        if mode == "hop":
            paths = self._hop_paths_in(edges, start, goal, 1, 0)
            path = paths[0] if paths else None
        else:
            path = self._weighted_in(edges, start, goal)
        if not path:
            path = self._fallback_path(start, goal)
        return path

    def _fallback_path(self, start, goal):
        paths = self._hop_paths_in(self._out_edges(self.GRAPH_K, False, "knn", "hop"), start, goal, 1, 0)
        return paths[0] if paths else (start, goal)

    def _anchor(self, pos):
        space = self.spaces["prompted"]
        if pos in self._p_local and space["neighbors"].get(pos):
            return pos
        best = self._nearest(space, pos, 1, self.GRAPH_NPROBE, self.GRAPH_POOL)
        return best[0][1] if best else pos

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
            for _ in range(15):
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
            drop_n = min(len(chosen), rng.randint(2, min(6, len(chosen))))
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

        if self.PROBE_MODE != "off":
            middle = [self._prompt(pos) for pos in self._run_probe_mode(start, goal)
                      if pos != start and pos != goal]
            return [p for p in [first] + middle + [last] if p]

        first_node = self._anchor(start)
        last_node = self._anchor(goal)
        if self.PROBE is not None:
            middle = [self._prompt(pos) for pos in self._probe(first_node, last_node)
                      if pos != start and pos != goal]
            return [p for p in [first] + middle + [last] if p]

        paths = self._hypotheses(first_node, last_node)
        if not paths:
            paths = [(1.0, self._fallback_path(first_node, last_node))]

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
