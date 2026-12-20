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
    TIE_SAMPLES = 12
    MAX_EXTRA = 14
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

    def _prepare(self):
        if self.vectors_path in SHARED:
            saved = SHARED[self.vectors_path]
            self.names = saved["names"]
            self.index = saved["index"]
            self.spaces = saved["spaces"]
            self.edge_cache = saved["edges"]
            self.ready = True
            return
        self.preprocess()
        for k, kind, directed in self.HYPOTHESES:
            self._out_edges(k, directed, "knn", kind)
        self._out_edges(self.GRAPH_K, False, "knn", "hop")
        if self.PROBE is not None:
            self._out_edges(self.PROBE[0], self.PROBE[2], self.PROBE[1], self.PROBE[3])
        for key in [k for k in self.edge_cache if len(k) == 2 or (len(k) == 3 and k[2] == "thr")]:
            del self.edge_cache[key]
        SHARED[self.vectors_path] = {
            "names": self.names,
            "index": self.index,
            "spaces": self.spaces,
            "edges": self.edge_cache,
        }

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
            name = key[:-4] if key.lower().endswith(".png") else key
            pos = len(self.names)
            self.index[key] = pos
            self.index[name] = pos
            self.names.append(name)
            image_unit.append([x * inv_norm for x in vec])
            has_text.append(bool(record.get("text_embedding")))

        self.vectors = {}

        self.spaces = {}
        if image_unit:
            self.spaces["image"] = self._build_space(image_unit, 12345, 54321)
            if not any(has_text):
                has_text = [True] * len(has_text)
            self.spaces["prompted"] = self._subspace(self.spaces["image"], has_text)
            self._build_graphs()
        self.ready = True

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

    def _build_graphs(self):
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
        self._refine_space(prompted, self.GRAPH_K, 15, self.REFINE_ROUNDS)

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
            edge_dicts = [{} for _ in self.names]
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
                    edge_dicts[pos][other] = sim
                    if not directed and pos not in edge_dicts[other]:
                        edge_dicts[other][pos] = sim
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

    def _hop_paths_in(self, edges, start, goal, samples, salt):
        if start == goal:
            return [(start,)]
        n = len(edges)
        level_of = [-1] * n
        level_of[start] = 0
        parents = [[] for _ in range(n)]
        level = [start]
        depth = 0
        found = False
        while level and not found:
            depth += 1
            following = []
            for node in level:
                for other in edges[node]:
                    lv = level_of[other]
                    if lv == -1:
                        level_of[other] = depth
                        parents[other] = [node]
                        following.append(other)
                        if other == goal:
                            found = True
                    elif lv == depth:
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
                node = options[0] if (i == 0 or len(options) == 1) else options[randrange(len(options))]
                path.append(node)
            path.reverse()
            tp = tuple(path)
            if tp not in seen_paths:
                seen_paths.add(tp)
                paths.append(tp)
        return paths

    def _weighted_path(self, k, directed, start, goal, mode="cos"):
        return self._weighted_in(self._out_edges(k, directed, "knn", mode), start, goal)

    def _weighted_in(self, edges, start, goal):
        if start == goal:
            return (start,)
        n = len(edges)
        best = [1e18] * n
        parent = [-1] * n
        best[start] = 0.0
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
                if new_d < best[other]:
                    best[other] = new_d
                    parent[other] = node
                    heappush(heap, (new_d, other))
        if parent[goal] == -1:
            return None
        path = []
        node = goal
        while node != -1:
            path.append(node)
            node = parent[node]
        path.reverse()
        return tuple(path)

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
        if space["neighbors"].get(pos):
            return pos
        best = self._nearest(space, pos, 1, self.GRAPH_NPROBE, self.GRAPH_POOL)
        return best[0][1] if best else pos

    def _choose(self, first, last, candidates, truths):
        current = {}
        for words in (first, last):
            for word, times in words.items():
                current[word] = current.get(word, 0) + times

        total = sum(w for w, _ in truths)
        weights_norm = [w / (total * len(t)) for w, t in truths]
        word_in_truths = {}
        for ti, (_, t) in enumerate(truths):
            for word, req in t.items():
                lst = word_in_truths.get(word)
                if lst is None:
                    word_in_truths[word] = [(ti, req)]
                else:
                    lst.append((ti, req))

        cand_items = {}
        for pos, wc in candidates.items():
            items = []
            for word, times in wc.items():
                targets = word_in_truths.get(word)
                if targets is not None:
                    items.append((word, times, targets))
            if items:
                cand_items[pos] = items

        def add_gain(pos):
            gain = 0.0
            for word, times, targets in cand_items[pos]:
                cur = current.get(word, 0)
                nxt = cur + times
                for ti, req in targets:
                    if nxt == req:
                        gain += weights_norm[ti]
                    elif cur == req:
                        gain -= weights_norm[ti]
            return gain

        def rem_gain(pos):
            gain = 0.0
            for word, times, targets in cand_items[pos]:
                cur = current.get(word, 0)
                nxt = cur - times
                for ti, req in targets:
                    if nxt == req:
                        gain += weights_norm[ti]
                    elif cur == req:
                        gain -= weights_norm[ti]
            return gain

        chosen = []
        chosen_set = set()
        while len(chosen) < self.MAX_EXTRA:
            best_pos = None
            best_gain = 1e-9
            for pos in cand_items:
                if pos in chosen_set:
                    continue
                gain = add_gain(pos)
                if gain > best_gain:
                    best_gain = gain
                    best_pos = pos
            if best_pos is None:
                break
            chosen.append(best_pos)
            chosen_set.add(best_pos)
            for word, times, _ in cand_items[best_pos]:
                current[word] = current.get(word, 0) + times

        for _ in range(3):
            improved = False
            best_rem = None
            best_rem_gain = 1e-9
            for pos in chosen:
                rg = rem_gain(pos)
                if rg > best_rem_gain:
                    best_rem_gain = rg
                    best_rem = pos
            if best_rem is not None:
                chosen.remove(best_rem)
                chosen_set.remove(best_rem)
                for word, times, _ in cand_items[best_rem]:
                    current[word] -= times
                improved = True

            best_swap = None
            best_swap_gain = 1e-9
            for p_out in chosen:
                rg = rem_gain(p_out)
                items_out = cand_items[p_out]
                for word, times, _ in items_out:
                    current[word] -= times
                for p_in in cand_items:
                    if p_in in chosen_set:
                        continue
                    gain = rg + add_gain(p_in)
                    if gain > best_swap_gain:
                        best_swap_gain = gain
                        best_swap = (p_out, p_in)
                for word, times, _ in items_out:
                    current[word] += times
            if best_swap is not None:
                p_out, p_in = best_swap
                chosen.remove(p_out)
                chosen_set.remove(p_out)
                for word, times, _ in cand_items[p_out]:
                    current[word] -= times
                chosen.append(p_in)
                chosen_set.add(p_in)
                for word, times, _ in cand_items[p_in]:
                    current[word] = current.get(word, 0) + times
                improved = True

            while len(chosen) < self.MAX_EXTRA:
                best_pos = None
                best_gain = 1e-9
                for pos in cand_items:
                    if pos in chosen_set:
                        continue
                    gain = add_gain(pos)
                    if gain > best_gain:
                        best_gain = gain
                        best_pos = pos
                if best_pos is None:
                    break
                chosen.append(best_pos)
                chosen_set.add(best_pos)
                for word, times, _ in cand_items[best_pos]:
                    current[word] = current.get(word, 0) + times
                improved = True

            if not improved:
                break

        return chosen

    def find_transition_prompts(self, uuid_1: str, uuid_2: str) -> list:
        start, _ = self._find(uuid_1)
        goal, _ = self._find(uuid_2)
        if start is None or goal is None:
            return []
        first = self._prompt(start)
        last = self._prompt(goal) if goal != start else ""
        if start == goal:
            return [first] if first else []

        first_node = self._anchor(start)
        last_node = self._anchor(goal)
        if self.PROBE is not None:
            middle = [self._prompt(pos) for pos in self._probe(first_node, last_node)
                      if pos != start and pos != goal]
            return [p for p in [first] + middle + [last] if p]

        paths = self._hypotheses(first_node, last_node)
        if not paths:
            paths = [(1.0, self._fallback_path(first_node, last_node))]

        truths = []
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
                truths.append((weight, truth))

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
