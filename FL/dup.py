import random
import numpy as np
import os
import sys
from collections import defaultdict
from config import *

# ═══════════════════════════════════════════════════════════════
# Near-duplicate generation
# ═══════════════════════════════════════════════════════════════

def generate_near_duplicate(text, _depth=0):
    """Create one-character insert/delete near duplicate."""
    if not text:
        return "x"
    if len(text) == 1 or random.random() < 0.5:
        idx = random.randint(0, len(text))
        ch = random.choice("abcdefghijklmnopqrstuvwxyz")
        result = text[:idx] + ch + text[idx:]
    else:
        idx = random.randint(0, len(text) - 1)
        result = text[:idx] + text[idx + 1:]
    if result == text:
        return generate_near_duplicate(text, _depth + 1)
    return result


# ═══════════════════════════════════════════════════════════════
# Duplicate injection
# ═══════════════════════════════════════════════════════════════

def split_evenly(texts, clients):
    client_texts = [[] for _ in range(clients)]
    for idx, text in enumerate(texts):
        client_texts[idx % clients].append(text)
    return client_texts


def inject_pairwise_duplicates(texts, clients, dup_rate, exact_ratio=0.5):
    texts = list(texts)
    if clients < 2:
        raise ValueError("Pairwise duplicate injection requires at least 2 clients")

    total = len(texts)
    total_injection = int(total * dup_rate)
    total_pairs = total_injection // 2
    exact_pairs = int(total_pairs * exact_ratio)
    near_pairs = total_pairs - exact_pairs

    ordered_texts = [texts[i] for i in np.random.permutation(len(texts))]
    client_texts = [[] for _ in range(clients)]

    for idx, text in enumerate(ordered_texts):
        client_texts[idx % clients].append(text)

    source_indices = np.random.choice(len(texts), size=total_pairs, replace=False)
    dup_texts = [texts[int(i)] for i in source_indices]

    client_pairs = [(i, j) for i in range(clients - 1) for j in range(i + 1, clients)]
    pair_order = np.random.permutation(len(client_pairs))

    def pair_at(idx):
        return client_pairs[pair_order[idx % len(client_pairs)]]

    pair_idx = 0
    dup_cursor = 0
    for _ in range(exact_pairs):
        c1, c2 = pair_at(pair_idx)
        pair_idx += 1
        text = dup_texts[dup_cursor]
        dup_cursor += 1
        client_texts[c1].append(text)
        client_texts[c2].append(text)

    for _ in range(near_pairs):
        c1, c2 = pair_at(pair_idx)
        pair_idx += 1
        text = dup_texts[dup_cursor]
        dup_cursor += 1
        near_text1 = generate_near_duplicate(text)
        near_text2 = generate_near_duplicate(text)
        client_texts[c1].append(near_text1)
        client_texts[c2].append(near_text2)

    for texts_i in client_texts:
        random.shuffle(texts_i)
    return client_texts


# ═══════════════════════════════════════════════════════════════
# Dedup methods
# ═══════════════════════════════════════════════════════════════

def dedup_none(client_texts):
    """No dedup."""
    return client_texts


def dedup_epmpd(client_texts):
    """EP-MPD exact dedup via PSI (string mode — no hash loss)."""
    # First step: local deduplication by each client
    for i in range(len(client_texts)):
        client_texts[i] = list(set(client_texts[i]))

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "ep_mpd"))
    from ep_mpd import MultiPartyDeduplicator, EgPsiType, EgPsiDataType
    mpd = MultiPartyDeduplicator(client_data=client_texts, data_type=EgPsiDataType.STR,
                                  eg_type=EgPsiType.TYPE1)
    mpd.deduplicate()
    return [mpd.get_client_dataset(i) for i in range(len(client_texts))]


def dedup_pes2d(client_texts, num_perm=MINHASH_NUM_PERM,
                 shingle_len=SHINGLE_LEN,
                 bands=MINHASH_BANDS,
                 num_key=MINHASH_NUM_KEY,
                 threshold_ratio=MINHASH_THRESHOLD_RATIO):
    """SEDD-style MinHash LSH dedup (CPU version).

    Algorithm from SEDD paper, ported to pure CPU Python:
      - Character-level shingles with polynomial rolling hash
      - MinHash with SEDD hash family (p=257+i, q=4294967)
      - LSH banding: key = sum(hashes_in_band) % num_key
      - Similarity: count matching MinHash values >= threshold_ratio * num_perm
      - Union-Find grouping, keep the EP-MPD survivor per component

    Simulates secure cross-client deduplication in plaintext (same strategy
    as FedRW's plaintext frequency counting for secure reweighting).
    """
    n_clients = len(client_texts)
    hash_per_band = num_perm // bands
    match_threshold = int(num_perm * threshold_ratio)

    def epmpd_survivor(positions):
        return max(positions, key=lambda pos: (pos[0], -pos[1]))

    # ---- Phase 1: Exact duplicate detection (raw string match) ----
    text_map = defaultdict(list)
    for ci, texts in enumerate(client_texts):
        for li, text in enumerate(texts):
            text_map[text].append((ci, li))

    to_remove = set()
    for text, positions in text_map.items():
        if len(positions) > 1:
            survivor = epmpd_survivor(positions)
            for position in positions:
                if position != survivor:
                    to_remove.add(position)

    # ---- Phase 2: Near-duplicate detection (SEDD MinHash + LSH) ----
    kept_texts = []
    for ci, texts in enumerate(client_texts):
        for li, text in enumerate(texts):
            if (ci, li) not in to_remove:
                kept_texts.append((ci, li, text))

    if len(kept_texts) <= 1:
        deduped = []
        for ci, texts in enumerate(client_texts):
            deduped.append([t for li, t in enumerate(texts)
                           if (ci, li) not in to_remove])
        return deduped

    # ---- SEDD hash family ----
    Q = 4294967  # prime modulus
    P = [257 + i for i in range(num_perm)]

    def _pow_mod(a, e, m):
        r = 1
        while e:
            if e & 1:
                r = (r * a) % m
            a = (a * a) % m
            e >>= 1
        return r
    R = [(Q - _pow_mod(P[i], shingle_len, Q)) % Q for i in range(num_perm)]

    # ---- Compute MinHash signatures ----
    def compute_seddsignature(text):
        sig = [Q] * num_perm
        n = len(text)
        if n < shingle_len:
            return sig
        cur = [0] * num_perm
        for i in range(shingle_len):
            ch = ord(text[i])
            for j in range(num_perm):
                cur[j] = (cur[j] * P[j] + ch) % Q
        for j in range(num_perm):
            sig[j] = cur[j]
        for i in range(shingle_len, n):
            old_ch = ord(text[i - shingle_len])
            new_ch = ord(text[i])
            for j in range(num_perm):
                cur[j] = (cur[j] * P[j] + old_ch * R[j] + new_ch) % Q
                if cur[j] < sig[j]:
                    sig[j] = cur[j]
        return sig

    signatures = [compute_seddsignature(text) for _, _, text in kept_texts]

    # ---- LSH banding ----
    bucket_index = []
    for idx, sig in enumerate(signatures):
        for b in range(bands):
            start = b * hash_per_band
            end = start + hash_per_band
            key = sum(sig[start:end]) % num_key
            bucket_index.append((b, key, idx))
    bucket_index.sort()

    near_dup_pairs = set()
    i = 0
    while i < len(bucket_index):
        b_i, k_i, idx_i = bucket_index[i]
        j = i + 1
        while j < len(bucket_index):
            b_j, k_j, idx_j = bucket_index[j]
            if b_j != b_i or k_j != k_i:
                break
            near_dup_pairs.add((min(idx_i, idx_j), max(idx_i, idx_j)))
            j += 1
        i += 1

    # ---- Verify MinHash match count ----
    verified_pairs = []
    for i, j in near_dup_pairs:
        sig_i = signatures[i]
        sig_j = signatures[j]
        match_count = sum(1 for k in range(num_perm) if sig_i[k] == sig_j[k])
        if match_count >= match_threshold:
            verified_pairs.append((i, j))

    # ---- Union-Find ----
    parent = list(range(len(kept_texts)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py

    for i, j in verified_pairs:
        union(i, j)

    near_dup_groups = defaultdict(list)
    for idx in range(len(kept_texts)):
        near_dup_groups[find(idx)].append(idx)

    for root, indices in near_dup_groups.items():
        if len(indices) <= 1:
            continue
        positions = [(kept_texts[idx][0], kept_texts[idx][1]) for idx in indices]
        survivor = epmpd_survivor(positions)
        for position in positions:
            if position != survivor:
                to_remove.add(position)

    # ---- Phase 3: Build deduplicated client lists ----
    deduped = []
    total_removed = 0
    for ci, texts in enumerate(client_texts):
        filtered = [text for li, text in enumerate(texts)
                    if (ci, li) not in to_remove]
        total_removed += len(texts) - len(filtered)
        deduped.append(filtered)

    print(f"  PES2D (SEDD MinHash LSH, CPU): removed {total_removed} duplicates "
          f"(exact + near) across {n_clients} clients")
    return deduped


def preclean_global_texts(texts):
    before = len(texts)
    cleaned = dedup_pes2d([texts])[0]
    print(f"Global preclean: {before} -> {len(cleaned)}, removed={before - len(cleaned)}")
    return cleaned
