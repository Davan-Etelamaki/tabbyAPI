"""GLOBAL CONTINUATION STORE for exllamav3 ngram drafting.

Replaces the session-local suffix-automaton proposer with a GLOBAL,
deployment-wide continuation store: n-gram keys harvested from every
live job's token stream (append-only, causal, per-job watermarks),
ladder lookup 16/8/4, longest key wins, top-1 continuation. Falls back
to the stock session-local SAM matcher on a store miss (never worse
than baseline).

Config via env (all optional):
  GS_ENABLE=1  GS_MIN_KEY=4  GS_LADDER=16,8,4  GS_TOPK=1
  GS_STORE=/path/store.bin  GS_DUMP_SECS=300
"""
import atexit
import math
import mmap
import os
import pickle
import struct
import threading
import heapq
import time
from collections import Counter, defaultdict

try:
    from loguru import logger as _lg          # tabby dependency: routes to BOTH
    _HAS_LG = True                             # console and the file sink
except ImportError:
    _lg, _HAS_LG = None, False

def _ui(msg):
    if _HAS_LG:
        _lg.info(msg)
    else:
        _ui(msg)

ENABLE = os.environ.get("GS_ENABLE", "0") == "1"
WINDOW = int(os.environ.get("GS_WINDOW", "16384"))
MIN_KEY = int(os.environ.get("GS_MIN_KEY", "4"))
LADDER = tuple(int(x) for x in os.environ.get("GS_LADDER", "16,8,4").split(","))
TOPK = int(os.environ.get("GS_TOPK", "1"))  # RESERVED: propose is always top-1 today
_UNION_MODE = os.environ.get("GS_UNION", "off")
_ACCEP = os.environ.get("GS_ACCEP", "0") == "1"  # off | on | auto=per-job 50/50
_UTOG = [0]

def _union_for(jid):
    # Draw this exactly ONCE per hit: a second draw inside one hit de-alternates
    # the arms; `auto` relies on this single call site.
    if _UNION_MODE == "on":
        return True
    if _UNION_MODE == "auto":
        _UTOG[0] += 1
        return _UTOG[0] % 2 == 0   # round-robin across hits; the union tree is
                                   # fetched once before the ladder loop runs
    return False
MODE = os.environ.get("GS_MODE", "top1")        # top1 | ev | tree
TREE_B = int(os.environ.get("GS_TREE_B", "8"))
TREE_BETA = float(os.environ.get("GS_TREE_BETA", "-0.05"))
STORE_PATH = os.environ.get("GS_STORE", "")
DUMP_SECS = int(os.environ.get("GS_DUMP_SECS", "0"))  # 0 = only save at clean exit
ENGINE_TREE_T = int(os.environ.get("GS_ENGINE_T", "0"))  # 0 = flat chain (default); >0 = engine tree budget
MAX_KEYS = int(os.environ.get("GS_MAX_KEYS", "1000000"))  # dump waits scale with the batch written, not with the total key count
MMAP_MODE = os.environ.get("GS_MMAP", "0") == "1"
MMAP_CAP = int(os.environ.get("GS_MMAP_CAP", "0"))

_lad = {L: {} for L in LADDER}          # L -> {key_tuple: Counter(continuation)}
_wm = {}                               # job key -> ingested length (watermark)
_gs_serial = 0                         # monotonic counter backing per-job store keys
_gs_key_lock = threading.Lock()


def _job_key(job):
    """Stable store key for one job.

    id(job) alone is reused by CPython once a job is freed. The watermark reset only
    triggers when the new stream is shorter than the stored length, so a recycled id on a
    longer job keeps the previous job's watermark: ingest then starts mid-stream and skips
    this job's own prefix, and proposals are read off a window sliced from the wrong base.
    Pairing the id with a monotonic serial makes the key unique per job object lifetime, so
    every new job starts at zero regardless of stream length.
    """
    key = getattr(job, "_gs_jid", None)
    if key is None or key[0] != id(job):
        global _gs_serial
        with _gs_key_lock:
            _gs_serial += 1
            key = (id(job), _gs_serial)
        job._gs_jid = key
    return key


_lock = threading.Lock()
_calls = Counter()
_HITFLAG = [0]                     # observability: hit/miss/fallback

# Open-addressed fixed-capacity mmap table (record: key u64, next_tok u32, count u16, age u16).
_MMAP_MAGIC = b"GSMMAP01"
_MMAP_HDR = struct.Struct("<8sQII40x")
_MMAP_REC = struct.Struct("<QIHH")
_MMAP_MAX_PROBE = 32
_mmap_fh = None
_mmap_buf = None
_mmap_cap = 0

def _mmap_target_path():
    if not STORE_PATH:
        return ""
    return STORE_PATH if STORE_PATH.endswith(".mmap") else STORE_PATH + ".mmap"

def _mmap_hash(L, toks):
    h = (0xcbf29ce484222325 ^ (L & 0xFFFFFFFFFFFFFFFF))
    h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    for t in toks:
        h ^= (int(t) + 0x9e3779b97f4a7c15) & 0xFFFFFFFFFFFFFFFF
        h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 30
    h = (h * 0xbf58476d1ce4e5b9) & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 27
    h = (h * 0x94d049bb133111eb) & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 31
    return h if h != 0 else 1

def _mmap_now_age():
    return (int(time.time()) // 3600) & 0xFFFF

def _mmap_age_limit_hours():
    return max(1, AGE_SECS // 3600) if AGE_SECS > 0 else 0

def _mmap_ensure():
    global _mmap_fh, _mmap_buf, _mmap_cap
    if _mmap_buf is not None:
        return _mmap_buf
    req_cap = MMAP_CAP if MMAP_CAP > 0 else max(1024, MAX_KEYS)
    cap = 1 << (req_cap - 1).bit_length()
    hdr_sz = _MMAP_HDR.size
    rec_sz = _MMAP_REC.size
    mpath = _mmap_target_path()
    if not mpath:
        total = hdr_sz + cap * rec_sz
        buf = mmap.mmap(-1, total)
        _MMAP_HDR.pack_into(buf, 0, _MMAP_MAGIC, cap, rec_sz, 0)
        _mmap_buf, _mmap_cap = buf, cap
        return buf
    d = os.path.dirname(mpath)
    if d:
        os.makedirs(d, exist_ok=True)
    existed = os.path.exists(mpath)
    fh = open(mpath, "r+b" if existed else "w+b")
    sz = os.fstat(fh.fileno()).st_size
    valid = False
    if existed and sz >= hdr_sz:
        fh.seek(0)
        magic, fcap, frec_sz, _ = _MMAP_HDR.unpack(fh.read(hdr_sz))
        if (magic == _MMAP_MAGIC and frec_sz == rec_sz and fcap >= 1024
                and (fcap & (fcap - 1)) == 0 and sz == hdr_sz + fcap * rec_sz
                and (MMAP_CAP <= 0 or fcap == cap)):
            cap = fcap
            valid = True
    total = hdr_sz + cap * rec_sz
    if not valid:
        fh.truncate(0)
        fh.truncate(total)
        fh.flush()
    buf = mmap.mmap(fh.fileno(), total)
    if not valid:
        _MMAP_HDR.pack_into(buf, 0, _MMAP_MAGIC, cap, rec_sz, 0)
    _mmap_fh, _mmap_buf, _mmap_cap = fh, buf, cap
    return buf

def _mmap_put(key, tok):
    if tok < 0 or tok > 0xFFFFFFFF:
        return
    buf = _mmap_ensure()
    mask = _mmap_cap - 1
    hdr_sz = _MMAP_HDR.size
    rec_sz = _MMAP_REC.size
    now = _mmap_now_age()
    lim = _mmap_age_limit_hours()
    idx = key & mask
    victim_off = None
    victim_score = None
    for step in range(_MMAP_MAX_PROBE):
        off = hdr_sz + ((idx + step) & mask) * rec_sz
        sk, st, sc, sa = _MMAP_REC.unpack_from(buf, off)
        if sk == 0:
            _MMAP_REC.pack_into(buf, off, key, tok, 1, now)
            return
        if sk == key:
            if lim > 0 and ((now - sa) & 0xFFFF) > lim:
                sc //= 2
            if st == tok:
                _MMAP_REC.pack_into(buf, off, key, tok, min(65535, sc + 1), now)
            elif sc <= 1:
                _MMAP_REC.pack_into(buf, off, key, tok, 1, now)
            else:
                _MMAP_REC.pack_into(buf, off, key, st, sc - 1, sa)
            return
        expired = lim > 0 and ((now - sa) & 0xFFFF) > lim
        score = (0 if expired else 1, sc, -((now - sa) & 0xFFFF))
        if victim_score is None or score < victim_score:
            victim_score = score
            victim_off = off
    if victim_off is not None:
        _MMAP_REC.pack_into(buf, victim_off, key, tok, 1, now)

def _mmap_get(key):
    buf = _mmap_ensure()
    mask = _mmap_cap - 1
    hdr_sz = _MMAP_HDR.size
    rec_sz = _MMAP_REC.size
    now = _mmap_now_age()
    lim = _mmap_age_limit_hours()
    idx = key & mask
    for step in range(_MMAP_MAX_PROBE):
        off = hdr_sz + ((idx + step) & mask) * rec_sz
        sk, st, sc, sa = _MMAP_REC.unpack_from(buf, off)
        if sk == 0:
            return None, 0
        if sk == key:
            if lim > 0 and ((now - sa) & 0xFFFF) > lim and sc <= 1:
                return None, 0
            return st, sc
    return None, 0

def _mmap_chain(seq, draft_length):
    buf = list(seq[-LADDER[0]:])
    out = []
    for _ in range(draft_length):
        hit_tok = None
        for L in LADDER:
            if L < MIN_KEY or len(buf) < L:
                continue
            tok, cnt = _mmap_get(_mmap_hash(L, buf[-L:]))
            if tok is not None:
                if EV and not out and cnt < GATE_MIN:
                    continue
                hit_tok = tok
                break
        if hit_tok is None:
            break
        out.append(hit_tok)
        buf.append(hit_tok)
    return out if len(out) >= MIN_KEY else None

def _ingest(seq, spec=frozenset(), jid=None, base=0, n_total=None):
    """Append-only causal ingest of a job's current token stream from its
    watermark. Idempotent; stream growth is monotone (append-only jobs).
    jid MUST be a stable per-job key (id(job), not id(seq)) — the caller
    rebuilds seq every step; keying on the fresh list re-ingested the whole
    context per token and pinned the decode thread.
    n < w means the id was recycled by a new job: start over.
    base/n_total: seq may be a TAIL slice starting at global index base;
    n_total is the global length. Callers must pass base <= lo - LADDER[0]
    so every needed key/window lies inside the slice."""
    n = len(seq) if n_total is None else n_total
    if jid is None:
        jid = id(seq)
    w = _wm.get(jid, 0)
    if n < w:
        w = 0
    if n == w:
        return
    if MMAP_MODE:
        lo = max(1, w)
        if base:
            lo = max(lo, base + LADDER[0])
        for i in range(lo, n):
            jl = i - base
            tok = int(seq[jl])
            if spec and tok in spec:
                continue
            for L in LADDER:
                if i < L:
                    continue
                key_toks = seq[jl - L:jl]
                if spec and spec.intersection(key_toks):
                    continue
                _mmap_put(_mmap_hash(L, key_toks), tok)
        _wm[jid] = n
        if len(_wm) > 10_000:
            for _wj in list(_wm)[:5_000]:
                _wm.pop(_wj, None)
        return
    lo = max(1, w - LADDER[0] + 1)
    if base:
        lo = max(lo, base + LADDER[0])
    for i in range(lo, n):
        jl = i - base
        if spec and spec.intersection(
                seq[max(0, jl - LADDER[0]):jl + 16]):
            continue
        cont = list(seq[jl:min(jl + 16, n - base)])
        if spec:
            cut = next((j for j, t in enumerate(cont) if t in spec), None)
            if cut is not None:
                del cont[cut:]
        cont = tuple(cont)
        if len(cont) < MIN_KEY:
            continue
        for L in LADDER:
            if i < L:
                continue
            k = tuple(seq[jl - L:jl])
            d = _lad[L]
            if k not in d and len(d) >= MAX_KEYS:
                continue
            e = d.setdefault(k, Counter())
            e[cont] += 1
            if len(e) > ENTRY_CAP * 2:
                # Fan-out guard: prune at 2x cap to the top-ENTRY_CAP by count.
                # tree_spine walks every entry (GS_MODE=tree), so bounding
                # per-key fan-out is what keeps spine time bounded.
                d[k] = Counter(e.most_common(ENTRY_CAP))
    _wm[jid] = n
    if len(_wm) > 10_000:
        # Prune the oldest half by insertion order; a reappearance of an old
        # job id re-ingests harmlessly (counts are statistical).
        for _wj in list(_wm)[:5_000]:
            _wm.pop(_wj, None)

ENTRY_CAP = int(os.environ.get("GS_ENTRY_CAP", "64"))  # max distinct continuations per ladder key
AGE_SECS = int(os.environ.get("GS_AGE_DAYS", "3")) * 86400  # decay horizon
_CONCAT = os.environ.get("GS_CONCAT", "0") == "1"  # head-prefix + store-tail
_GS_T0 = time.time()  # age reference when no store file exists yet
EV = os.environ.get("GS_EV", "0") == "1"
GATE_MIN = int(os.environ.get("GS_GATE", "2"))

def _lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n

def _ev_chain(entry, draft_length):
    top = entry.most_common(8)
    if sum(c for _, c in top) < GATE_MIN:
        return None
    best, best_score = None, 0
    for cand, _ in top:
        for l in range(1, min(len(cand), draft_length) + 1):
            pref = cand[:l]
            score = 0
            for ci, cnt in top:
                score += cnt * _lcp(pref, ci)
            if score > best_score:
                best_score, best = score, pref
    return list(best) if best else None

def _tree_spine(entry, draft_length):
    """Top-B tree (score = log(count) + beta*depth; with beta<=0 the
    global top-B set is prefix-closed) reduced to its best single
    chain: the spine the engine can verify as one flat draft row.
    Deterministic; ties prefer shorter prefixes."""
    B = max(1, TREE_B)
    beta = min(0.0, TREE_BETA)
    nodes = {}
    for cont, cnt in entry.items():
        for d in range(1, min(len(cont), draft_length) + 1):
            p = cont[:d]
            nodes[p] = nodes.get(p, 0) + cnt
    # str(p) tie-break — raw-key compare could mix int/tuple across
    # pruned-Counter paths. The string
    # compare is total, deterministic, and keeps shorter-prefix priority.
    # Space-bounded top-B heap: identical selection to sorted(key.items())[:B]
    # via the same total order (score desc, str tiebreak); selection cost
    # O(N log N) -> O(N log B), which at wide entry counts dominated
    # the spine's own work.
    _key = lambda p: (math.log(nodes[p]) + beta * len(p), str(p))
    top = set(heapq.nlargest(B, nodes, key=_key))
    spine = []
    for d in range(1, draft_length + 1):
        cands = [p for p in top if len(p) == d and tuple(p[:d - 1]) == tuple(spine)]
        if not cands:
            break
        spine = list(min(cands, key=lambda p: (-nodes[p], p)))
    return spine or None

def propose_tree(seq, draft_length, budget=15):
    """Tree proposal: top-B chains from the deepest ladder hit, deduplicated
    into DFS pre-order nodes. Returns None or dict(nodes=[tok...], parent=[i...],
    depth=[i...], columns=[(start,end)...] per-parent-col) with len(nodes)<=budget.
    budget=1 -> EXACTLY the single chain propose() returns.
    Pure data."""
    if budget < 1:
        return None
    chains = _propose_chains(seq, draft_length, budget if budget > 1 else 1)
    if not chains:
        return None
    if budget == 1:
        c = chains[0]
        return {"nodes": list(c), "parent": [-1] + list(range(len(c) - 1)),
                "depth": list(range(len(c)))}
    root = []
    trie = {}  # prefix tuple -> None sentinel dict
    nodes, parent, depth = [], [], []
    def ins(prefix_chain):
        cur = trie
        pidx = -1
        for tok in prefix_chain:
            nxt = cur.get(tok)
            if nxt is None:
                nxt = {}
                cur[tok] = nxt
                nodes.append(tok)
                parent.append(pidx)
                depth.append(len(prefix_chain) - prefix_chain.index(prefix_chain[0]) if False else 0)
                pidx = len(nodes) - 1
            else:
                pidx = nxt["_i"] if "_i" in nxt else pidx
            # track node index
            if "_i" not in nxt:
                nxt["_i"] = pidx
            cur = nxt
    nodes, parent, depth = [], [], []
    root_map = {}
    for chain in chains:
        cur = root_map
        pi = -1
        for d, tok in enumerate(chain):
            nxt = cur.get(tok)
            if nxt is None:
                nodes.append(tok)
                parent.append(pi)
                depth.append(d)
                nxt = {"_i": len(nodes) - 1, "_kids": {}}
                cur[tok] = nxt
            cur = nxt["_kids"]
            pi = nxt["_i"]
            if len(nodes) >= budget:
                break
        if len(nodes) >= budget:
            break
    return {"nodes": nodes, "parent": parent, "depth": depth}


def _propose_chains(seq, draft_length, k):
    """Up to k distinct continuation chains for the deepest ladder hit,
    frequency-ordered: no scoring until verify."""
    if MMAP_MODE:
        ch = _mmap_chain(seq, draft_length)
        return [ch] if ch is not None else []
    for L in LADDER:
        if L < MIN_KEY or len(seq) < L:
            continue
        e = _lad[L].get(tuple(seq[-L:]))
        if e:
            conts = [c for c, _ in e.most_common(k)]
            return [list(c[:draft_length]) for c in conts if len(c[:draft_length]) >= MIN_KEY]
    return []


def propose(seq, draft_length):
    if MMAP_MODE:
        ch = _mmap_chain(seq, draft_length)
        if ch is not None:
            _calls["hit"] += 1
            return ch
        _calls["miss"] += 1
        return None
    for L in LADDER:
        if L < MIN_KEY or len(seq) < L:
            continue
        e = _lad[L].get(tuple(seq[-L:]))
        if e:
            if MODE == "tree":
                ch = _tree_spine(e, draft_length)
                if ch and len(ch) >= MIN_KEY:
                    _calls["hit"] += 1
                    return ch
                continue
            if EV:
                ch = _ev_chain(e, draft_length)
                if ch is None:
                    _calls["gate"] += 1
                    continue
                _calls["hit"] += 1
                return ch
            best = e.most_common(1)[0][0]
            if len(best) >= MIN_KEY:
                _calls["hit"] += 1
                return list(best)[:draft_length]
    _calls["miss"] += 1
    return None



_LAST_DUMP_FP = None


def _dump():
    if MMAP_MODE or not STORE_PATH:
        return
    try:
        tmp = STORE_PATH + ".tmp"
        # Chunked dump: snapshotting the WHOLE store under one lock hold
        # stalled decode for minutes as the store grew. One level per lock
        # acquisition, released between levels, so the worst decode stall is
        # one level copy. Pickling stays outside every lock hold; a counter
        # mutated mid-pickle simply fails this cycle (caught), never the
        # thread.
        # Heartbeat guard: an unchanged store dumped on a cadence is a
        # heartbeat, not information. Fingerprint = counters + per-level key
        # totals; O(1)-ish, taken outside any long hold.
        fp = (tuple(sorted(_calls.items())),
              tuple(sorted((L, len(_lad[L])) for L in _lad)))
        global _LAST_DUMP_FP
        try:  # content age IS file age; no fresh-boot amnesty for stale files
            _ref = os.path.getmtime(STORE_PATH)
        except OSError:
            _ref = _GS_T0
        _stale = AGE_SECS > 0 and (time.time() - _ref) > AGE_SECS
        if _LAST_DUMP_FP == fp and os.path.exists(STORE_PATH) and not _stale:
            return
        snap = {"lad": {}}
        BATCH = 5000
        for L in list(_lad):
            lvl = {}
            snap["lad"][L] = lvl
            with _lock:
                keys = list(_lad[L])          # one short hold: refs only
            for s in range(0, len(keys), BATCH):
                with _lock:
                    for k in keys[s:s + BATCH]:
                        c = _lad[L].get(k)
                        if c:
                            lvl[k] = dict(c)
                time.sleep(0.001)              # between batches: decode wins
        # Thread-only dump, never os.fork: forking a CUDA-initialized process
        # stalls the parent and can corrupt the child. Pickle this private
        # snapshot copy on the dumper thread; the batched loop above bounds
        # worst-case lock stalls.
        if _stale:
            # count-aging: snapshot-only decay. Singleton drop-out (1 -> 0) is
            # the forgetting; halved counts land at restart when the file loads.
            # Emits its own log line when it fires.
            _n = 0
            for _lvl in snap["lad"].values():
                for _k in list(_lvl):
                    _c = _lvl[_k]
                    for _tok in list(_c):
                        if _c[_tok] >= 2:
                            _c[_tok] //= 2
                        else:
                            del _c[_tok]
                            _n += 1
                    if not _c:
                        del _lvl[_k]
            print("[GS] count-aging: store older than %dd, counts halved, "
                  "%d singletons dropped" % (AGE_SECS // 86400, _n))
        with open(tmp, "wb") as fh:
            pickle.dump(snap, fh, protocol=4)
        os.replace(tmp, STORE_PATH)
        _LAST_DUMP_FP = fp
    except Exception:
        pass

def _load():
    if MMAP_MODE:
        try:
            _mmap_ensure()
            _ui(f"[GS] mmap store ready (cap={_mmap_cap} -> {_mmap_target_path() or 'anon'})")
        except Exception as ex:
            _ui(f"[GS] mmap load failed: {ex}")
        return
    if STORE_PATH and os.path.exists(STORE_PATH):
        try:
            with open(STORE_PATH, "rb") as f:
                lad = pickle.load(f)["lad"]
            for L in LADDER:
                for k, c in lad.get(str(L), lad.get(L, {})).items():
                    _lad[L].setdefault(tuple(k), Counter()).update(c)
            _ui(f"[GS] loaded store: "
                  f"{ {L: len(d) for L, d in _lad.items()} }")
        except Exception as ex:
            _ui(f"[GS] load failed: {ex}")

def _dumper():
    while True:
        time.sleep(DUMP_SECS)
        with _lock:
            _dump()

def install():
    if not ENABLE:
        return
    import torch
    from exllamav3.generator import job as _job
    orig = _job.Job.get_ngram_draft

    def patched(self, draft_length):
        _calls["calls"] += 1
        if _ACCEP:
            try:
                self.generator.record_draft_stats = True
                if self.draft_stats:
                    _w, _ac = self.draft_stats[-1][1], self.draft_stats[-1][2]
                    _calls["acc_w"] += _w; _calls["acc_a"] += _ac; _calls["acc_n"] += 1
            except Exception:
                _calls["error"] += 1
        try:
            toks = getattr(patched, "_toks", None)
            if toks is None:
                toks = []
                mdl = self.generator.model
                for c in (mdl, getattr(mdl, "cache", None)):
                    if c is None:
                        continue
                    tj = getattr(c, "tokenizer", None)
                    if tj is None:
                        env = getattr(getattr(c, "jinja_env", None),
                                      "template_ctx", None)
                        env = getattr(env, "environment", None) if env else None
                        tj = getattr(env, "tokenizer", None) if env else None
                    if tj is not None and tj not in toks:
                        toks.append(tj)
                patched._toks = toks
            im = -1
            for t in toks:
                for tt in (t, getattr(t, "tokenizer", None)):
                    if tt is None:
                        continue
                    fn = getattr(tt, "convert_tokens_to_ids", None)
                    if fn:
                        try:
                            v = fn("<|im_start|>")
                        except Exception:
                            continue
                        if isinstance(v, int) and v >= 0:
                            im = v; break
                if im >= 0:
                    break
            spec = set()
            for t in toks:
                tt = getattr(t, "tokenizer", t)
                ids = getattr(tt, "all_special_ids", None)
                if ids:
                    spec.update(int(x) for x in ids)
            spec.add(im)
            patched._spec = frozenset(spec)
            t = self.sequences[0].sequence_ids.torch()[0]
            n = int(t.shape[0])
            jid = _job_key(self)
            w = _wm.get(jid, 0)
            if n < w:
                w = 0
            if n == w:
                # no new tokens (rare): propose straight off the tail window
                seq = t[-LADDER[0]:].tolist() if n else []
                with _lock:
                    cand = propose(seq, draft_length) if seq else None
            else:
                lo = max(1, w - LADDER[0] + 1)
                if w:
                    base = max(0, lo - LADDER[0])
                else:
                    base = max(0, n - WINDOW)
                seq = t[base:].tolist()
                with _lock:
                    _ingest(seq, spec, jid=jid, base=base, n_total=n)
                    cand = propose(seq, draft_length)
                    if ENGINE_TREE_T > 0:
                        try:
                            self._gs_tree = propose_tree(
                                seq, draft_length, budget=ENGINE_TREE_T)
                        except Exception:
                            self._gs_tree = None
            if cand:
                _HITFLAG[0] = 1
                row = torch.tensor([cand], dtype=t.dtype, device=t.device)
                U = _union_for(jid)   # drawn exactly once per hit: a second
                _k = ("u" if U else "d") + "_len"   # draw inside the same hit
                _calls[_k + "_n"] += 1   # would anti-lock the alternation
                if U and len(cand) < draft_length:
                    _calls["u_try"] += 1
                    # Complement, not dispatch: store hit but a shorter chain
                    # than the window allows: ask the STOCK session-local
                    # drafter and take the LONGER chain (ties stay with the
                    # store - it has cross-request evidence). Both are greedy
                    # drafts; verify accepts only true prefixes either way.
                    try:
                        loc = orig(self, draft_length)
                        if loc is not None and loc.shape[-1] > row.shape[-1]:
                            _calls["u_win"] += 1
                            _calls[_k] += int(loc.shape[-1])
                            return loc
                    except Exception:
                        pass
                _calls[_k] += len(cand)
                return row
        except Exception as e:
            _calls["error"] += 1
            if _calls["error"] <= 3:
                try:
                    import traceback
                    with open("/tmp/gs_error.log", "a") as fh:
                        fh.write(f"#{_calls['calls']} {type(e).__name__}: {e}\n")
                        fh.write(traceback.format_exc())
                except Exception:
                    pass
        return orig(self, draft_length)   # stock session-local fallback

    _job.Job.get_ngram_draft = patched
    # Hybrid-store ingest/proposal hook (_GS_HYB_V21). Ingest is bounded per
    # call to GS_HYB_INGEST_CAP (default 512) tail tokens; proposals run only
    # on dry steps. Shadow counts hyb_dry/hyb_dryhit measure replay-from-store;
    # the stats printer is time-and-change gated. Modes GS_HYB=0|shadow|1;
    # stock suffix match still runs first and wins unless overridden.
    _HYBM = os.environ.get("GS_HYB", "0")
    if _HYBM != "0" and hasattr(_job.Job, "get_hybrid_draft"):
        _hyb_orig = _job.Job.get_hybrid_draft
        _HYB_MIN = int(os.environ.get("GS_HYB_MIN", "4"))
        _HYB_CAP = int(os.environ.get("GS_HYB_INGEST_CAP", "512"))
        _HYB_SECS = float(os.environ.get("GS_HYB_STATS_SECS", "60"))
        _hyb_last = [None, 0]
        def hyb_patched(self, length):
            res = _hyb_orig(self, length)   # stock suffix match runs FIRST
            try:
                _calls["hyb_calls"] += 1
                t = self.sequences[0].sequence_ids.torch()[0]
                n = int(t.shape[0])
                jid = _job_key(self)
                tail = min(n, _HYB_CAP)     # BOUNDED slice: never O(context)
                base = n - tail
                seq = t[base:].tolist()
                if not hasattr(hyb_patched, "_spec"):
                    spec = set()
                    try:
                        tt = getattr(self, "tokenizer", self)
                        ids = getattr(tt, "all_special_ids", None)
                        if ids:
                            spec.update(int(x) for x in ids)
                    except Exception:
                        pass
                    hyb_patched._spec = frozenset(spec)
                spec = hyb_patched._spec
                ml = res[1] if isinstance(res, tuple) and len(res) > 1 else 0
                dry = ml < _HYB_MIN
                with _lock:
                    _ingest(seq, spec, jid = jid, base = base, n_total = n)
                    if dry:
                        _calls["hyb_dry"] += 1
                        cand = propose(seq, length) if seq else None
                        if cand and len(cand) >= _HYB_MIN:
                            _calls["hyb_dryhit"] += 1
                            if _HYBM != "shadow":
                                _calls["hyb_win"] += 1
                                res = (torch.tensor([cand[:length]], dtype = torch.long),
                                       len(cand[:length]))
                _tot = _calls["hyb_calls"]
                if (_hyb_last[0] is None or time.monotonic() - _hyb_last[0] >= _HYB_SECS) \
                        and _tot != _hyb_last[1]:
                    _hyb_last[0] = time.monotonic(); _hyb_last[1] = _tot
                    _ui("[GS] hybstats " + str(dict(_calls)))
            except Exception:
                _calls["error"] += 1
            return res
        _job.Job.get_hybrid_draft = hyb_patched

    _load()
    atexit.register(_dump)
    import signal as _sig
    def _onterm(_s, _f):
        try:
            _dump()
        except Exception:
            pass
        prev = _sig.getsignal(_sig.SIGTERM)
        if callable(prev):
            prev(_s, _f)          # chain (uvicorn's own graceful shutdown)
        else:
            _sig.signal(_sig.SIGTERM, _sig.SIG_DFL)
            _sig.kill(_sig.os.getpid(), _sig.SIGTERM)  # re-raise default
    try:
        _sig.signal(_sig.SIGTERM, _onterm)
    except ValueError:
        pass  # not main thread - atexit still covers graceful exit
    # Periodic dumps OFF by default: the launcher takes over with kill -9,
    # which never runs the exit hook — the periodic file would be stale
    # anyway. Save happens on any GRACEFUL stop; GS_DUMP_SECS>0 opts back
    # into the periodic thread.
    if DUMP_SECS > 0 and not MMAP_MODE:
        threading.Thread(target=_dumper, daemon=True).start()

    _WATCH_SECS = float(os.environ.get("GS_WATCH_SECS", "300"))
    def _watchdog():
        # The check counts BOTH paths (ngram calls and hyb_calls) and prints one
        # live line per window in which either moved. A total of zero stays
        # silent: an idle boot is not an inert one, so no verdict is printed on
        # a timer.
        _last = 0
        while True:
            time.sleep(_WATCH_SECS)
            tot = _calls["calls"] + _calls.get("hyb_calls", 0)
            if tot and tot != _last:
                _last = tot
                _ui("[GS] watchdog live: " + str(dict(_calls)))
    threading.Thread(target=_watchdog, daemon=True).start()
    _ui("[GS] v3 code loaded")
    _ui(f"[GS] global store installed (ladder {LADDER}, min_key {MIN_KEY}, "
          f"topk {TOPK}, dump {DUMP_SECS}s -> {STORE_PATH or 'off'})")
# ==== MTP-union: MTP x FULL ngram union ====
# draft_mode=mtp bypasses get_ngram_draft, so consult the patched one (store x
# context chains, the full ngram union with ladder + arbitration) on every MTP
# row; if its chain covers the window it takes the row (same length => same
# verify geometry). Verify accepts true prefixes only: a wrong pick wastes
# rows, never text. Kill switch GS_MTP_UNION=off; counters m_try/m_win.
_MTP_UNION = os.environ.get("GS_MTP_UNION", "on")

def _mtp_union_wanted():
    # Policy: a layer that cuts less load than it adds is a tax.
    # The bridge can only win rows in an MTP boot; in an ngram boot the row IS
    # the ngram chain, so consultation never yields a longer chain. Gate to
    # MTP boots (the launcher sets GS_MTP_RIDE).
    return _MTP_UNION == "on" and os.environ.get("GS_MTP_RIDE", "0") == "1"

def _mtp_union_install():
    if not _mtp_union_wanted():
        _ui("[GS] MTP-union idle (ngram boot or GS_MTP_UNION=" + _MTP_UNION +
            "): bridge armed only for MTP boots - ngram rows are the ngram "
            "chain, consultation there is pure tax")
        return
    try:
        from exllamav3.generator import job as _j
    except Exception as e:
        _ui("[GS] MTP-union install FAILED (import): " + repr(e))
        return
    if getattr(_j.Job, "_gs_mtp_union", False):
        return
    _orig_gil = _j.Job.get_input_ids_list

    def _gil(self, draft_tokens=None, idx=0, add_to_cache=False):
        if draft_tokens is not None and len(self.sequences) == 1:
            try:
                w = int(draft_tokens.shape[-1])
                if w > 0:
                    _calls["m_try"] += 1
                    if globals().get("_CONCAT", False):
                        # concat: MTP head PREFIX + store TAIL past w, to engine cap.
                        # Engine-side tree verify keeps output correct; a tail slot is
                        # cheap against the draft length it buys. globals
                        # lookup: bridge body is exec'd into test namespaces lacking the
                        # module global; a bare name there = swallowed NameError = silent passthrough.
                        _cap = max(w, int(getattr(self.generator, "max_draft_tokens", w)))
                        _rf = self.get_ngram_draft(_cap)
                        if _rf is not None and _rf.shape[-1] > w:
                            import torch as _T
                            dt = _T.cat([draft_tokens,
                                         _rf[:, w:_cap].to(dtype=draft_tokens.dtype,
                                                            device=draft_tokens.device)], dim=-1)
                            _calls["c_join"] += 1
                            return _orig_gil(self, dt, idx, add_to_cache)
                    row = self.get_ngram_draft(w)
                    if row is not None and row.shape[-1] >= w:
                        dt = row[:, :w].to(dtype=draft_tokens.dtype,
                                          device=draft_tokens.device)
                        _calls["m_win"] += 1
                        return _orig_gil(self, dt, idx, add_to_cache)
            except Exception:
                pass
        return _orig_gil(self, draft_tokens, idx, add_to_cache)

    _j.Job.get_input_ids_list = _gil
    _j.Job._gs_mtp_union = True
    _ui("[GS] MTP-union v2 ARMED: full ngram union (store x context) replaces "
        "MTP rows when it covers the window (GS_MTP_UNION=off to disable)")

def _mtp_union_later():
    time.sleep(30)
    try:
        _mtp_union_install()
    except Exception as e:
        _ui("[GS] MTP-union install FAILED: " + repr(e))

threading.Thread(target=_mtp_union_later, daemon=True).start()
