"""Lab-style label acquisition for MEDIC repair (lab-labels study, Phase 2).

After ECH the only way to get a labeled flow is to run a known app and record its
traffic. This module turns that into a selection rule over the cached repair pool:

  * A labeled flow is chosen ONLY by its true app ("give me K flows of app c").
    Never by the model's prediction, never as "label a random live flow".
  * A recording session is one cell: one client x one DST_ASN x one day.
    client = SRC_IP, falling back to TLS_JA3 when SRC_IP is missing.
  * Cells are ranked deterministically: most flows first, seeded tie-break.
    Session s of an app uses the s-th ranked cell (distinct cells).
  * If a cell has fewer than the requested flows, widen day -> week, then drop
    the client limit (keep the ASN). If still short, take what exists and log it.
  * No true-label presence gates: an app is skipped only if it has no flows.

Within a cell (at whatever widening level), flows are drawn uniformly at random
with an RNG keyed on (seed, week, app), so configs that differ in one factor see
the same tie-breaks and draws.

Session-limit settings (the 'limits' sweep) and their widening ladders:
  client+asn+day : (client, asn, day) -> (client, asn) -> (asn)
  client+asn     : (client, asn)      -> (asn)
  client         : (client)           -> (all flows of the app)
  none           : (all flows of the app)
Stress modes:
  frozen_client  : the client is fixed to the app's top week-16 cell(s); ladder
                   (client, asn, day) -> (client, asn) -> (client); never drops
                   the client. A session whose client has no flows is missing.
  other_asn      : rows on the app's most common DST_ASN (this week) are excluded.
"""
import numpy as np

LADDERS = {
    'client+asn+day': [('client', 'asn', 'day'), ('client', 'asn'), ('asn',)],
    'client+asn':     [('client', 'asn'), ('asn',)],
    'client':         [('client',), ()],
    'none':           [()],
}
FROZEN_LADDER = [('client', 'asn', 'day'), ('client', 'asn'), ('client',)]


class WeekMeta:
    """Per-week pool metadata, factorized to ints for fast cell grouping."""

    def __init__(self, meta_npz, labels):
        z = np.load(meta_npz)
        assert np.array_equal(z['label'], labels), 'metadata/label misalignment'
        src = z['src_ip'].astype(str)
        ja3 = z['tls_ja3'].astype(str)
        bad = np.isin(src, ['', 'nan', 'None'])
        client = np.where(bad, np.char.add('ja3:', ja3), src)
        self.client_str = client
        self.client_vocab, self.client = np.unique(client, return_inverse=True)
        self.asn = z['dst_asn'].astype(np.int64)
        self.day = z['day'].astype(np.int64)
        self.n_client_fallback = int(bad.sum())
        self.labels = labels
        self.by_class = {}
        order = np.argsort(labels, kind='stable')
        cls, start = np.unique(labels[order], return_index=True)
        bounds = list(start) + [len(order)]
        for i, c in enumerate(cls):
            self.by_class[int(c)] = order[bounds[i]:bounds[i + 1]]

    def fields(self, rows):
        return {'client': self.client[rows], 'asn': self.asn[rows], 'day': self.day[rows]}


def _rank_cells(f, level, rng):
    """Unique cells at `level` ranked by count desc, seeded tie-break.
    Returns (keys [n_cells, len(level)], counts)."""
    if not level:
        return np.zeros((1, 0), np.int64), np.array([len(f['asn'])])
    keys = np.stack([f[k] for k in level], axis=1)
    uniq, counts = np.unique(keys, axis=0, return_counts=True)
    tie = rng.permutation(len(uniq))
    order = np.lexsort((tie, -counts))
    return uniq[order], counts[order]


def _match(f, level, anchor):
    m = np.ones(len(f['asn']), bool)
    for j, k in enumerate(level):
        m &= f[k] == anchor[k]
    return m


def record_app(meta, c, n_flows, n_sessions, limits, rng, stress=None,
               frozen_anchors=None):
    """Record `n_flows` labeled flows of app c over `n_sessions` sessions.

    Returns (rows, log) where rows index the week's pool and log holds per-session
    outcomes: requested, obtained, level (0 = strictest cell), short, missing.
    """
    log = {'sessions': [], 'no_flows': False, 'excluded_top_asn': None}
    pool = meta.by_class.get(int(c))
    if pool is None or len(pool) == 0 or n_flows <= 0 or n_sessions <= 0:
        log['no_flows'] = pool is None or len(pool) == 0
        return np.empty(0, np.int64), log
    f = meta.fields(pool)
    avail = np.ones(len(pool), bool)

    if stress == 'other_asn':
        asns, cnt = np.unique(f['asn'], return_counts=True)
        top = asns[np.lexsort((rng.permutation(len(asns)), -cnt))[0]]
        avail &= f['asn'] != top
        log['excluded_top_asn'] = int(top)

    per = [n_flows // n_sessions + (1 if s < n_flows % n_sessions else 0)
           for s in range(n_sessions)]

    # anchors: one strictest-level cell per session
    if stress == 'frozen_client':
        ladder = FROZEN_LADDER
        anchors = []
        for a in (frozen_anchors or [])[:n_sessions]:
            m = (f['client'] == a['client']) & avail
            if not m.any():
                anchors.append(None)
                continue
            m2 = m & (f['asn'] == a['asn'])
            if m2.any():
                days, dc = np.unique(f['day'][m2], return_counts=True)
                day = days[np.lexsort((rng.permutation(len(days)), -dc))[0]]
                anchors.append({'client': a['client'], 'asn': a['asn'], 'day': day})
            else:   # client present on other ASNs only: start at the client level
                anchors.append({'client': a['client'], 'asn': None, 'day': None,
                                'start': 2})
        anchors += [None] * (n_sessions - len(anchors))
    else:
        ladder = LADDERS[limits]
        if not avail.any():
            anchors = [None] * n_sessions
        elif not ladder[0]:            # no limits: every session draws from the whole app
            anchors = [{} for _ in range(n_sessions)]
        else:
            sub = {k: v[avail] for k, v in f.items()}
            keys, _ = _rank_cells(sub, ladder[0], rng)
            anchors = [({k: keys[s][j] for j, k in enumerate(ladder[0])}
                        if s < len(keys) else None) for s in range(n_sessions)]

    rows = []
    for s, a in enumerate(anchors):
        want = per[s]
        if want <= 0:
            continue
        if a is None:
            log['sessions'].append(dict(requested=want, obtained=0, level=-1,
                                        short=True, missing=True))
            continue
        start = a.get('start', 0)
        took, lvl = np.empty(0, np.int64), start
        for lvl in range(start, len(ladder)):
            m = avail & _match(f, ladder[lvl], a)
            cand = np.where(m)[0]
            if len(cand) >= want or lvl == len(ladder) - 1:
                take = min(want, len(cand))
                took = cand[rng.choice(len(cand), take, replace=False)] if take else cand[:0]
                break
        avail[took] = False
        rows.append(pool[took])
        log['sessions'].append(dict(requested=want, obtained=int(len(took)),
                                    level=int(lvl), short=bool(len(took) < want),
                                    missing=False))
    rows = np.concatenate(rows) if rows else np.empty(0, np.int64)
    return rows, log


def frozen_anchors_for(meta16, c, n_sessions, rng):
    """Top week-16 (client, asn) cells of app c, as client STRINGS + asn."""
    pool = meta16.by_class.get(int(c))
    if pool is None or len(pool) == 0:
        return []
    f = meta16.fields(pool)
    keys, _ = _rank_cells(f, ('client', 'asn'), rng)
    return [{'client_str': meta16.client_vocab[k[0]], 'asn': int(k[1])}
            for k in keys[:n_sessions]]


def localize_anchors(anchors, meta):
    """Map week-16 client strings to this week's client codes (absent -> None)."""
    out = []
    for a in anchors:
        i = np.searchsorted(meta.client_vocab, a['client_str'])
        if i < len(meta.client_vocab) and meta.client_vocab[i] == a['client_str']:
            out.append({'client': i, 'asn': a['asn']})
        else:
            out.append({'client': -1, 'asn': a['asn']})     # matches no row
    return out


def allocate(total, weights, apps):
    """Largest-remainder split of `total` over `apps` proportional to weights[apps].
    Equal split if all weights are zero."""
    apps = np.asarray(apps, np.int64)
    n = np.zeros(len(apps), np.int64)
    if total <= 0 or len(apps) == 0:
        return n
    w = np.clip(np.asarray(weights, np.float64)[apps], 0, None)
    if w.sum() <= 0:
        w = np.ones(len(apps))
    exact = w / w.sum() * total
    n = np.floor(exact).astype(np.int64)
    rem = int(total - n.sum())
    if rem > 0:
        n[np.argsort(-(exact - n), kind='stable')[:rem]] += 1
    return n
