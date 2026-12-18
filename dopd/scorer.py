import torch
import torch.nn.functional as F


@torch.no_grad()
def score(m, cache, seq, pos, jobs, pad, limit, temp, cap):
    from transformers.cache_utils import DynamicCache
    out = [None] * len(jobs)
    groups = {}
    for ji, j in enumerate(jobs):
        bp, _, bt, pl, fs, fe = j
        ss, se = max(fs - 1, 0), max(fe - 1, 0)
        bt = torch.as_tensor(bt, dtype=torch.long, device=seq.device)
        if se <= ss:
            out[ji] = torch.zeros(bt.numel(), device=seq.device)
            continue
        if not 0 <= pl <= bp <= ss or se >= seq.numel() or pl > cache.get_seq_length():
            raise ValueError('invalid scoring span')
        k = ss - pl
        out[ji] = torch.empty(bt.numel(), device=seq.device, dtype=torch.float32)
        q = groups.setdefault(k, [])
        for bi, v in enumerate(bt):
            q.append((se - pl, pl, ji, bi, bp, se, v))
    bpt = 0 if not cache.get_seq_length() else sum((k[0, :, :1].numel() + v[0, :, :1].numel()) * k.element_size() for k, v in cache)
    for off, a in groups.items():
        a.sort(key=lambda x: (x[0], x[1]), reverse=True)
        i = 0
        while i < len(a):
            e = min(i + limit, len(a))
            mp = max(v[1] for v in a[i:e])
            if bpt and mp:
                e = min(e, i + max(1, cap // (bpt * mp)))
            x = a[i:e]
            i = e
            n, mp, ms = len(x), max(v[1] for v in x), max(v[0] for v in x)
            ids = torch.full((n, ms), pad, dtype=torch.long, device=seq.device)
            ps = torch.zeros_like(ids)
            pm = torch.zeros((n, mp), dtype=torch.bool, device=seq.device)
            ti = torch.zeros((n, ms - off), dtype=torch.long, device=seq.device)
            tm = torch.zeros_like(ti, dtype=torch.bool)
            runs = []
            s = 0
            while s < n:
                sl, pl, ji, _, bp, se, _ = x[s]
                u = s + 1
                while u < n and x[u][2] == ji:
                    u += 1
                ids[s:u, :sl] = seq[pl:se]
                ps[s:u, :sl] = pos[pl:se]
                ids[s:u, bp - pl] = torch.stack([v[6] for v in x[s:u]])
                if pl:
                    pm[s:u, mp - pl:] = seq[:pl].ne(pad)
                t = seq[pl + off + 1:se + 1]
                ti[s:u, :t.numel()] = t
                tm[s:u, :t.numel()] = t.ne(pad)
                runs.append((u - s, pl))
                s = u
            if mp:
                layers = []
                for k, v in cache:
                    ks, vs = [], []
                    for rn, pl in runs:
                        qk, qv = k[:, :, :pl], v[:, :, :pl]
                        if pl < mp:
                            qk, qv = F.pad(qk, (0, 0, mp - pl, 0)), F.pad(qv, (0, 0, mp - pl, 0))
                        ks.append(qk.expand(rn, -1, -1, -1))
                        vs.append(qv.expand(rn, -1, -1, -1))
                    layers.append((torch.cat(ks), torch.cat(vs)))
                bc = DynamicCache.from_legacy_cache(tuple(layers))
            else:
                bc = DynamicCache()
            am = torch.cat([pm, ids.ne(pad)], 1)
            cp = torch.arange(mp, mp + ms, device=seq.device)
            lp = torch.arange(off, ms, device=seq.device)
            l = m(input_ids=ids, attention_mask=am, position_ids=ps, cache_position=cp, past_key_values=bc, use_cache=True, logits_to_keep=lp).logits.float() / temp
            y = l.gather(-1, ti.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(l, -1)
            y = torch.where(tm, y, torch.zeros_like(y)).sum(-1)
            for ri, v in enumerate(x):
                out[v[2]][v[3]] = y[ri]
    return out
