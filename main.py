import os
import sys

sys.setrecursionlimit(10000)


def clique_cover(n, adj):
    """Minimum vertex cover = n - maximum clique of the complement graph.
    Tomita-style branch and bound with greedy coloring bound, bitset ints."""
    full = (1 << n) - 1
    comp = [full ^ adj[i] ^ (1 << i) for i in range(n)]
    # greedy initial clique (max complement degree first)
    cand = full
    best = 0
    while cand:
        mm = cand
        bv = -1
        bd = -1
        while mm:
            lsb = mm & -mm
            v = lsb.bit_length() - 1
            mm ^= lsb
            d = (comp[v] & cand).bit_count()
            if d > bd:
                bd = d
                bv = v
        best += 1
        cand &= comp[bv]
    best = [best]

    def expand(P, depth):
        order = []
        colors = []
        uncolored = P
        color = 0
        while uncolored:
            color += 1
            avail = uncolored
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                order.append(v)
                colors.append(color)
                uncolored &= ~lsb
                avail &= ~lsb
                avail &= ~comp[v]
        for i in range(len(order) - 1, -1, -1):
            if depth + colors[i] <= best[0]:
                return
            v = order[i]
            new_p = P & comp[v]
            if new_p:
                expand(new_p, depth + 1)
            elif depth + 1 > best[0]:
                best[0] = depth + 1
            P &= ~(1 << v)

    expand(full, 0)
    return n - best[0]


def decision_cover(n, adj):
    """Branch-and-reduce decision search, fastest on very sparse graphs:
    degree-0/1 reductions, matching lower bound, component splitting,
    branch take-v vs take-all-neighbors, memoized."""
    def matching_lb(vs):
        c = 0
        m = vs
        while m:
            lsb = m & -m
            u = lsb.bit_length() - 1
            m ^= lsb
            nb = adj[u] & m
            if nb:
                m ^= nb & -nb
                c += 1
        return c

    def greedy_ub(vs):
        c = 0
        m = vs
        while True:
            best = -1
            bd = 0
            mm = m
            while mm:
                lsb = mm & -mm
                u = lsb.bit_length() - 1
                mm ^= lsb
                d = (adj[u] & m).bit_count()
                if d > bd:
                    bd = d
                    best = u
            if bd == 0:
                return c
            c += 1
            m &= ~(1 << best)

    cache = {}

    def solve(vs, k):
        while True:
            if k < 0:
                return False
            mm = vs
            action = 0
            while mm:
                lsb = mm & -mm
                u = lsb.bit_length() - 1
                mm ^= lsb
                nb = adj[u] & vs
                if not nb:
                    vs &= ~lsb
                    continue
                if nb & (nb - 1) == 0:
                    action = nb
                    break
            if action:
                vs &= ~action
                k -= 1
                continue
            break
        if not vs:
            return True
        if k <= 0:
            return False
        key = (vs, k)
        r = cache.get(key)
        if r is not None:
            return r
        first = (vs & -vs).bit_length() - 1
        comp = 1 << first
        stack = [first]
        while stack:
            u = stack.pop()
            nb = adj[u] & vs & ~comp
            while nb:
                lsb = nb & -nb
                v = lsb.bit_length() - 1
                nb ^= lsb
                comp |= lsb
                stack.append(v)
        if comp != vs:
            rest = vs & ~comp
            lb1 = matching_lb(comp)
            ub1 = greedy_ub(comp)
            lb2 = matching_lb(rest)
            res = False
            for k1 in range(lb1, min(ub1, k - lb2) + 1):
                if solve(comp, k1) and solve(rest, k - k1):
                    res = True
                    break
            cache[key] = res
            return res
        if matching_lb(vs) > k:
            cache[key] = False
            return False
        mm = vs
        best = -1
        bd = -1
        while mm:
            lsb = mm & -mm
            u = lsb.bit_length() - 1
            mm ^= lsb
            d = (adj[u] & vs).bit_count()
            if d > bd:
                bd = d
                best = u
        res = solve(vs & ~(1 << best), k - 1) or solve(
            vs & ~(adj[best] & vs), k - bd
        )
        cache[key] = res
        return res

    full = (1 << n) - 1
    lb = matching_lb(full)
    ub = greedy_ub(full)
    for k in range(lb, ub):
        if solve(full, k):
            return k
    return ub


def solve_batch(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    t = nums[0]
    pos = 1
    out = []
    for _ in range(t):
        n = nums[pos]
        m = nums[pos + 1]
        assert 1 <= n <= 40 and m >= 0
        pos += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[pos]
            v = nums[pos + 1]
            pos += 2
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        if m == 0:
            out.append("0")
        elif m * 5 < n * 7:  # average degree < 2.8: sparse branch-and-reduce
            out.append(str(decision_cover(n, adj)))
        else:
            out.append(str(clique_cover(n, adj)))
    return "\n".join(out) + "\n"


def main():
    if os.path.isdir("/input"):
        names = [x for x in os.listdir("/input") if x.endswith(".in")]
        if names:
            os.makedirs("/output", exist_ok=True)
            for name in names:
                with open("/input/" + name, "rb") as f:
                    data = f.read()
                with open("/output/" + name[:-3] + ".out", "w") as f:
                    f.write(solve_batch(data))
            return
    sys.stdout.write(solve_batch(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
