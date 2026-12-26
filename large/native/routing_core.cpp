#include "batch.hpp"
Tree repair(const Points &p, Tree t, int rounds, int width, Stats &stats) {
  double cap = Eval(p, t).m.r;
  constexpr double w = 0;

  int n = p.size();
  for (int pass = 0; pass < rounds; pass++) {
    stats.rounds++;
    Eval a(p, t);
    double old = a.m.cost(w);
    vector<double> pre(n + 1), post(n + 1), sub(n);
    for (int j = 0; j < n; j++) {
      int u = a.order[j];
      sub[u] = a.s[u].d;
      pre[j + 1] = max(pre[j], sub[u]);
    }
    for (int j = n - 1; j >= 0; j--) {
      int u = a.order[j];
      post[j] = max(post[j + 1], a.s[u].d);
      sub[a.par[u]] = max(sub[a.par[u]], sub[u]);
    }
    Box b{p[0], p[0]};
    for (auto z : p)
      for (int i : {0, 1})
        b.put(i, z[i]);
    int res = ceil(sqrt(n));
    vector<I> grid(res * res);
    auto cell = [&](int i, int k) {
      return min(res - 1, int((p[i][k] - b.lo[k]) * res /
                              max(1e-20, b.hi[k] - b.lo[k])));
    };

    for (int i = 0; i < n; i++) {
      auto &g = grid[cell(i, 0) * res + cell(i, 1)];
      if (g.size() < 4)
        g.push_back(i);
      else {
        int worst = 0;
        for (int k = 1; k < 4; k++)
          if (a.s[g[k]].d > a.s[g[worst]].d)
            worst = k;
        if (a.s[i].d < a.s[g[worst]].d)
          g[worst] = i;
      }
    }
    struct Trial {
      double gain;
      int v, u, idx, x, y;
    };
    vector<Trial> trials;
    trials.reserve(n);
    // Endpoint extrema after deletion, one scan of all incident lists.
    vector<array<array<double, 2>, 2>> low(n), high(n);
    for (int i = 0; i < n; i++)
      for (int k : {0, 1})
        low[i][k] = high[i][k] = {p[i][k], p[i][k]};
    for (auto [i, j] : t)
      for (int k : {0, 1}) {
        int u = k ? i : j;
        double x = p[k ? j : i][k];
        auto &l = low[u][k], &h = high[u][k];
        if (x < l[1]) {
          l[1] = x;
          if (x < l[0])
            swap(l[0], l[1]);
        }
        if (x > h[1]) {
          h[1] = x;
          if (x > h[0])
            swap(h[0], h[1]);
        }
      }
    for (int v = 1; v < n; v++) {
      int l = a.tin[v], r = l + a.sz[v], idx = a.edge[v];
      auto [i, j] = t[idx];
      Box bi = a.box[i], bj = a.box[j];
      double dl = 0;
      for (int k : {0, 1}) {
        int u = k ? i : j;
        auto &q = k ? bi : bj;
        double x = p[k ? j : i][k];
        double before = q.hi[k] - q.lo[k];
        if (q.lo[k] == x)
          q.lo[k] = low[u][k][1];
        if (q.hi[k] == x)
          q.hi[k] = high[u][k][1];
        dl += q.hi[k] - q.lo[k] - before;
      }
      auto box = [&](int u) { return u == i ? bi : (u == j ? bj : a.box[u]); };
      double outside = max(pre[l], post[r]);
      Trial best{0};
      auto test = [&](int u) {
        if (u < 0 || (a.tin[u] >= l && a.tin[u] < r))
          return;
        for (int k : {0, 1}) {
          int x = k ? u : v, y = k ? v : u;
          if (x == i && y == j)
            continue;
          double L =
              a.m.l + dl + box(x).put(1, p[y][1]) + box(y).put(0, p[x][0]);

          if (old - L <= best.gain + 1e-10)
            continue;
          double d = step(p[u], p[v], k, a.s[u]).d;
          if (d > cap + 1e-10 || d + sub[v] - a.s[v].d > cap + 1e-10)
            continue;
          best = {old - L, v, u, idx, x, y};
        }
      };
      test(0);
      test(a.par[v]);
      int x = cell(v, 0), y = cell(v, 1);
      for (int q = max(0, x - 1); q <= min(res - 1, x + 1); q++)
        for (int z = max(0, y - 1); z <= min(res - 1, y + 1); z++)
          for (int u : grid[q * res + z])
            test(u);
      if (best.gain > 0)
        trials.push_back(best);
    }

    if (trials.empty())
      break;
    // Fixed number of gain buckets, linear in n.
    array<I, 128> buckets;
    double peak = 0;
    for (auto &z : trials)
      peak = max(peak, z.gain);
    for (int i = 0; i < trials.size(); i++)
      buckets[min(127, int(127 * trials[i].gain / peak))].push_back(i);
    vector<Trial> picks;
    vector<char> locked(n, 0);
    auto under = [&](int v, int u) {
      return a.tin[v] <= a.tin[u] && a.tin[u] < a.tin[v] + a.sz[v];
    };
    for (int k = 127; k >= 0 && picks.size() < width; k--) {
      for (int idx : buckets[k]) {
        auto z = trials[idx];
        if (locked[z.u] || locked[z.v] || locked[a.par[z.v]])
          continue;
        bool ok = true;
        for (auto &q : picks)
          if (under(q.v, z.v) || under(z.v, q.v) || under(q.v, z.u) ||
              under(z.v, q.u)) {
            ok = false;
            break;
          }
        if (!ok)
          continue;
        picks.push_back(z);
        locked[z.u] = locked[z.v] = locked[a.par[z.v]] = 1;
        if (picks.size() >= width)
          break;
      }
    }
    auto commit = [&](int lo, int hi) {
      Tree tmp = t;
      for (int j = lo; j < hi; j++) {
        auto z = picks[j];
        tmp[z.idx] = {z.x, z.y};
      }
      auto m = Eval(p, tmp).m;
      if (m.r <= cap + 1e-10 && m.l < old - 1e-10) {
        t.swap(tmp);
        stats.changes += hi - lo;
        return true;
      }
      return false;
    };
    if (commit(0, picks.size()))
      continue;
    stats.fallback++;
    bool done = false;
    for (int i = 0; i < min(8, int(picks.size())); i++)
      if (commit(i, i + 1)) {
        done = true;
        break;
      }
    if (!done)
      break;
  }
  return t;
}
PYBIND11_MODULE(routing_core, m) { bind_pass(m, "run", repair); }
