#include "batch.hpp"
// Search for shorter source paths under a bounded wirelength increase.
struct PathConfig {
  double radius, length, gap, penalty;
  int trials;
  bool expand, ties;
};
Tree shorten(PathConfig cfg, const Points &p, Tree t, int rounds, int width,
             Stats &stats) {
  double D = 0;
  for (auto z : p)
    D = max(D, taxi(z, p[0]));
  double target = D * cfg.radius, cap = Eval(p, t).m.l * cfg.length;
  for (int iter = 0; iter < rounds; iter++) {
    Eval a(p, t);
    if (a.m.r <= target)
      break;
    int tip = 0;
    for (int u : a.order)
      if (a.s[u].d > a.s[tip].d)
        tip = u;
    I path;
    for (int u = tip; u; u = a.par[u])
      path.push_back(u);
    vector<tuple<double, int, int, int>> cand;
    for (int i = 0; i < min(width, int(path.size())); i++) {
      int u = path[i * path.size() / min(width, int(path.size()))];
      double best = -1e99;
      int v = -1, orient = 0;
      for (int b : a.order) {
        if (a.tin[b] >= a.tin[u] && a.tin[b] < a.tin[u] + a.sz[u])
          continue;
        double gap = taxi(p[u], p[b]) - taxi(p[u], p[a.par[u]]);
        if (gap > cap - a.m.l + .04 * D)
          continue;
        for (int h = 0; h < 2; h++) {
          double gain = a.s[u].d - step(p[b], p[u], h, a.s[b]).d;
          if (gain < 1e-7)
            continue;
          double merit =
              min(gain, a.m.r - target) - cfg.gap * max(0., gap) + .08 * gain;
          if (merit > best) {
            best = merit;
            v = b;
            orient = h;
          }
          if (cfg.expand && gap < cap - a.m.l + .015 * D)
            cand.emplace_back(-merit, u, b, h);
        }
      }
      if (v >= 0)
        cand.emplace_back(-best, u, v, orient);
    }
    sort(cand.begin(), cand.end());
    double best = 0;
    Tree pick;
    for (int i = 0; i < min(cfg.trials, int(cand.size())); i++) {
      auto [_, u, v, h] = cand[i];
      Tree next = t;
      next[a.edge[u]] = h ? E{v, u} : E{u, v};
      Eval trial(p, next);
      Metric m = trial.m;
      if (m.l > cap || (cfg.ties ? m.r > a.m.r + 1e-10 : m.r >= a.m.r - 1e-10))
        continue;
      double merit = a.m.r - max(m.r, target) +
                     (cfg.ties ? 0.2 * (a.m.r - trial.s[tip].d) : 0.) -
                     cfg.penalty * (m.l - a.m.l);
      if (merit > best) {
        best = merit;
        pick = move(next);
      }
    }
    if (pick.empty())
      break;
    t = move(pick);
    stats.changes++;
  }
  return t;
}
Tree shift(bool wide, const Points &p, Tree t, int rounds, int width,
           Stats &stats) {
  double cap = Eval(p, t).m.r * (wide ? 1.012 : 1.0);
  const int limit = wide ? 12 : 4;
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
      if (g.size() < limit)
        g.push_back(i);
      else {
        int worst = 0;
        for (int k = 1; k < limit; k++)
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
      if (a.sz[v] > (wide ? 48 : 12))
        continue;
      for (int pivot = l; pivot < r; pivot++) {
        int w = a.order[pivot];
        auto test = [&](int u) {
          if (u < 0 || (a.tin[u] >= l && a.tin[u] < r))
            return;
          for (int k : {0, 1}) {
            int x = k ? u : w, y = k ? w : u;
            if (x == i && y == j)
              continue;
            double L =
                a.m.l + dl + box(x).put(1, p[y][1]) + box(y).put(0, p[x][0]);

            if (old - L <= best.gain + 1e-10)
              continue;
            State start = step(p[u], p[w], k, a.s[u]);
            if (start.d > cap + 1e-10)
              continue;
            auto feasible = [&](auto &&self, int h, int prev,
                                State state) -> bool {
              for (auto [other, edge] : a.adj[h]) {
                if (other == prev || edge == idx)
                  continue;
                auto z = step(p[h], p[other], t[edge].first == h, state);
                if (z.d > cap + 1e-10 || !self(self, other, h, z))
                  return false;
              }
              return true;
            };
            if (!feasible(feasible, w, -1, start))
              continue;
            best = {old - L, v, u, idx, x, y};
          }
        };
        test(0);
        test(a.par[v]);
        int x = cell(w, 0), y = cell(w, 1);
        for (int q = max(0, x - 1); q <= min(res - 1, x + 1); q++)
          for (int z = max(0, y - 1); z <= min(res - 1, y + 1); z++)
            for (int u : grid[q * res + z])
              test(u);
      }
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
Tree bridge(bool wide, const Points &p, Tree t, int rounds, int width,
            Stats &stats) {
  double D = 0;
  for (auto z : p)
    D = max(D, taxi(z, p[0]));
  const double budgets[] = {1.155, 1.116, 1.091, 1.075, 1.060,
                            1.048, 1.042, 1.034, 1.025, 1.011};
  int n = p.size();
  const double extended[] = {1.155, 1.15,  1.112, 1.075, 1.060,
                             1.048, 1.042, 1.034, 1.025, 1.0005};
  double target = D * (wide ? extended : budgets)[width];
  const int cuts_limit = wide ? 55 : 32, sample = wide ? 66 : 24;
  double cap = max(target, Eval(p, t).m.r);
  for (int pass = 0; pass < rounds; pass++) {
    Eval a(p, t);
    vector<pair<double, int>> cuts;
    for (int v = 1; v < n; v++) {
      auto [i, j] = t[a.edge[v]];
      cuts.emplace_back(-taxi(p[i], p[j]), v);
    }
    partial_sort(cuts.begin(), cuts.begin() + min(cuts_limit, n - 1),
                 cuts.end());
    struct Try {
      double gain;
      int idx, x, y;
    };
    vector<Try> trials;
    for (int z = 0; z < min(cuts_limit, n - 1); z++) {
      int v = cuts[z].second, idx = a.edge[v], l = a.tin[v], r = l + a.sz[v];
      auto [i, j] = t[idx];
      Box bi{p[i], p[i]}, bj{p[j], p[j]};
      for (auto [u, e] : a.adj[i])
        if (e != idx && t[e].first == i)
          bi.put(1, p[u][1]);
      for (auto [u, e] : a.adj[j])
        if (e != idx && t[e].second == j)
          bj.put(0, p[u][0]);
      double saved = a.box[i].hi[1] - a.box[i].lo[1] + a.box[j].hi[0] -
                     a.box[j].lo[0] - bi.hi[1] + bi.lo[1] - bj.hi[0] + bj.lo[0];
      if (saved < 1e-7)
        continue;
      auto box = [&](int u) { return u == i ? bi : (u == j ? bj : a.box[u]); };
      Try best{0, 0, 0, 0};
      int tested = 0;
      for (int h = 0; h < min(sample, r - l); h++) {
        int w = a.order[l + h * (r - l) / min(sample, r - l)];
        for (int u : a.order) {
          if (a.tin[u] >= l && a.tin[u] < r)
            continue;
          if (taxi(p[u], p[w]) > saved + .09 * D)
            continue;
          for (int k : {0, 1}) {
            int x = k ? u : w, y = k ? w : u;
            double gain =
                saved - box(x).put(1, p[y][1]) - box(y).put(0, p[x][0]);
            if (gain < best.gain + 1e-8)
              continue;
            State st = step(p[u], p[w], k, a.s[u]);
            if (st.d > cap || ++tested > 32)
              continue;
            auto ok = [&](auto &&self, int b, int prev, State s) -> bool {
              for (auto [c, e] : a.adj[b])
                if (c != prev && e != idx) {
                  State next = step(p[b], p[c], t[e].first == b, s);
                  if (next.d > cap || !self(self, c, b, next))
                    return false;
                }
              return true;
            };
            if (ok(ok, w, -1, st))
              best = {gain, idx, x, y};
          }
        }
      }
      if (best.gain > 0)
        trials.push_back(best);
    }
    if (trials.empty())
      break;
    auto best = *max_element(trials.begin(), trials.end(),
                             [](Try a, Try b) { return a.gain < b.gain; });
    t[best.idx] = {best.x, best.y};
    stats.changes++;
  }
  return t;
}

PYBIND11_MODULE(enhance, m) {
  auto add_path = [&](const char *name, PathConfig cfg) {
    bind_pass(
        m, name,
        [=](const Points &p, Tree t, int rounds, int width, Stats &stats) {
          return shorten(cfg, p, move(t), rounds, width, stats);
        });
  };
  add_path("guard", {1.035, 1.012, .38, .22, 6, false, false});
  add_path("strong", {1.045, 1.018, .14, .07, 12, false, false});
  add_path("rescue", {1.045, 1.026, .62, .01, 60, true, false});
  add_path("deep", {1.031, 1.05, .62, .01, 140, true, false});
  add_path("tie", {1.031, 1.05, .62, .004, 140, true, true});
  add_path("end", {1.0004, 1.019, .07, .01, 18, true, false});
  for (bool wide : {false, true}) {
    bind_pass(m, wide ? "wide" : "shift",
              [=](const Points &p, Tree t, int rounds, int width, Stats &s) {
                return shift(wide, p, move(t), rounds, width, s);
              });
    bind_pass(
        m, wide ? "extended_bridge" : "bridge",
        [=](const Points &p, Tree t, int rounds, int j, Stats &s) {
          return bridge(wide, p, move(t), rounds, j, s);
        },
        true);
  }
}
