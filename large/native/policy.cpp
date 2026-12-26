#include "tree.hpp"
struct Group {
  I ids, parents, entries, rows;
  int bin = -1;
};
struct Case {
  int net;
  vector<Group> g;
};
uint32_t spread(uint32_t x) {
  x = (x | x << 8) & 0xff00ff;
  x = (x | x << 4) & 0xf0f0f0f;
  x = (x | x << 2) & 0x33333333;
  return (x | x << 1) & 0x55555555;
}
void split(const Points &p, I ids, int bin, int depth, int B,
           vector<Group> &out) {
  if (ids.size() <= B) {
    out.push_back({ids, {}, {}, {}, bin});
    return;
  }
  Box b{p[ids[0]], p[ids[0]]};
  for (int u : ids)
    for (int a : {0, 1})
      b.put(a, p[u][a]);
  int a = b.hi[1] - b.lo[1] > b.hi[0] - b.lo[0];
  if (depth < 3 && b.hi[a] > b.lo[a]) {
    I l, r;
    for (int u : ids)
      (p[u][a] < (b.hi[a] + b.lo[a]) / 2 ? l : r).push_back(u);
    if (l.size() && r.size()) {
      split(p, l, bin, depth + 1, B, out);
      split(p, r, bin, depth + 1, B, out);
      return;
    }
  }
  auto key = [&](int u) {
    auto z = [&](int i) {
      return spread(uint32_t((p[u][i] - b.lo[i]) /
                             max(1e-24, b.hi[i] - b.lo[i]) * 65535));
    };
    return z(0) | (z(1) << 1);
  };
  stable_sort(ids.begin(), ids.end(),
              [&](int a, int b) { return key(a) < key(b); });
  int k = (ids.size() + B - 1) / B;
  for (int j = 0; j < k; j++)
    out.push_back({I(ids.begin() + j * ids.size() / k,
                     ids.begin() + (j + 1) * ids.size() / k),
                   {},
                   {},
                   {},
                   bin});
}
Case partition(const Points &p, int id, int angle, int K, int entries, int B,
               int drop) {
  int n = p.size();
  double mx = 0;
  for (auto z : p)
    mx = max(mx, taxi(z, p[0]));
  int L = clamp(int(nearbyint(log2(1 + floor(n * M_PI * mx * mx / 120)))), 1,
                int(ceil(log2(1 + n / 30.))));
  L = max(1, L - drop);
  double r = (mx ? mx : 1) / sqrt((1 << L) - 1);
  int M = 4 * ((1 << L) - 1);
  vector<I> bins(M), near(M), by(M);
  I anc(M, -1);
  for (int i = 1; i < n; i++) {
    double d = taxi(p[i], p[0]) / r;
    int l = clamp(int(ceil(log2(1 + d * d))), 1, L), w = 4 << (l - 1);
    double t = atan2(p[i][1] - p[0][1], p[i][0] - p[0][0]) - angle * M_PI / 18;
    if (t < 0)
      t += 2 * M_PI;
    bins[w - 4 + min(w - 1, int(t * w / (2 * M_PI)))].push_back(i);
  }
  vector<Group> tmp;
  for (int l = 0; l < L; l++) {
    int w = 4 << l;
    I ring;
    for (int j = w - 4; j < 2 * w - 4; j++) {
      if (l) {
        int a = (j - 4) / 2;
        anc[j] = bins[a].empty() ? anc[a] : a;
      }
      if (!bins[j].empty()) {
        ring.push_back(j);
        split(p, bins[j], j, 0, B, tmp);
      }
    }
    int m = ring.size();
    for (int j = 0; j < m; j++)
      near[ring[j]] = {ring[(j + m - 1) % m], ring[(j + 1) % m]};
  }
  vector<I> radial(n + 1);
  for (int j = 0; j < int(tmp.size()); j++) {
    double d = mx;
    for (int u : tmp[j].ids)
      d = min(d, taxi(p[0], p[u]));
    radial[min(n, int(d * n / (mx ? mx : 1)))].push_back(j);
  }
  Case c{id, {{{0}}}};
  auto &g = c.g;
  for (auto &row : radial)
    for (int j : row)
      g.push_back(move(tmp[j]));
  Box box{p[0], p[0]};
  for (auto z : p)
    for (int a : {0, 1})
      box.put(a, z[a]);
  int res = ceil(sqrt(n / 20.));
  vector<I> recent(res * res);
  double scale =
      res / max({1e-24, box.hi[0] - box.lo[0], box.hi[1] - box.lo[1]});
  auto cell = [&](int u, int a) {
    return min(res - 1, int((p[u][a] - box.lo[a]) * scale));
  };
  auto push = [](I &v, int j) {
    if (v.size() && v.front() == j)
      return;
    v.insert(v.begin(), j);
    if (v.size() > 2)
      v.pop_back();
  };
  Points centers{p[0]};
  vector<Box> boxes{{p[0], p[0]}};
  for (int j = 1; j < int(g.size()); j++) {
    auto &h = g[j];
    int idx = h.bin;
    P z{};
    set<int> pool;
    Box bb{p[h.ids[0]], p[h.ids[0]]};
    for (int u : h.ids) {
      for (int a : {0, 1}) {
        z[a] += p[u][a] / h.ids.size();
        bb.put(a, p[u][a]);
      }
      int x = cell(u, 0), y = cell(u, 1);
      for (int a = max(0, x - 1); a <= min(res - 1, x + 1); a++)
        for (int b = max(0, y - 1); b <= min(res - 1, y + 1); b++) {
          auto &v = recent[a * res + b];
          pool.insert(v.begin(), v.end());
        }
    }
    centers.push_back(z);
    boxes.push_back(bb);
    I keys = near[idx];
    keys.push_back(idx);
    keys.push_back(anc[idx]);
    for (int t : keys)
      if (t >= 0)
        pool.insert(by[t].begin(), by[t].end());
    I cand(pool.begin(), pool.end());
    auto gap = [&](int t) {
      double v = 0;
      for (int a : {0, 1})
        v += max({0., boxes[t].lo[a] - bb.hi[a], bb.lo[a] - boxes[t].hi[a]});
      return v;
    };
    stable_sort(cand.begin(), cand.end(), [&](int a, int b) {
      return taxi(z, centers[a]) < taxi(z, centers[b]);
    });
    if (cand.size() > 3)
      stable_sort(cand.begin() + 3, cand.end(),
                  [&](int a, int b) { return gap(a) < gap(b); });
    if (int(cand.size()) >= K)
      cand.resize(K - 1);
    cand.push_back(0);
    h.parents = cand;
    for (int e = 0; e < entries && e < int(h.ids.size()); e++) {
      tuple<double, double, int> best{1e99, 0, 0};
      for (int t : cand)
        for (int u : g[t].ids)
          for (int v : h.ids) {
            if (e && v == h.entries[0])
              continue;
            double d = taxi(p[u], p[v]), lb = taxi(p[0], p[v]);
            best =
                min(best, make_tuple(e ? d : d + .24 * (lb + taxi(p[0], p[u])),
                                     lb, v));
          }
      h.entries.push_back(get<2>(best));
    }
    push(by[idx], j);
    for (int u : h.ids)
      push(recent[cell(u, 0) * res + cell(u, 1)], j);
  }
  return c;
}

Tree improve(const Points &p, Tree t, double w, int rounds) {
  int n = p.size();
  for (int pass = 0; pass < rounds; pass++) {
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
    I grid(res * res, -1);
    auto cell = [&](int i, int k) {
      return min(res - 1, int((p[i][k] - b.lo[k]) * res /
                              max(1e-20, b.hi[k] - b.lo[k])));
    };
    for (int i = 0; i < n; i++) {
      int &u = grid[cell(i, 0) * res + cell(i, 1)];
      if (u < 0 || a.s[i].d < a.s[u].d)
        u = i;
    }
    using Trial = tuple<double, int, int, int>;
    set<Trial> shortlist;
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
      auto test = [&](int u) {
        if (u < 0 || (a.tin[u] >= l && a.tin[u] < r))
          return;
        for (int k : {0, 1}) {
          int x = k ? u : v, y = k ? v : u;
          if (x == i && y == j)
            continue;
          double L =
              a.m.l + dl + box(x).put(1, p[y][1]) + box(y).put(0, p[x][0]);
          double d = step(p[u], p[v], k, a.s[u]).d;
          if (Metric{L, max(outside, d)}.cost(w) > old + 1e-10)
            continue;
          double est = Metric{L, max(outside, d + sub[v] - a.s[v].d)}.cost(w);
          shortlist.emplace(est, idx, x, y);
          if (shortlist.size() > 4)
            shortlist.erase(prev(shortlist.end()));
        }
      };
      test(0);
      test(a.par[v]);
      int x = cell(v, 0), y = cell(v, 1);
      for (int q = max(0, x - 1); q <= min(res - 1, x + 1); q++)
        for (int z = max(0, y - 1); z <= min(res - 1, y + 1); z++)
          test(grid[q * res + z]);
    }
    Tree best = t;
    for (auto [est, k, x, y] : shortlist) {
      auto e = t[k];
      t[k] = {x, y};
      auto m = Eval(p, t).m;
      if (m.cost(w) < old - 1e-10) {
        old = m.cost(w);
        best = t;
      }
      t[k] = e;
    }
    if (best == t)
      break;
    t = move(best);
  }
  return t;
}
using F = py::array_t<float, py::array::c_style | py::array::forcecast>;
using Int = py::array_t<int, py::array::c_style | py::array::forcecast>;
struct Batch {
  vector<Points> data;
  vector<Case> cases;
  int A, N, D, T;
  array<I, 65> flat;
  array<Int, 65> choices;
  Batch(F X, int angles, int K, int entries, int threads, int B, int drop,
        int offset)
      : A(angles), N(0), D(0), T(threads) {
    if (X.ndim() != 3)
      throw runtime_error("Expected [nets, degree, 2]");
    N = X.shape(0);
    D = X.shape(1);
    if (B < 3 || B > 64 || drop < 0)
      throw runtime_error("capacity");
    if (X.ndim() != 3 || X.shape(2) != 2 || D < 1 || A < 1 || T < 1 || K < 1 ||
        entries < 1 || entries > 2)
      throw runtime_error("shape/config");
    auto x = X.unchecked<3>();
    py::gil_scoped_release release;
    data.resize(N);
    cases.resize(N * A);
    for (int i = 0; i < N; i++)
      for (int j = 0; j < D; j++)
        data[i].push_back({x(i, j, 0), x(i, j, 1)});
#pragma omp parallel for num_threads(T)
    for (int i = 0; i < N * A; i++)
      cases[i] =
          partition(data[i / A], i / A, offset + i % A, K, entries, B, drop);
    for (auto &c : cases)
      for (auto &g : c.g)
        for (int v : g.entries) {
          int d = g.ids.size();
          auto ids = g.ids;
          iter_swap(ids.begin(), find(ids.begin(), ids.end(), v));
          if (d < 3 ||
              all_of(
                  ids.begin(), ids.end(),
                  [&](int u) { return data[c.net][u] == data[c.net][v]; })) {
            g.rows.push_back(-1);
            continue;
          }
          g.rows.push_back(flat[d].size() / d);
          for (int u : ids)
            flat[d].push_back(c.net * D + u);
        }
  }
  vector<I> sizes() const {
    vector<I> ret;
    for (const auto &c : cases) {
      I row;
      for (int j = 1; j < int(c.g.size()); ++j)
        row.push_back(c.g[j].ids.size());
      ret.push_back(move(row));
    }
    return ret;
  }
  py::dict inputs() {
    py::dict out;
    for (int d = 3; d <= 64; d++)
      if (flat[d].size()) {
        F X({int(flat[d].size() / d), d, 2});
        auto *x = X.mutable_data();
        {
          py::gil_scoped_release release;
#pragma omp parallel for num_threads(T)
          for (int k = 0; k < int(flat[d].size()); k += d) {
            P lo{1e30, 1e30}, hi{-1e30, -1e30};
            for (int i = k; i < k + d; i++) {
              int u = flat[d][i];
              auto z = data[u / D][u % D];
              for (int a : {0, 1}) {
                lo[a] = min(lo[a], z[a]);
                hi[a] = max(hi[a], z[a]);
              }
            }
            double span = max(hi[0] - lo[0], hi[1] - lo[1]);
            for (int i = k; i < k + d; i++) {
              int u = flat[d][i];
              for (int a : {0, 1})
                x[2 * i + a] = (data[u / D][u % D][a] - lo[a]) / span;
            }
          }
        }
        out[py::int_(d)] = X;
      }
    return out;
  }
  py::dict tags() {
    py::dict ret;
    for (int d = 3; d <= 64; d++)
      if (!flat[d].empty()) {
        Int ids({int(flat[d].size() / d), d});
        copy(flat[d].begin(), flat[d].end(), ids.mutable_data());
        ret[py::int_(d)] = ids;
      }
    return ret;
  }
  py::tuple risk(Int edges) {
    Int path({N, D});
    py::array_t<double> feat({N, 3});
    auto h = path.mutable_unchecked<2>();
    auto a = feat.mutable_unchecked<2>();
    auto z = edges.unchecked<2>();
    if (edges.shape(0) != N || edges.shape(1) != 2 * D - 2)
      throw runtime_error("edges");
#pragma omp parallel for num_threads(T)
    for (int i = 0; i < N; i++) {
      auto &p = data[i];
      Tree t;
      for (int j = 0; j < D - 1; j++)
        t.emplace_back(z(i, j * 2), z(i, j * 2 + 1));
      Eval e(p, t);
      int far = 0;
      double r = 0;
      I ids(D), par(D);
      iota(ids.begin(), ids.end(), 0);
      par = ids;
      for (int j = 0; j < D; j++) {
        h(i, j) = 0;
        r = max(r, taxi(p[0], p[j]));
        if (e.s[j].d > e.s[far].d)
          far = j;
      }
      a(i, 0) = r;
      a(i, 1) = e.s[far].d - taxi(p[0], p[far]);
      while (far) {
        h(i, far) = 1;
        far = e.par[far];
      }
      vector<tuple<double, int, int>> es;
      for (int dir = 0; dir < 4; dir++) {
        auto key = [&](int u) {
          auto q = p[u];
          return dir < 2 ? q[dir] : q[0] + (dir == 2 ? q[1] : -q[1]);
        };
        sort(ids.begin(), ids.end(),
             [&](int u, int v) { return key(u) < key(v); });
        for (int j = 1; j < D; j++)
          for (int k = max(0, j - 5); k < j; k++)
            es.emplace_back(taxi(p[ids[j]], p[ids[k]]), ids[j], ids[k]);
      }
      sort(es.begin(), es.end());
      double mst = 0;
      auto root = [&](int u) {
        while (u != par[u]) {
          par[u] = par[par[u]];
          u = par[u];
        }
        return u;
      };
      for (auto [w, u, v] : es) {
        int x = root(u), y = root(v);
        if (x != y) {
          par[x] = y;
          mst += w;
        }
      }
      a(i, 2) = mst;
    }
    return py::make_tuple(path, feat);
  }
  Tree join(const Case &c, double w, int Q, const array<const int *, 65> &ptr,
            long long &count, int mask) {
    auto &p = data[c.net];
    vector<Box> boxes;
    for (auto z : p)
      boxes.push_back({z, z});
    vector<State> states(D);
    states[0] = {p[0], 0};
    Tree tree;
    double radius = 0;
    for (auto &g : c.g) {
      if (g.entries.empty())
        continue;
      int d = g.ids.size();
      double best = 1e100;
      Tree take;
      I chosen;
      vector<State> paths;
      for (int ei = 0; ei < int(g.entries.size()); ei++) {
        int v = g.entries[ei], row = g.rows[ei];
        I ids = g.ids;
        iter_swap(ids.begin(), find(ids.begin(), ids.end(), v));
        Points pts;
        for (int a : ids)
          pts.push_back(p[a]);
        vector<Tree> opts;
        vector<Eval> ev;
        for (int t = 0; t < (row < 0 ? 1 : 8); t++) {
          if (row >= 0 && !(mask & (1 << t)))
            continue;
          Tree h;
          if (row < 0) {
            for (int a = 1; a < d; a++)
              h.emplace_back(0, a);
          } else {
            const int *q = ptr[d] + (row * 8 + t) * 2 * (d - 1);
            for (int a = 0; a < 2 * (d - 1); a += 2)
              h.emplace_back(q[a + (t >= 4)], q[a + (t < 4)]);
          }
          sort(h.begin(), h.end());
          if (find(opts.begin(), opts.end(), h) == opts.end()) {
            opts.push_back(h);
            ev.emplace_back(pts, h);
          }
        }
        I keep;
        for (double weight : {w, 0., 1.}) {
          int i = 0;
          for (int j = 1; j < int(ev.size()); j++)
            if (ev[j].m.cost(weight) < ev[i].m.cost(weight))
              i = j;
          if (find(keep.begin(), keep.end(), i) == keep.end())
            keep.push_back(i);
          if (int(keep.size()) >= Q)
            break;
        }
        for (int parent : g.parents) {
          auto &pool = c.g[parent].ids;
          int near = pool[0], fast = near;
          for (int u : pool) {
            if (taxi(p[u], p[v]) < taxi(p[near], p[v]))
              near = u;
            if (states[u].d < states[fast].d)
              fast = u;
          }
          for (int f = 0; f < (near == fast ? 1 : 2); f++) {
            int u = f ? fast : near;
            for (int k : {0, 1}) {
              State start = step(p[u], p[v], k, states[u]);
              for (int idx : keep) {
                count++;
                auto &a = ev[idx];
                Box src = boxes[u], dst = a.box[0];
                double dl =
                    a.m.l + src.put(k, p[v][k]) + dst.put(1 - k, p[u][1 - k]);
                array<State, 64> s;
                s[0] = start;
                double R = max(radius, start.d);
                for (int i = 1; i < d; i++) {
                  int b = a.order[i], par = a.par[b];
                  s[b] = step(pts[par], pts[b],
                              opts[idx][a.edge[b]].first == par, s[par]);
                  R = max(R, s[b].d);
                }
                double score = Metric{dl, R - radius}.cost(w);
                if (score < best) {
                  best = score;
                  take = {k ? E{u, v} : E{v, u}};
                  for (auto [x, y] : opts[idx])
                    take.emplace_back(ids[x], ids[y]);
                  paths.assign(s.begin(), s.begin() + d);
                  chosen = ids;
                }
              }
            }
          }
        }
      }
      for (auto [x, y] : take) {
        boxes[x].put(1, p[y][1]);
        boxes[y].put(0, p[x][0]);
        tree.emplace_back(x, y);
      }
      for (int i = 0; i < d; i++) {
        states[chosen[i]] = paths[i];
        radius = max(radius, paths[i].d);
      }
    }
    return tree;
  }

  py::tuple finish(py::dict pred, double w, int Q, int rounds, int mask) {
    if (Q < 1 || mask < 1 || mask > 255)
      throw runtime_error("invalid merge configuration");
    array<const int *, 65> ptr{};
    for (int d = 3; d <= 64; d++)
      if (flat[d].size()) {
        choices[d] = py::cast<Int>(pred[py::int_(d)]);
        if (choices[d].size() != int(flat[d].size() / d) * 8 * 2 * (d - 1))
          throw runtime_error("missing prediction");
        ptr[d] = choices[d].data();
      }
    Int out({N * A, 2 * (D - 1)});
    py::array_t<double> scores({N * A, 3});
    auto *o = out.mutable_data();
    auto *r = scores.mutable_data();
    vector<exception_ptr> errors(N);
    {
      py::gil_scoped_release release;
#pragma omp parallel for num_threads(T) schedule(dynamic)
      for (int i = 0; i < N; i++)
        try {

          for (int a = 0; a < A; a++) {
            long long count = 0;
            int h = i * A + a;
            Tree t = join(cases[h], w, Q, ptr, count, mask);
            if (rounds)
              t = improve(data[i], t, w, rounds);
            Metric m = Eval(data[i], t).m;
            r[h * 3] = m.l;
            r[h * 3 + 1] = m.r;
            r[h * 3 + 2] = count;
            int j = h * 2 * (D - 1);
            for (auto [x, y] : t) {
              o[j++] = x;
              o[j++] = y;
            }
          }
        } catch (...) {
          errors[i] = current_exception();
        }
    }
    for (auto e : errors)
      if (e)
        rethrow_exception(e);
    return py::make_tuple(out, scores);
  }
};
PYBIND11_MODULE(policy, m) {
  py::class_<Batch>(m, "Batch", py::module_local())
      .def(py::init<F, int, int, int, int, int, int, int>())
      .def("tags", &Batch::tags)
      .def("risk", &Batch::risk)
      .def("sizes", &Batch::sizes)
      .def("inputs", &Batch::inputs)
      .def("finish", &Batch::finish);
}
