#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numeric>
#include <omp.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <set>
#include <tuple>
#include <vector>
namespace py = pybind11;
using namespace std;
using I = vector<int>;
using E = pair<int, int>;
using Tree = vector<E>;
using P = array<double, 2>;
using Points = vector<P>;
double taxi(P a, P b) { return abs(a[0] - b[0]) + abs(a[1] - b[1]); }
struct State {
  P q;
  double d = 0;
};
State step(P a, P b, bool vertical, State s) {
  P corner = vertical ? P{a[0], b[1]} : P{b[0], a[1]};
  for (P z : {corner, b}) {
    if (a == z)
      continue;
    int i = a[0] == z[0];
    if (s.q[1 - i] == z[1 - i])
      s.d += abs(z[i] - s.q[i]) - abs(a[i] - s.q[i]);
    else {
      s.q = a;
      s.d += abs(z[i] - a[i]);
    }
    a = z;
  }
  return s;
}
struct Box {
  P lo, hi;
  double put(int axis, double x) {
    double a = max(0., lo[axis] - x) + max(0., x - hi[axis]);
    lo[axis] = min(lo[axis], x);
    hi[axis] = max(hi[axis], x);
    return a;
  }
};
struct Metric {
  double l = 0, r = 0;
  double cost(double w) const { return (1 - w) * l + w * r; }
};
struct Eval {
  vector<Box> box;
  vector<State> s;
  vector<vector<E>> adj;
  I par, edge, order, tin, sz;
  Metric m;
  Eval(const Points &p, const Tree &t, int root = 0, State st = {},
       bool init = true) {
    int n = p.size();
    if ((int)t.size() != n - 1)
      throw runtime_error("edge count");
    for (auto a : p)
      box.push_back({a, a});
    s.resize(n);
    adj.resize(n);
    par.assign(n, -1);
    edge.resize(n);
    sz.assign(n, 1);
    tin.resize(n);
    for (int i = 0; i < n - 1; i++) {
      auto [a, b] = t[i];
      if (a < 0 || b < 0 || a >= n || b >= n || a == b)
        throw runtime_error("edge");
      adj[a].push_back({b, i});
      adj[b].push_back({a, i});
      m.l += box[a].put(1, p[b][1]) + box[b].put(0, p[a][0]);
    }
    s[root] = init ? State{p[root], 0} : st;
    I stack{root};
    par[root] = root;
    while (!stack.empty()) {
      int a = stack.back();
      stack.pop_back();
      tin[a] = order.size();
      order.push_back(a);
      m.r = max(m.r, s[a].d);
      for (auto [b, i] : adj[a])
        if (par[b] < 0) {
          par[b] = a;
          edge[b] = i;
          s[b] = step(p[a], p[b], t[i].first == a, s[a]);
          stack.push_back(b);
        }
    }
    if (order.size() != p.size())
      throw runtime_error("disconnected");
    for (int j = n - 1; j; j--)
      sz[par[order[j]]] += sz[order[j]];
  }
};
