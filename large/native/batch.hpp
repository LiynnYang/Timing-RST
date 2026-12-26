#pragma once
#include "tree.hpp"
struct Stats {
  int rounds = 0, changes = 0, fallback = 0;
};
using F = py::array_t<float, py::array::c_style | py::array::forcecast>;
using Int = py::array_t<int, py::array::c_style | py::array::forcecast>;
template <class Repair>
py::tuple run_batch(Repair repair, bool bridge, F X, Int E0, int passes,
                    int width, int threads) {
  if (X.ndim() != 3 || E0.ndim() != 2 || threads < 1)
    throw runtime_error("Expected coordinates and edge matrix");
  int N = X.shape(0), n = X.shape(1);
  if (n < 2 || X.shape(2) != 2 || E0.shape(0) != N ||
      E0.shape(1) != 2 * n - 2 || (bridge ? width < 0 || width > 9 : width < 1))
    throw runtime_error("shape");
  auto x = X.unchecked<3>();
  auto e = E0.unchecked<2>();
  Int out({N, 2 * n - 2});
  py::array_t<double> scores({N, 5});
  auto o = out.mutable_unchecked<2>();
  auto r = scores.mutable_unchecked<2>();
  vector<exception_ptr> errors(N);
  {
    py::gil_scoped_release release;
#pragma omp parallel for num_threads(threads) schedule(dynamic)
    for (int i = 0; i < N; i++)
      try {
        Points p;
        Tree t;
        for (int k = 0; k < n; k++)
          p.push_back({x(i, k, 0), x(i, k, 1)});
        for (int k = 0; k < n - 1; k++)
          t.emplace_back(e(i, k * 2), e(i, k * 2 + 1));
        Stats s;
        auto h = repair(p, move(t), passes, width, s);
        auto m = Eval(p, h).m;
        r(i, 0) = m.l;
        r(i, 1) = m.r;
        r(i, 2) = s.rounds;
        r(i, 3) = s.changes;
        r(i, 4) = s.fallback;
        int j = 0;
        for (auto [u, v] : h) {
          o(i, j++) = u;
          o(i, j++) = v;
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
template <class Repair>
void bind_pass(py::module_ &module, const char *name, Repair repair,
               bool bridge = false) {
  module.def(
      name, [=](F points, Int edges, int rounds, int width, int threads) {
        return run_batch(repair, bridge, points, edges, rounds, width, threads);
      });
}
