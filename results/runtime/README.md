# Warm routing time

[Measured means](timings.csv) · [README comparison](../../README.md#runtime-analysis) · [Input generator](../../scripts/runtime_inputs.py)

## Protocol

Each result is one measured pass over 1,000 source-first nets. Lower milliseconds per net means higher throughput. These values describe a shared server with an Intel Xeon Gold 6326 (2.90 GHz), an RTX 6000 Ada and other active jobs. They are not single-query latency measurements. The runs shared host resources, and some CPU and GPU tests overlapped. Small differences can vary with load.

- **Direct inference** uses the first 1,000 rows of the [degree 30 test array](../../data/test_data/array_degree30_num10000.npy), converted to float32 and rounded to the same million-unit coordinate grid as SALT. Only this neural run uses all eight views.
- **Large nets** reuse the [degree 1,000 inputs](../degree1000/README.md#inputs), with capacity 45 and the 30-pin Actor. The Timing-RST CPU stages use six OpenMP threads. The two modes share the same SALT measurement for each distribution.
- **Timing-RST** uses weight 0.5 and up to 1,000 rows per GPU batch. Each CLI warms up on the full input, synchronizes, then measures a second routing pass. The measured interval includes transfers, decoding, scoring, merging and applicable repairs. It excludes model loading, file I/O and independent verification. Divide elapsed time by the original net count.
- **SALT** uses the upstream [batch evaluator](https://github.com/chengengjie/salt/blob/99f35e51c773c83877ed66d61c845bea24b19b3d/src/examples/eval_batch_main.cpp) with the default three refinement levels and epsilon 0.15. One CPU process handles all 1,000 nets in a file, sequentially. A single untimed route initializes the [FLUTE lookup tables](https://github.com/chengengjie/salt/blob/99f35e51c773c83877ed66d61c845bea24b19b3d/src/salt/base/flute.cpp). Each measured net uses its original coordinates once, with no augmentation. The upstream timer wraps `GetATree`. It excludes reading, checking and evaluation.

The two methods use different hardware and objectives. These settings sample one operating point each. They do not enforce equal wirelength or radius. See the [quality curves](../degree1000/pareto.svg) for the trade-off.

The [measured means](timings.csv) use `salt_time_over_method = salt_ms_net / method_ms_net`. A value of 2 means the learned method handles twice as many nets per second. Multiple triggered passes can apply to the same net. Blank counters do not apply to direct inference.

## Prepare the inputs

From the Timing-RST repository root, after [installation](../../README.md#installation):

```bash
python -m scripts.runtime_inputs
inputs="$PWD/build/runtime"
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
python inference_small.py --input "$inputs/small.npy" --transform 8 --weight 0.5 --batch 1000 --out "$inputs/small"
for kind in uniform cluster; do
  for mode in basement enhancement; do
    python inference_large.py --mode "$mode" --kind "$kind" --input "$inputs/$kind.npy" \
      --weight 0.5 --capacity 45 --batch 1000 --out "$inputs/$mode-$kind"
  done
done
```

Use the `ms` field of each `summary.csv`. The generator writes corresponding `.nets` files for SALT with source pin zero, unit capacitances and integer coordinates. The RC fields allow the batch evaluator to compute delay after routing.

## SALT batch run

Use a separate [SALT checkout](https://github.com/chengengjie/salt/tree/99f35e51c773c83877ed66d61c845bea24b19b3d). The table uses the repository release build with GCC 11.4. The environment needed FLUTE's `MAXD` raised from 150 to 1,024 and Boost.Geometry headers included before project headers in `cancel_intersect.cpp` and `substitute.cpp`. Accuracy stays at 3.

The stock evaluator sweeps several algorithms and epsilon values. Its BRBC comparison crashed on this system before reaching SALT. For the reported single-setting run, only the benchmark selection and warm-up in `EvalAllMethods` were changed. Keep the upstream routing algorithm, `EvalAllNets`, timer and statistics intact.

1. Before the loop over methods, route the first net once outside the timer with `salt::Tree warm;` and `GetATree(nets.front(), warm, Method::SALT_R3, 0.15, false);`.
2. Select the upstream single-method list `{Method::SALT_R3}`. Replace the epsilon sweep, including its initial zero, with one call to `allStats.push_back(EvalAllNets(method, 0.15));`.
3. In the same shell, from the SALT root, run the official build script and batch executable.

```bash
./scripts/build.py -o release -t eval_batch_salt
cd run
for kind in small uniform cluster; do
  ./eval_batch_salt "$inputs/$kind.nets" "$kind"
  tail -1 "SALT_R3_all_$kind"
done
```

Read the last three fields of each output row as count, epsilon and mean seconds per net. Verify 1,000 and 0.15, then multiply the last field by 1,000 for milliseconds. The evaluator already divides by the count. Starting the single-net executable for each net would repeatedly charge FLUTE initialization to routing.
