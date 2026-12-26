# Degree 1,000 benchmark

[Uniform](pareto_uniform.png) · [Clustered](pareto_cluster.png) · [Side-by-side detail](pareto.svg) · [Sweep means](comparison.csv) · [Reference means](baselines.csv) · [Plot script](../../scripts/plot_degree1000.py)

## Inputs

Each point uses the same 1,000 source-first nets for its distribution. The [generator](../../models/inference/data.py) starts at seed 720000, advances once per candidate and skips nets with duplicate coordinates. Uniform nets sample the unit square. Clustered nets use eight random centers and Gaussian offsets with standard deviation 0.035. Coordinates are rounded to six decimals before conversion to float32.

SHA-256 of the contiguous little-endian float32 coordinates, shape `(1000, 1000, 2)`, in row-major order without a NumPy header:

| Distribution | Digest |
| --- | --- |
| uniform | `e6a181b1faaee605ed2e18bbbcd429e740a72fbdc6194aa4fe306e5eee7cf345` |
| cluster | `28052410da0f748a667be914e5e6354bbdbc878219e9d179985114a23d53835f` |

## Routing sweeps

Run from the repository root after [installation](../../README.md#installation). Each weight requires its matching 30-pin Actor checkpoint. Each run keeps separate archives for the two distributions.

```bash
for mode in basement enhancement; do
  for weight in 0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9; do
    python inference_large.py --mode "$mode" --weight "$weight" \
      --degree 1000 --kind both --count 1000 --seed 720000 \
      --capacity 45 --batch 1000 --out "build/sweeps/$mode/$weight"
  done
done
```

- **basement** was recomputed with the shared incremental decoder. All 20,000 trees passed the connectivity and independent score checks.
- **enhancement** uses archived runs with the same inputs, capacity, model family, adaptive policy and refinement settings. The three stored repetitions at each setting had identical per-net scores. The current shared decoder was checked at weight 0.5 on both complete distributions. The other weights use historical results, so small numerical differences on a fresh run are possible.
- **SALT** uses archived [SALT](https://github.com/chengengjie/salt) runs on the same coordinate grid. Each row was re-aggregated from 1,000 per-net records. The parameter column holds $\varepsilon$ for SALT and the checkpoint weight $\lambda$ for the two learned methods. Their numerical values have different meanings.

For SALT, use its CMake release build with FLUTE's maximum degree raised to 1,024 and the default accuracy of 3. The benchmark build also moved Boost.Geometry includes before project headers for compiler compatibility. Run from a directory containing the two FLUTE lookup tables. Convert each coordinate to an integer by multiplying by one million and rounding to the nearest integer. Preserve pin order with source index zero. Run `minimal_salt <net_file> <epsilon>` on each net using the 20 distinct SALT values in [comparison.csv](comparison.csv). Divide wirelength and maximum path length by one million.

**FLUTE and CL** were recomputed on the complete nets using the same SALT library. Use `FluteBuilder` and `RsaBuilder` respectively, and collect `wireLength` and `maxPathLength` with `WireLengthEval`. CL denotes the RSA approximation. These are independent reference trees, not endpoints assigned to the SALT sweep.

## Reading the plot

Each CSV row reports arithmetic means of wirelength $L$ and maximum source-to-sink path length $R$. Within each distribution, divide mean $L$ by mean FLUTE wirelength and mean $R$ by mean CL radius. Compute the ratios **after** averaging. Each line joins the non-dominated points of one method, sorted by wirelength. Markers retain all measured settings.

To reproduce the radius-constrained table, filter each method to rows with $R \le 1.05 R_{\mathrm{CL}}$ and select the smallest $L$. The selected parameters are 0.7, 0.4 and 0.15 for uniform nets and 0.8, 0.5 and 0.15 for clustered nets, in basement, enhancement and SALT order. Savings are relative to the selected SALT wirelength. This is a comparison of measured means, not a per-net guarantee.

To redraw all three charts, install Matplotlib and run `python scripts/plot_degree1000.py` from the repository root. The script checks sweep coverage, sample counts and finite positive means. It reads the checked-in CSVs directly and does not require a GPU.
