# Towards Timing-Driven Routing: An Efficient Learning Based Geometric Approach

Timing-RST learns to route a net while balancing wirelength and the longest path from the source to any sink. Use the Actor directly on small nets, or divide large nets into blocks and merge their trees. The large-net experiments below extend the original ICCAD 2023 evaluation.

[Paper](https://mrsun0.github.io/gwsun.github.io/files/Routing_Wirelength_Timing.pdf) · [Results](#results) · [Runtime](#runtime-analysis) · [Installation](#installation) · [Quick start](#quick-start) · [Reproduction](#reproduction) · [Citation](#citation)

## Results

### Large nets · 1,000 pins

**On clustered nets, enhancement achieved 3.07× SALT’s throughput with 4.62% less mean wirelength and a 0.87% smaller mean radius.** **basement** reached 6.73× SALT’s rate with 2.85% less wirelength, at the cost of an 8.22% larger radius. These comparisons use the [timed settings](#runtime-analysis) on 1,000 synthetic clustered nets.

#### What changes when pins cluster?

![Two 1,000-pin nets at the same scale. Uniform pins cover the square, while clustered pins form dense groups separated by gaps.](results/degree1000/distributions.png)

The first net from each [benchmark distribution](results/degree1000/README.md#inputs) is shown at the same scale. The orange diamond marks the source. Blue dots are sinks.

| Input | How the pins are placed | Routing challenge |
| --- | --- | --- |
| Uniform | Each pin is sampled independently across the unit square. | Connect sinks spread across the entire area while keeping source paths short. |
| Clustered | Each pin picks one of eight centers sampled from the central square $[0.15, 0.85]^2$ and receives a Gaussian offset on each axis (standard deviation 0.035). Nearby groups can overlap. | Share short connections within groups and choose where longer links enter each group. A detour on one incoming link can affect many sinks. |

Both modes route local blocks in batches. **enhancement** also tries alternative merge weights and refines connections between blocks while protecting critical paths. These steps address the trade-off between sharing a link and taking a shorter route to a distant group. The input clusters are generated independently of the routing blocks.

#### Wirelength and radius across settings

Each chart compares **basement**, **enhancement** and [SALT](https://github.com/chengengjie/salt) on the same 1,000 nets within one distribution. Markers show all tested settings. Lines connect only the non-dominated points for each method. Lower left is better.

##### Uniform nets

![Degree 1,000 uniform nets. Normalized wirelength versus maximum path length for basement, enhancement and SALT, with FLUTE and CL references.](results/degree1000/pareto_uniform.png)

##### Clustered nets

![Degree 1,000 clustered nets. Normalized wirelength versus maximum path length for basement, enhancement and SALT, with FLUTE and CL references.](results/degree1000/pareto_cluster.png)

[Compare both distributions side by side with low-radius detail](results/degree1000/pareto.png)

**How much wirelength is needed for a given radius?** For a mean radius at most 1.05 times the CL reference, the table gives the shortest mean wirelength among tested settings that meet the bound. Values are in the input coordinate units. No interpolation is used.

| Distribution | basement | enhancement | SALT | Wirelength saved by enhancement vs. SALT |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 24.7801 | **23.9320** | 24.8190 | 3.57% |
| Clustered | 10.3912 | **9.8587** | 10.3364 | 4.62% |

At this bound, enhancement saves more wirelength on clustered nets than on uniform nets. On clustered nets, basement at the timed weight of 0.5 exceeds the radius bound, so this table uses 0.8 for basement. SALT also reaches shorter wirelengths at more relaxed radius bounds. The [full sweep](results/degree1000/comparison.csv) shows where each method is competitive.

[Vector figure](results/degree1000/pareto.svg) · [Reference points](results/degree1000/baselines.csv) · [Benchmark protocol](results/degree1000/README.md)

### Small nets · 30 pins

The original direct-inference comparison uses the same [10,000 nets](data/test_data/array_degree30_num10000.npy) for both methods. This dataset is separate from the synthetic large-net and regression inputs.

![Degree 30 trade-off between normalized wirelength and radius](results/fig10_degree30_ours_vs_salt.png)

<details>
<summary>Degree 30 reference points and sweep tables</summary>

The two reference points are shown below.

| Method | $X=L/L_{\mathrm{FLUTE}}$ | $Y=R/R_{\mathrm{CL}}$ |
| --- | --- | --- |
| FLUTE | 1.000 | 1.387 |
| CL (RSA approx.) | 1.100 | 1.000 |

### Timing-RST ($\lambda$-sweep)

| $\lambda$ | $L$ | $R$ | $X$ | $Y$ |
| --- | --- | --- | --- | --- |
| 0.0 | 4.1621 | 1.8038 | 0.9894 | 1.4029 |
| 0.1 | 4.1687 | 1.6431 | 0.9910 | 1.2779 |
| 0.2 | 4.1871 | 1.5203 | 0.9954 | 1.1824 |
| 0.3 | 4.2103 | 1.4435 | 1.0009 | 1.1227 |
| 0.4 | 4.2404 | 1.3784 | 1.0081 | 1.0721 |
| 0.5 | 4.2672 | 1.3419 | 1.0144 | 1.0436 |
| 0.6 | 4.2970 | 1.3170 | 1.0215 | 1.0243 |
| 0.7 | 4.3306 | 1.2996 | 1.0295 | 1.0108 |
| 0.8 | 4.3688 | 1.2914 | 1.0386 | 1.0044 |
| 0.9 | 4.4199 | 1.2870 | 1.0507 | 1.0010 |

### SALT ($\varepsilon$-sweep)

| $\varepsilon$ | $L$ | $R$ | $X$ | $Y$ |
| --- | --- | --- | --- | --- |
| 0 | 4.6663 | 1.2858 | 1.1093 | 1.0000 |
| 0.05 | 4.6290 | 1.2881 | 1.1004 | 1.0018 |
| 0.1 | 4.5870 | 1.2935 | 1.0904 | 1.0060 |
| 0.15 | 4.5487 | 1.3010 | 1.0813 | 1.0118 |
| 0.2 | 4.5145 | 1.3094 | 1.0732 | 1.0184 |
| 0.3 | 4.4559 | 1.3273 | 1.0593 | 1.0323 |
| 0.5 | 4.3694 | 1.3660 | 1.0387 | 1.0624 |
| 0.75 | 4.3066 | 1.4092 | 1.0238 | 1.0960 |
| 1 | 4.2666 | 1.4490 | 1.0143 | 1.1269 |
| 1.5 | 4.2274 | 1.5128 | 1.0050 | 1.1766 |
| 2 | 4.2094 | 1.5594 | 1.0007 | 1.2128 |

[Actor](results/ours_degree30.csv) · [SALT](results/salt_degree30.csv) · [References](results/fig10_degree30_flute_cl_points.csv) · [Combined data](results/fig10_degree30_tradeoff.csv)

</details>

### Metric definitions

Wirelength $L$ counts overlapping segments once. Radius $R$ is the maximum source-to-sink path length in the tree, with source $s$.

$$
R(T)=\max_{v\in V\setminus\lbrace s\rbrace}d_T(s,v).
$$

Following the axes in Fig. 10, we normalize wirelength by FLUTE and radius by CL (approximated with RSA). The large-net figure divides the mean for each setting by the corresponding reference mean on the same distribution.

The [PatLabor comparison](https://chen-zhi-yang.github.io/files/Pareto_Optimization_of_Timing_Driven_Routing_Trees.pdf) uses shallowness $\alpha$, the maximum ratio of a tree path to the Manhattan distance for that sink. A short connection with a large detour can determine $\alpha$ even if another sink determines $R$. Compare methods using the same metric and input set.

## Runtime analysis

**Mean routing time in milliseconds per net** on a shared Xeon Gold 6326 server with an RTX 6000 Ada. Each row uses the same 1,000 nets for both methods, with one measured pass after warm-up. The last column is SALT time divided by Timing-RST time. Values above 1 favor Timing-RST.

| Degree | Input | Timing-RST mode | Timing-RST (ms) | SALT (ms) | SALT / Timing-RST |
| ---: | --- | --- | ---: | ---: | ---: |
| 30 | Test subset | Direct (8 views) | 0.743 | **0.274** | 0.37× |
| 1,000 | Uniform | basement | **27.36** | 42.03 | 1.54× |
| 1,000 | Uniform | enhancement | 44.63 | **42.03** | 0.94× |
| 1,000 | Clustered | basement | **32.14** | 216.30 | 6.73× |
| 1,000 | Clustered | enhancement | **70.43** | 216.30 | 3.07× |

**Degree 30.** SALT routes each original net once. Direct inference scores eight transformed views per net, or 8,000 candidates in total. SALT processes 2.71× as many nets per second here. This test uses the first 1,000 nets from the degree 30 dataset.

**Degree 1,000.** On uniform nets, basement delivers 1.54× SALT’s throughput. Enhancement spends an additional 17.27 ms per net over basement and takes 6.2% more time than SALT. At these settings it reduces mean wirelength from SALT’s 24.819 to 24.001 and mean radius from 1.528 to 1.517.

**Why the speed advantage grows on clustered nets.** Moving from uniform to clustered inputs increased SALT’s mean time by a factor of 5.15, compared with 1.17 for basement and 1.58 for enhancement.

Enhancement tried extra merge weights on 974 nets and rotated partitions on 898, compared with 867 and 337 on uniform nets. These extra passes help explain the higher cost on clustered inputs.

**Timing boundaries.** SALT uses its single-threaded CPU batch evaluator with one untimed warm-up and one load of the FLUTE lookup tables per dataset. No transformed views or per-net process restarts are used. Timing-RST uses GPU batches of up to 1,000 rows and includes transfers and CPU tree construction. The results compare throughput at $\lambda=0.5$ and $\varepsilon=0.15$. Routing quality varies by setting.

[Timing data](results/runtime/timings.csv) · [SALT setup and reproduction](results/runtime/README.md)

## Method

The FP32 Actor constructs a tree one edge at a time. Both entry points use the [shared decoder](models/inference/). It reuses unchanged graph attention rows and updates dependent rows after each edge. A per-shape probe selects the dense fallback when the sparse reduction order fails the equality check. The probe cannot guarantee identical rounding on every device.

**Direct inference** scores all eight transformed views by default and selects the tree minimizing $(1-\lambda)L+\lambda R$ for each net.

**Divide and merge** groups blocks by their actual pin count, batches them across nets and reuses primary predictions. The risk policy can request axis-swapped inputs or a rotated partition.

| Mode | What it does | When to use it |
| --- | --- | --- |
| [basement](large/basement/) (default) | Merges blocks using one weight and repairs the resulting tree. | Limit CPU work after inference. |
| [enhancement](large/enhancement/) | Tries additional merge weights, refines bridges and protects critical paths. | Spend more CPU time to improve the wirelength–radius trade-off. |

## Installation

Use Linux, an NVIDIA GPU, Python development headers, CMake 3.18+, C++17 and OpenMP. Install a compatible CUDA build of PyTorch first. The tested environment uses Python 3.10, PyTorch 2.6.0, Triton 3.2.0 and NumPy 2.2.6.

```bash
python -m pip install -r requirements.txt
cmake -S . -B build -DPython3_EXECUTABLE="$(command -v python)" -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 3
```

The build uses PyTorch's pybind11 headers and writes modules to `large/native/`. For direct inference only, build target `routing_core`. Target `basement` also builds the partitioner. The full build supports both modes.

Download the [trained checkpoints](https://drive.google.com/drive/folders/123sZPDjG-jv74o_9MnTQup9z2sgM47lt?usp=sharing). Place each file at `save/beCalled/<weight>/trst30_<weight>b.pt`, e.g. `save/beCalled/0.5/trst30_0.5b.pt`, or supply the matching file with `--checkpoint`.

## Quick start

Run from the repository root. The examples use weight 0.5. Select a GPU with `--device cuda:0` or `CUDA_VISIBLE_DEVICES`.

### Small nets

```bash
python inference_small.py --degree 30 --count 500 --batch 1000 --transform 8
python inference_small.py --input data/test_data/array_degree30_num10000.npy --out results/paper-input
```

Use `--transform 1` for a single view. By default, `--pack-views 2` groups two views before splitting the batch.

### Large nets

```bash
python inference_large.py --mode basement --degree 1000 --capacity 45 --kind both --count 8
python inference_large.py --mode enhancement --degree 1000 --capacity 45 --kind both --count 8
```

These examples use small smoke tests. The benchmark uses 1,000 nets per distribution. Both modes use a 30-pin model with a 45-pin block limit. The Actor accepts variable block sizes. Large inputs need at least three pins. Capacities from 3 through 64 are supported. The [risk thresholds](large/calibration.json) were calibrated at degree 1,000 and capacity 45. Validate other settings on your workload.

### Inputs and outputs

- Use `--input` for normalized NumPy coordinates shaped `[N, degree, 2]` or `[degree, 2]`. Each net needs distinct finite points with the source first. Choose `--kind uniform` or `--kind cluster` for a file. The entire file is processed.
- Without a file, `--count` controls the number of generated nets per distribution. The default batch limit is 1,000 rows. A large net contributes multiple block inputs.
- Select `--weight` from 0.0 through 0.9 in steps of 0.1. Use a separate `--out` directory for each run to avoid overwriting results.
- Outputs default to `results/small/`, `results/basement/` or `results/enhancement/`. Each distribution has a NumPy archive with points, flattened ordered edges (orientation encodes the bend), scores in $L,R$ order and weight.
- `summary.csv` reports mean scores, sparse and fallback row counts, and warm routing time in ms per net. Timing includes scoring and transfers and excludes loading, validation and file I/O. Divide synchronized elapsed batch time by the number of original nets.

## Reproduction

Follow the [degree 1,000 protocol](results/degree1000/README.md) to regenerate the sweeps. To redraw the trade-off curves from the checked-in means and regenerate the pin layouts from the benchmark seed, run the following commands.

```bash
python -m pip install matplotlib
python scripts/plot_degree1000.py
python -m scripts.plot_distributions
```

Run input checks locally or enable the full GPU checks with all ten checkpoints installed.

```bash
python -m unittest discover -s tests -v
TIMING_RST_FULL=1 TIMING_RST_LARGE=1 python -m unittest discover -s tests -v
```

The GPU tests compare all eight candidate views and final results for 500 nets at each weight, then test both modes at degrees 80, 100, 500 and 1,000 on uniform and clustered inputs.

## Training

Use PyTorch distributed training with one process per GPU. This example trains at degree 10 with two GPUs. Adjust the degree, batch size and weight to match your experiment.

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --master_port=10002 --nproc_per_node=2 train_lambda.py --degree 10 --batch_size 2048 --weight 0.5
```

## Citation

```bibtex
@inproceedings{yang2023timing,
  title = {Towards Timing-Driven Routing: An Efficient Learning Based Geometric Approach},
  author = {Yang, Liying and Sun, Guowei and Ding, Hu},
  booktitle = {IEEE/ACM International Conference on Computer Aided Design (ICCAD)},
  year = {2023}
}
```

The batch timing protocol follows [REST, DAC 2021](https://doi.org/10.1109/DAC18074.2021.9586209).
