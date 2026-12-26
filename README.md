# Towards Timing-Driven Routing: An Efficient Learning Based Geometric Approach

**ICCAD 2023** · Liying Yang\*, Guowei Sun\*, Hu Ding

University of Science and Technology of China · \* Equal contribution

[Paper](https://mrsun0.github.io/gwsun.github.io/files/Routing_Wirelength_Timing.pdf) · [Overview](#overview) · [Installation](#installation) · [Training](#training) · [Testing](#testing) · [Results](#results) · [Runtime](#runtime-analysis) · [Citation](#citation)

## Overview

Timing-RST constructs rectilinear routing trees that balance total wirelength $L$ and the longest path $R$ from the source to any sink. The weight $\lambda$ controls how much the model favors shorter source paths.

$$
\min_T \big[(1-\lambda)L(T)+\lambda R(T)\big]
$$

For **small nets**, the Actor routes the entire net. For **large nets**, the divide-and-merge algorithm partitions each net, batches blocks of the same size across nets, and joins the local trees.

| Large-net mode | Relationship to the paper | How it connects blocks |
| --- | --- | --- |
| [basement](large/basement/) | Current implementation of the paper’s divide-and-merge framework, with accelerated inference and adaptive view selection | Merges with one weight and repairs the resulting tree. |
| [enhancement](large/enhancement/) | Extends basement with additional search after local inference | Tests alternative merge weights, refines bridges between blocks and protects critical paths. |

Both entry points use the [shared FP32 decoder](models/inference/). After each edge selection, the decoder reuses unchanged graph attention rows. It falls back to dense computation if a shape-specific probe detects a mismatch.

## Installation

Use Linux, an NVIDIA GPU, Python development headers, CMake 3.18+, C++17 and OpenMP. Install a compatible CUDA build of PyTorch first. The tested environment uses Python 3.10, PyTorch 2.6.0, Triton 3.2.0 and NumPy 2.2.6.

```bash
python -m pip install -r requirements.txt
cmake -S . -B build -DPython3_EXECUTABLE="$(command -v python)" -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 3
```

The build uses PyTorch's pybind11 headers and writes modules to `large/native/`. For direct inference only, build target `routing_core`. Target `basement` also builds the partitioner. The full build supports both modes.

Download the [trained checkpoints](https://drive.google.com/drive/folders/123sZPDjG-jv74o_9MnTQup9z2sgM47lt?usp=sharing). Place each file at `save/beCalled/<weight>/trst30_<weight>b.pt`, e.g. `save/beCalled/0.5/trst30_0.5b.pt`, or supply the matching file with `--checkpoint`.

## Training

Skip this section to test the pretrained models. Run training from the repository root so the evaluator can load [libeval.so](algorithms/libeval.so). Install the additional training dependencies first.

```bash
python -m pip install matplotlib tensorboard
```

[train_lambda.py](train_lambda.py) uses PyTorch distributed training with NCCL and one process per GPU. This two-GPU example continues training a 10-pin model at $\lambda=0.5$.

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --master_port=10002 --nproc_per_node=2 train_lambda.py \
  --degree 10 --batch_size 2048 --weight 0.5
```

**Required checkpoint.** The example loads `save/train_loop/rsmt2_10_0.5b.pt` if present. Otherwise it requires `save/train_loop/rsmt2_10_0.4b.pt`. Both the Actor and Critic states are required. For weights 0.0 and 0.1 the initial checkpoint is `save/train_loop/rsmt10b.pt`. The separate [train_scratch.py](train_scratch.py) script contains a machine-specific checkpoint path. Review `pre_ckp_dir` before using it.

## Testing

Run the examples from the repository root with the 0.5 checkpoint installed. Use `--weight` to select another checkpoint from 0.0 to 0.9 in steps of 0.1.

### Direct inference

```bash
python inference_small.py --degree 30 --count 500 --batch 1000 --transform 8
python inference_small.py --input data/test_data/array_degree30_num10000.npy --out results/paper-input
```

The first command generates 500 uniform nets. The second processes the full test file. By default, the model evaluates eight transformed views and selects the lowest-cost tree for each original net. Use `--transform 1` for a single view.

### Divide and merge

```bash
python inference_large.py --mode basement --degree 1000 --capacity 45 --kind uniform --count 8
python inference_large.py --mode enhancement --degree 1000 --capacity 45 --kind uniform --count 8
```

Both commands test eight nets with a 30-pin model and up to 45 pins per block. The Actor accepts variable block sizes. The [view selection thresholds](large/calibration.json) were calibrated for this degree and capacity.

### Inputs and outputs

- `--input` accepts normalized NumPy coordinates shaped `[N, degree, 2]` or `[degree, 2]`. Put the source first and use distinct, finite points. `--count` applies only to generated nets.
- `--batch` limits GPU rows per batch. Multiple views or blocks can come from the same net.
- Each run writes a NumPy archive with points, ordered edges, scores and weight, plus `summary.csv` with mean scores, decoder row counts and warm routing time. Defaults are `results/small/`, `results/basement/` and `results/enhancement/`. Set `--out` to keep separate runs.

Run `python -m unittest discover -s tests -v` for input checks. To include GPU regression tests, install all ten checkpoints and run the following command.

```bash
TIMING_RST_FULL=1 TIMING_RST_LARGE=1 python -m unittest discover -s tests -v
```

## Results

### Evaluation metrics

The plots compare Timing-RST with [SALT](https://github.com/chengengjie/salt) on **uniform nets**, where pins are sampled independently across the unit square. Wirelength counts overlapping segments once. Radius measures the longest tree path from source $s$ to a sink.

$$
R(T)=\max_{v\in V\setminus\lbrace s\rbrace}d_T(s,v)
$$

Following Fig. 10, the horizontal axis shows wirelength relative to FLUTE and the vertical axis shows radius relative to CL (approximated by RSA). **Lower and farther left is better.** Each point represents one parameter setting. The large-net plot divides each mean by the corresponding reference mean.

### Small nets · 30 pins

Both methods use the same [10,000 test nets](data/test_data/array_degree30_num10000.npy). At $\lambda=0.5$, Timing-RST achieves mean wirelength **4.2672** and mean radius **1.3419**. At $\varepsilon=0.5$, SALT achieves **4.3694** and **1.3660**, respectively.

![30-pin uniform nets. Normalized wirelength and radius for Timing-RST and SALT with FLUTE and CL references.](results/fig10_degree30_ours_vs_salt.png)

[Parameter sweep](results/fig10_degree30_tradeoff.csv) · [FLUTE and CL references](results/fig10_degree30_flute_cl_points.csv)

### Large nets · 1,000 pins

This experiment extends the paper’s evaluation to **1,000 uniform nets** with 1,000 pins each. Both modes use the 30-pin model and a 45-pin block limit. Lines connect the non-dominated settings for each method.

![1,000-pin uniform nets. Normalized wirelength and radius for basement, enhancement and SALT with FLUTE and CL references.](results/degree1000/pareto_uniform.png)

**At a mean radius limit of 1.05 times the CL mean, enhancement uses 3.57% less wirelength than SALT.** The table selects the shortest mean wirelength among tested settings that satisfy this limit, without interpolation. Values use the original coordinate units.

| Method | Setting | Mean wirelength | Mean radius |
| --- | --- | ---: | ---: |
| basement | $\lambda=0.7$ | 24.7801 | 1.5119 |
| enhancement | $\lambda=0.4$ | **23.9320** | 1.5287 |
| SALT | $\varepsilon=0.15$ | 24.8190 | 1.5276 |

SALT reaches shorter wirelengths when the radius limit is relaxed. See the [parameter sweep](results/degree1000/comparison.csv), [reference means](results/degree1000/baselines.csv) and [reproduction instructions](results/degree1000/README.md).

## Runtime analysis

Each row compares **warm routing time per net** at fixed settings of $\lambda=0.5$ and $\varepsilon=0.15$. These settings do not enforce equal routing quality. We divide the elapsed time for one measured pass by 1,000 original nets. The small-net run uses the first 1,000 test nets.

| Pins | Timing-RST mode | Timing-RST (ms/net) | SALT (ms/net) | SALT time / Timing-RST time |
| ---: | --- | ---: | ---: | ---: |
| 30 | Direct (8 views) | 0.743 | **0.274** | 0.37× |
| 1,000 | basement | **27.36** | 42.03 | 1.54× |
| 1,000 | enhancement | 44.63 | **42.03** | 0.94× |

On 30-pin nets, SALT processes 2.71× as many nets per second as eight-view inference. On 1,000-pin nets, basement delivers 1.54× SALT’s throughput. The extra search in enhancement costs 17.27 ms per net over basement, bringing its runtime 6.2% above SALT.

- **Timing-RST** uses an RTX 6000 Ada with up to 1,000 rows per batch and six OpenMP threads for large-net CPU work. Timing includes transfers, decoding, scoring and any merging and repairs.
- **SALT** runs its upstream batch evaluator on a single Xeon Gold 6326 CPU thread with the default three refinement levels. One warm-up initializes the FLUTE tables per dataset. SALT routes each original net once and times `GetATree`.

The server was shared with other jobs. These measurements describe batch throughput. See the [timing data](results/runtime/timings.csv) and [benchmark protocol](results/runtime/README.md) for hardware and timing details.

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
