# PR #6243 neighbor type grouping benchmark

## Workload

The benchmark uses the first frame of `examples/water/data/data_3/set.000` from DeePMD-kit. It repeats the periodic cell 1³, 2³, and 3³ times and builds the extended neighbor list with `VesinNeighborList(skin=0.0)`, a 5.0 Å cutoff, FP32 coordinates, and one frame per call. All inputs have 138 neighbor slots, with `-1` for padding. The one-type case assigns all atoms to type 0 (`sel=[138]`), the two-type case keeps the original water labels (`sel=[46, 92]`), and the three-type case relabels every second hydrogen as type 2 (`sel=[46, 46, 46]`). The coordinates and cells are identical across type counts at each size. These cases isolate the type-count variable on a realistic neighbor topology.

The harness loads each `nlist_distinguish_types` implementation directly from Git. The tiled baseline is `9ae748f200b718681475da38aea924f68ffd03ab` and the flattened candidate is `b8e4a0be2e010f1546e0af80ffbd9fc18fc974a6`. The review follow-up `21eebcd8380da61ecf3548c9893d55bc41cd1730` makes test-only changes. For each case the harness checks exact equality on the same input. The grouping paths reuse one prebuilt neighbor list. The combined CUDA path calls Vesin on every timed iteration and then groups the neighbors using the `dpmodel` implementation with torch tensors. Exact equality is checked on a shared build because fresh CUDA Vesin builds can assign different indices to the same ghost images.

## Measurement

Runs used WSL2 on an AMD Ryzen 9 7945HX and an NVIDIA GeForce RTX 4060 Laptop GPU with 8 GiB and driver 617.71. The benchmark uses one CPU compute thread, five warm-up calls per implementation, and 17 paired wall-clock samples that alternate baseline-first and candidate-first. CUDA calls synchronize before the elapsed time is recorded. The timings exclude setup, input conversions, and tracing. They include the returned neighbor tensor and, for CUDA, synchronization. No model inference is timed.

The CUDA peak is the additional `torch.cuda.max_memory_allocated` above live allocations immediately before an isolated call. The CPU peak is the growth of the process RSS high-water mark for one full-sized call in a fresh process after a small kernel warm-up. The CPU estimate includes allocator and native-library behavior and has page-level resolution. Cached or already resident memory can make this delta smaller than the size of temporary allocations. The largest tiled CPU runs approached the WSL memory limit and incurred memory pressure, so their absolute timings are specific to this host. TF receives `int32` atom types, while NumPy, PyTorch, and Paddle use `int64`. Compare peak deltas within a path and backend.

## Reproduce

Use a Linux environment with the #6243 checkout installed, including its PyTorch, Paddle, and JAX-to-TensorFlow dependencies. The [script](../scripts/pr6243_nlist_benchmark.py) loads both implementations with `git show`, so fetch the baseline and candidate commits into the checkout if using a shallow clone. The [raw results](../logs/pr6243_nlist_benchmark.json) record the source SHAs, software versions, device, dimensions, and individual samples.

```bash
DEEPMD_REPO=/path/to/deepmd-kit
BENCH=scripts/pr6243_nlist_benchmark.py

for path in numpy torch-array-cpu pytorch-cpu paddle-cpu jax2tf-cpu \
            torch-array-cuda pytorch-cuda vesin-plus-grouping; do
  python "$BENCH" --repo "$DEEPMD_REPO" --path "$path" > "$path.jsonl"
done

for path in numpy torch-array-cpu pytorch-cpu paddle-cpu jax2tf-cpu; do
  for size in small medium large; do
    for types in 1 2 3; do
      for mode in baseline candidate; do
        python "$BENCH" --repo "$DEEPMD_REPO" --path "$path" \
          --size "$size" --types "$types" --peak-only "$mode"
      done
    done
  done
done > cpu-peaks.jsonl
```

## Results

Timings are median [p25-p75] in milliseconds. Peak values are additional MiB and use the path-specific metrics described above.

### dpmodel / NumPy (CPU)

| Size | Local / extended atoms | Types | Tiled ms | Gather ms | Tiled peak MiB | Gather peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| small | 192 / 7,076 | 1 | 0.527 [0.483-0.601] | 0.233 [0.222-0.270] | 11.7 | 1.5 |
| small | 192 / 7,076 | 2 | 1.023 [0.914-1.084] | 0.634 [0.578-0.713] | 12.2 | 1.8 |
| small | 192 / 7,076 | 3 | 1.462 [1.363-1.479] | 0.986 [0.820-1.105] | 12.6 | 2.0 |
| medium | 1,536 / 34,896 | 1 | 48.831 [45.729-50.589] | 1.847 [1.692-1.927] | 421.1 | 14.0 |
| medium | 1,536 / 34,896 | 2 | 57.296 [50.966-71.186] | 4.155 [4.096-4.471] | 425.2 | 15.2 |
| medium | 1,536 / 34,896 | 3 | 51.148 [50.514-53.593] | 5.286 [5.170-5.436] | 425.4 | 17.2 |
| large | 5,184 / 84,938 | 1 | 549.760 [511.450-626.928] | 17.849 [16.722-20.387] | 2749.5 | 45.4 |
| large | 5,184 / 84,938 | 2 | 410.060 [379.108-483.478] | 27.109 [26.115-32.203] | 3415.7 | 56.4 |
| large | 5,184 / 84,938 | 3 | 421.241 [406.788-507.069] | 34.359 [33.049-34.799] | 3413.0 | 56.2 |

### dpmodel / torch arrays (CPU)

| Size | Local / extended atoms | Types | Tiled ms | Gather ms | Tiled peak MiB | Gather peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| small | 192 / 7,076 | 1 | 0.612 [0.577-0.791] | 0.319 [0.310-0.380] | 12.2 | 1.8 |
| small | 192 / 7,076 | 2 | 1.050 [1.019-1.306] | 0.723 [0.651-0.815] | 13.0 | 2.2 |
| small | 192 / 7,076 | 3 | 1.669 [1.632-1.885] | 1.436 [1.181-1.620] | 13.0 | 2.5 |
| medium | 1,536 / 34,896 | 1 | 227.666 [218.204-242.844] | 2.728 [2.558-3.051] | 421.5 | 17.2 |
| medium | 1,536 / 34,896 | 2 | 222.066 [221.109-225.167] | 5.387 [5.014-5.715] | 427.2 | 17.5 |
| medium | 1,536 / 34,896 | 3 | 236.430 [219.330-245.867] | 7.695 [6.863-8.189] | 429.5 | 20.5 |
| large | 5,184 / 84,938 | 1 | 2245.952 [2174.115-2714.480] | 32.610 [29.069-36.257] | 3376.5 | 45.5 |
| large | 5,184 / 84,938 | 2 | 2138.200 [2084.251-2411.931] | 34.182 [33.626-37.370] | 2908.0 | 59.0 |
| large | 5,184 / 84,938 | 3 | 2151.539 [2085.684-2335.320] | 73.219 [69.829-77.358] | 3134.0 | 70.2 |

### PyTorch (CPU)

| Size | Local / extended atoms | Types | Tiled ms | Gather ms | Tiled peak MiB | Gather peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| small | 192 / 7,076 | 1 | 0.413 [0.407-0.478] | 0.214 [0.208-0.235] | 11.5 | 0.8 |
| small | 192 / 7,076 | 2 | 0.676 [0.665-0.708] | 0.460 [0.438-0.484] | 11.8 | 1.2 |
| small | 192 / 7,076 | 3 | 0.938 [0.881-1.053] | 0.658 [0.637-0.688] | 12.2 | 1.8 |
| medium | 1,536 / 34,896 | 1 | 242.909 [223.410-250.830] | 2.083 [1.711-2.586] | 420.0 | 10.2 |
| medium | 1,536 / 34,896 | 2 | 223.143 [217.385-227.531] | 3.718 [3.215-3.787] | 420.8 | 11.8 |
| medium | 1,536 / 34,896 | 3 | 218.087 [216.466-225.504] | 4.834 [4.487-4.942] | 427.2 | 13.8 |
| large | 5,184 / 84,938 | 1 | 2258.668 [2164.858-2720.550] | 7.926 [7.256-8.526] | 3292.5 | 36.8 |
| large | 5,184 / 84,938 | 2 | 2052.167 [1910.285-2229.411] | 13.409 [12.862-13.740] | 3403.0 | 43.5 |
| large | 5,184 / 84,938 | 3 | 2091.526 [1861.596-2261.110] | 17.250 [16.849-18.049] | 2881.5 | 45.5 |

### Paddle eager (CPU)

| Size | Local / extended atoms | Types | Tiled ms | Gather ms | Tiled peak MiB | Gather peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| small | 192 / 7,076 | 1 | 13.125 [12.889-13.379] | 0.635 [0.618-0.651] | 21.2 | 1.5 |
| small | 192 / 7,076 | 2 | 14.600 [13.868-14.843] | 1.260 [1.228-1.329] | 21.2 | 2.0 |
| small | 192 / 7,076 | 3 | 14.580 [14.509-14.781] | 1.758 [1.725-1.795] | 21.5 | 2.2 |
| medium | 1,536 / 34,896 | 1 | 514.245 [512.575-536.500] | 4.441 [3.996-4.542] | 823.0 | 10.5 |
| medium | 1,536 / 34,896 | 2 | 516.296 [513.754-535.969] | 8.191 [7.852-8.406] | 822.8 | 12.8 |
| medium | 1,536 / 34,896 | 3 | 545.279 [524.496-575.170] | 12.058 [11.565-12.441] | 823.0 | 13.0 |
| large | 5,184 / 84,938 | 1 | 5352.750 [5230.647-5459.352] | 38.650 [36.139-41.888] | 5955.5 | 35.5 |
| large | 5,184 / 84,938 | 2 | 4863.316 [4781.924-4969.193] | 52.490 [51.858-53.408] | 5970.2 | 43.0 |
| large | 5,184 / 84,938 | 3 | 5031.944 [4911.090-5328.848] | 63.512 [62.786-64.814] | 5958.8 | 43.0 |

### JAX-to-TF dynamic trace (CPU)

| Size | Local / extended atoms | Types | Tiled ms | Gather ms | Tiled peak MiB | Gather peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| small | 192 / 7,076 | 1 | 0.681 [0.651-0.801] | 0.569 [0.541-0.735] | 6.5 | 0.8 |
| small | 192 / 7,076 | 2 | 1.301 [1.280-1.490] | 1.459 [1.298-1.871] | 6.5 | 0.8 |
| small | 192 / 7,076 | 3 | 1.749 [1.732-1.888] | 1.654 [1.612-1.965] | 6.5 | 0.8 |
| medium | 1,536 / 34,896 | 1 | 20.622 [20.129-21.333] | 3.923 [3.659-4.071] | 216.5 | 5.8 |
| medium | 1,536 / 34,896 | 2 | 26.943 [26.789-27.552] | 8.515 [8.430-8.786] | 227.8 | 7.2 |
| medium | 1,536 / 34,896 | 3 | 28.960 [28.720-29.218] | 11.779 [11.609-12.023] | 216.5 | 7.8 |
| large | 5,184 / 84,938 | 1 | 167.461 [166.522-172.572] | 11.738 [11.574-12.202] | 1755.0 | 18.2 |
| large | 5,184 / 84,938 | 2 | 184.990 [180.455-190.908] | 28.378 [27.739-28.795] | 1753.8 | 24.8 |
| large | 5,184 / 84,938 | 3 | 195.203 [194.514-197.400] | 39.324 [38.822-39.809] | 1763.8 | 25.2 |

### dpmodel / torch arrays (CUDA)

| Size | Local / extended atoms | Types | Tiled ms | Gather ms | Tiled peak MiB | Gather peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| small | 192 / 7,076 | 1 | 0.371 [0.340-0.462] | 0.372 [0.329-0.420] | 11.8 | 1.5 |
| small | 192 / 7,076 | 2 | 0.629 [0.586-0.720] | 0.556 [0.501-0.616] | 12.0 | 1.7 |
| small | 192 / 7,076 | 3 | 0.816 [0.789-0.907] | 0.844 [0.764-0.947] | 12.2 | 1.9 |
| medium | 1,536 / 34,896 | 1 | 2.468 [2.390-2.585] | 0.688 [0.668-0.701] | 421.3 | 12.4 |
| medium | 1,536 / 34,896 | 2 | 2.734 [2.662-2.941] | 1.158 [0.933-1.320] | 423.0 | 14.0 |
| medium | 1,536 / 34,896 | 3 | 3.090 [2.983-3.201] | 1.247 [1.217-1.309] | 424.6 | 15.6 |
| large | 5,184 / 84,938 | 1 | 14.862 [14.621-15.119] | 1.214 [1.196-1.274] | 3400.5 | 40.5 |
| large | 5,184 / 84,938 | 2 | 15.629 [15.515-15.810] | 2.221 [2.182-2.349] | 3405.0 | 45.0 |
| large | 5,184 / 84,938 | 3 | 16.624 [16.534-16.752] | 3.208 [3.152-3.272] | 3410.5 | 50.5 |

### PyTorch (CUDA)

| Size | Local / extended atoms | Types | Tiled ms | Gather ms | Tiled peak MiB | Gather peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| small | 192 / 7,076 | 1 | 0.305 [0.292-0.345] | 0.289 [0.263-0.307] | 11.3 | 1.0 |
| small | 192 / 7,076 | 2 | 0.465 [0.449-0.500] | 0.457 [0.441-0.550] | 11.5 | 1.2 |
| small | 192 / 7,076 | 3 | 0.531 [0.490-0.566] | 0.506 [0.494-0.648] | 11.7 | 1.4 |
| medium | 1,536 / 34,896 | 1 | 2.069 [1.914-2.165] | 0.413 [0.405-0.460] | 416.6 | 7.7 |
| medium | 1,536 / 34,896 | 2 | 2.223 [2.177-2.440] | 0.740 [0.703-0.775] | 418.2 | 9.3 |
| medium | 1,536 / 34,896 | 3 | 2.248 [2.196-2.439] | 0.793 [0.761-0.928] | 419.9 | 10.9 |
| large | 5,184 / 84,938 | 1 | 14.164 [14.084-14.230] | 0.686 [0.672-0.770] | 3385.3 | 25.9 |
| large | 5,184 / 84,938 | 2 | 14.703 [14.611-14.767] | 1.229 [1.203-1.342] | 3390.7 | 31.4 |
| large | 5,184 / 84,938 | 3 | 15.278 [15.219-15.352] | 1.761 [1.713-1.813] | 3396.2 | 36.8 |

### Vesin build + dpmodel grouping (CUDA)

| Size | Local / extended atoms | Types | Tiled ms | Gather ms | Tiled peak MiB | Gather peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| small | 192 / 7,076 | 1 | 2.548 [2.420-2.785] | 2.423 [2.344-2.553] | 12.1 | 1.7 |
| small | 192 / 7,076 | 2 | 2.894 [2.630-3.043] | 2.774 [2.640-3.035] | 12.3 | 1.9 |
| small | 192 / 7,076 | 3 | 3.089 [2.923-3.132] | 3.132 [2.730-3.293] | 12.5 | 2.1 |
| medium | 1,536 / 34,896 | 1 | 5.379 [5.170-5.569] | 3.796 [3.542-3.920] | 423.2 | 14.3 |
| medium | 1,536 / 34,896 | 2 | 4.924 [4.818-5.047] | 3.461 [3.350-3.642] | 424.8 | 15.9 |
| medium | 1,536 / 34,896 | 3 | 5.357 [5.253-5.498] | 3.783 [3.635-3.958] | 426.5 | 17.5 |
| large | 5,184 / 84,938 | 1 | 19.041 [18.915-19.375] | 5.568 [5.409-5.740] | 3406.6 | 46.6 |
| large | 5,184 / 84,938 | 2 | 19.057 [18.805-19.236] | 5.690 [5.564-5.945] | 3412.0 | 52.0 |
| large | 5,184 / 84,938 | 3 | 19.872 [19.617-20.102] | 6.427 [6.121-6.574] | 3416.6 | 56.6 |
