# DOPi validation on 2026-12-09

MI300X on gfx942, PyTorch 2.10.0+rocm7.0 and Triton 3.6.0. The configuration uses 512×288 input, a 64-frame streaming window, the original BF16 encoder stride and one-frame lookahead.

The passing run created an empty Triton cache and rebuilt the priority specialization. It used an isolated copy of the validated Inductor snapshot. Each run verified its live code-object hashes. The normalized ISA and executable ELF `.text` match the historical priority object.

| Sequence | Repeat | Full frames | Full-window FPS | P95 frame time | Maximum sampled depth error | Old outlier error |
|---|---:|---:|---:|---:|---:|---:|
| Courthouse | 1 | 286 | 47.844 | 21.134 ms | 0.0934% | 0.0123% |
| University | 1 | 324 | 47.959 | 21.081 ms | 0.2010% | 0.0059% |
| Courthouse | 2 | 286 | 48.086 | 21.018 ms | 0.1302% | 0.0142% |
| University | 2 | 324 | 47.989 | 21.083 ms | 0.1619% | 0.0062% |

Every run met 47 FPS. The sample contains 20 frames per run. No sampled pixel exceeded 1% relative depth error in the passing validation.

## Reference snapshot

Archive `mi300x-priority-reference-inductor-2026-12-09.tar.gz`
SHA-256 `1ad013f922e77aac0e0575750da156c0c04b4e581037749a16d6f7649fbefed0`

The trusted archive is retained on DOPi under `.mi300x/frozen-priority-2026-12-09/` in the experiment checkout. Extract the archive and pass the resulting `inductor` directory to the runner.

## Both caches empty

The all-cold experiment reproduced the attention instructions and met 47 FPS in all four runs. It was rejected on depth with a maximum sampled error of 33.76% and a maximum prior-outlier error of 33.76%.
