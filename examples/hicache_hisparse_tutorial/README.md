# HiCache × HiSparse beginner lab

An interactive, offline HTML tutorial that walks through SGLang **HiCache** and **HiSparse**: why they exist, what is hard, how they are designed, which files implement them, and how a request actually runs.

The lab UI is in Chinese. The authoritative English references remain:

- [HiCache](https://docs.sglang.io/docs/advanced_features/hicache)
- [HiCache design](https://docs.sglang.io/docs/advanced_features/hicache_design)
- [HiCache best practices](https://docs.sglang.io/docs/advanced_features/hicache_best_practices)
- [HiSparse guide](https://docs.sglang.io/docs/advanced_features/hisparse_guide)
- [Beginner tutorial (docs)](https://docs.sglang.io/docs/advanced_features/hicache_hisparse_tutorial)

## Open the lab

Any static file server works. From this directory:

```bash
python3 -m http.server 8765
```

Then open `http://127.0.0.1:8765/` in a browser.

You can also open `index.html` directly as a `file://` page. Progress is stored in `localStorage` under `sglang-hicache-hisparse-lab-v1`.

## What the chapters cover

| Chapter | Topic |
| --- | --- |
| 0–1 | KV cache intuition; HiCache vs HiSparse |
| 2–6 | HiCache principle, hard parts, design, code map, request stepper |
| 7–11 | HiSparse principle, hard parts, design, code map, runtime stepper |
| 12–14 | Decision helper, launch commands, quizzes |

Simulators are schematic. They teach control flow and data placement, not exact kernel timings.

## Source files the lab points at

- `python/sglang/srt/mem_cache/hiradix_cache.py`
- `python/sglang/srt/managers/cache_controller.py`
- `python/sglang/srt/mem_cache/hicache_storage.py`
- `python/sglang/srt/managers/hisparse_coordinator.py`
- `python/sglang/srt/mem_cache/allocator/hisparse.py`
- `python/sglang/jit_kernel/hicache.py`
- `python/sglang/jit_kernel/hisparse.py`
