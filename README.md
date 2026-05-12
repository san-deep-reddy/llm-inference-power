# LLM Inference Power

Tools and experiments for **measuring power draw and performance** while running large language model (LLM) inference across **datacenter GPUs**, **Intel accelerators**, **AMD ROCm**, and **edge** devices (for example Raspberry Pi with PMIC logging). The project pairs inference workloads (often via **vLLM**) with platform-specific power telemetry and stores outputs for analysis.

**Repository:** [san-deep-reddy/llm-inference-power](https://github.com/san-deep-reddy/llm-inference-power)

---

## Highlights

- **Nvidia:** Inference scripts and a NVML-based power probe (`Nvidia/profiler.py`) for sampling GPU power, memory, and utilization during runs.
- **Intel:** CMake/Python bindings and helpers for GPU power readouts alongside inference workflows (`Intel/`).
- **AMD:** Profiling utilities aligned with ROCm-style testing (`AMD/`).
- **Edge:** PMIC ADC sampling on Raspberry Pi (`Edge/pi5/power_metrics.py`) plus example result CSVs under `Edge/results/`.
- **API / hosted models:** `online_test.py` benchmarks OpenAI-compatible chat APIs and records latency/throughput-oriented metrics.
- **Analysis:** Jupyter notebooks and CSV aggregates under `Results/` for exploring inference and power data.

---

## Repository layout

| Path | Purpose |
|------|--------|
| `Utils/` | Shared helpers (dataset, model loading, parsing, result I/O). |
| `Script/` | Shell drivers for scaling and batch experiment sweeps. |
| `Setup/` | Example `download.sh` for pulling Hugging Face models. |
| `Nvidia/` | CUDA-focused experiments, NVML profiling, historical scripts. |
| `Intel/` | XPU-oriented build and monitoring code. |
| `AMD/` | ROCm-oriented profiling scripts. |
| `Edge/` | Edge device power logging and result exports. |
| `Results/` | Notebooks and aggregated CSVs from experiments. |

---

## Requirements

- **Python:** `>= 3.12` (see `pyproject.toml`).
- **Package manager:** [uv](https://github.com/astral-sh/uv) is supported via `uv.lock` at the repo root.
- **Hardware-specific:** CUDA-capable GPUs, Intel XPU stack, AMD ROCm, or edge hardware as appropriate for the subdirectory you use. Full vLLM/NVIDIA stacks often need additional packages beyond the minimal root `pyproject.toml`; see `Nvidia/requirements/requirements.txt` for a frozen environment used in prior experiments.

---

## Quick start (root environment)

From the repository root:

```bash
uv sync
```

For vLLM-based sweeps and vendor profilers (installs a larger stack; versions may need tuning for your CUDA/ROCm):

```bash
uv sync --extra gpu
uv run python synthetic_test.py
```

Set `LLM_INFER_PLATFORM` to `cuda` (default), `rocm`, or `xpu` to select the profiler implementation under `Nvidia/`, `AMD/`, or `Intel/`. For reproducible NVIDIA environments, `Nvidia/requirements/requirements.txt` remains a pinned reference.

For API benchmarking (minimal `pyproject.toml` dependencies):

```bash
uv run python online_test.py --help
```

Platform-specific scripts may need to be run from their respective folders with the correct virtual environment and drivers installed. Use `Script/*.sh` as entry points for larger sweeps once paths and models match your machine.

---

## Model downloads

`Setup/download.sh` lists example Hugging Face model IDs and uses `huggingface-cli download`. Ensure you are logged in (`huggingface-cli login`) and have accepted any gated model licenses before downloading.

---

## Accelerator reference (peak specs)

Rough vendor-reported **tensor / compute** figures and **TDP** for context when comparing power envelopes. Values are **not** measured by this repo; see vendor documentation for definitions.

| Accelerator | FP32 | RT32 | FP16 | BF16 | FP8 | INT8 | TDP |
|-------------|------|-----|------|------|-----|------|-----|
| NVIDIA A100 SXM 40GB | 19.5 | 156 | 312 | 312 | | 624 | 400W |
| NVIDIA H100 | 67 | 989 | 1,979 | 1,979 | | 3,958 | 700W |
| AMD MI250 | 90.5 | | 362.1 | 362.1 | | 362.1 | 560W |
| AMD MI300X | 163.4 | 653.7 | 1,300 | | 2610 | 2,600 | 750W |
| Groq | | | | 188 | | 755 | |
| SambaNova SN30 | | | | 660 | | | |
| Graphcore Bow Pod64 | | | | 250 | | | |
| Habana Gaudi-1 | | | | 150 | | | |

---

## Results and notebooks

- `Results/Data_Analysis.ipynb` — exploratory analysis of inference/power data.
- `Results/Dataset_test_analysis.ipynb` — dataset-focused test analysis.
- CSV exports (for example `dataset_inference_results.csv`, `Results/synthetic_inference_results.csv`) are produced by experiment pipelines for offline plotting and tables.

---

## Contributing

Issues and pull requests are welcome. When adding a new platform or workload, document **how power is sampled**, **environment constraints**, and **how to reproduce** a minimal run in your PR description.

---

## Citation

If you use this project in research, please link to the repository and cite the specific commit or release you used.
