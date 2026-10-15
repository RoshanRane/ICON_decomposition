# Environments

Three conda environments were used. The files here are, in order of usefulness:

| File | Purpose |
|---|---|
| `icon.environment.yml` | Python 3.12: ICON, explanation backends, Experiments 1 and 3, all notebooks (Python 3.12.13 in the paper runs) |
| `fhhi.environment.yml` | Python 3.10: Experiment 2 data generation and VGG-16 training only (Python 3.10.20) |
| `icon-r.environment.yml` | R 4.3.3: Experiment 3 conditional-independence tests only |
| `lock/` | what the author's environments contained when the paper was finalised (conda export, `pip list`, R packages, runtime versions) |

```bash
conda env create -f environment/icon.environment.yml        # add fhhi / icon-r only if you run Experiment 2 / the CIT of Experiment 3
conda activate icon
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"   # avoids 'GLIBCXX_3.4.29 not found' when torch is imported on old clusters
python examples/demo_icon.py                                  # demo; needs only numpy, scipy, scikit-learn
```
The launcher scripts do the activation and the `LD_LIBRARY_PATH` line themselves (`experiments/_env.sh`).

**Demo and tests need only numpy, scipy and scikit-learn** (tested with scikit-learn 1.7.2 and 1.8.0 on Python 3.10 and 3.12); everything else is for
the experiments. ICON subclasses scikit-learn's private PLS implementation, so keep scikit-learn within 1.7-1.8 (the package warns otherwise).

Notes on the author's environments (`lock/`)
* The `icon` environment accumulated over time; its conda and pip metadata list `torch 2.10.0` (CPU build) next to a `torch 2.11.0+cu128`
  record, whereas `import torch` reports **2.11.0+cu130** (CUDA 13.0, cuDNN 9.19). `lock/icon.runtime-versions.txt` records the runtime
  values. The `fhhi` environment is consistent (torch 2.11.0+cu128). The short specifications above use the runtime versions with CUDA 12.8 wheels.
* Hardware and OS used: NVIDIA A100 and RTX 2080 Ti GPUs (driver 580), AlmaLinux 8.10 (kernel 4.18).

Install time: measured with a clean `conda env create` of `icon.environment.yml`: _to be filled in after the first clean-install test_.
