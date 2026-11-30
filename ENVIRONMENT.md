# Recorded runtime

The frozen primary run used:

- Windows 11;
- Python 3.11.15;
- NumPy 2.4.3;
- PyTorch 2.11.0+cu128;
- Matplotlib 3.11.0;
- Shapely 2.1.2;
- NVIDIA GeForce RTX 5060 Laptop GPU.

`requirements.txt` lists Python-package dependencies only. Python 3.11.15 is a runtime prerequisite and must be installed separately. Install a PyTorch build compatible with the authorised CPU/CUDA environment before running the full workflow. The local `+cu128` build identifier is retained here rather than silently converted into a claim that an arbitrary PyTorch wheel is numerically identical.

The verification gate establishes exact tensor repetition only for the recorded same-environment configuration. It does not promise bitwise equality across different GPUs, CUDA versions, operating systems, BLAS implementations or dependency versions.
