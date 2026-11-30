# Third-party notices and distribution checks

## RRDB / ESRGAN

The local `code/M2_roof_sr/network_rrdb.py` is a study-specific reimplementation of the residual-in-residual dense-block generator architecture attributed in its source comments to:

Xintao Wang et al., *ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks*, ECCV Workshops 2018. https://doi.org/10.1007/978-3-030-11021-5_5

The reference implementation of this architecture is distributed in XPixelGroup/BasicSR under the Apache License 2.0 (https://github.com/XPixelGroup/BasicSR, file `basicsr/archs/rrdbnet_arch.py`). The local file was written for this study and is not a copy of the upstream source.

The final experiment uses `scale=2, nf=32, nb=3, gc=16`, replaces the final layer with zero initialisation and adds the same clipped affine base used by the small CNN. These are study-specific changes, not an official ESRGAN checkpoint or training recipe.

## NumPy / PyTorch / Matplotlib / Shapely

These remain external dependencies and are not vendored here. Their names and versions are recorded for environment reproduction; no dependency licence texts are redistributed by this package.

## Imagery and annotations

No satellite/UAV images, CRASAR data, building polygons or derived NPZ pairs are included. Their availability and distribution rights require separate author/rightsholder confirmation. Inclusion of this code package must not be interpreted as permission to redistribute those data.
