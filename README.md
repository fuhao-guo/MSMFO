# MSMFO

**MSMFO: Multi-Scale Multi-Feature Optimization for Unsupervised Inspiratory-Expiratory CT Registration**

Official implementation of the paper submitted to the **Learn2Breath** sub-challenge of [Learn2Reg 2026](https://learn2reg.grand-challenge.org/).

MSMFO is a training-free, unsupervised deformable registration method for chest CT. It combines multi-scale MIND-SSC structural features, local normalized cross-correlation (LNCC), and lung-mask Dice overlap in a four-level coarse-to-fine optimization scheme with L2 gradient regularization of the displacement field.

---

## Highlights

- **Training-free**: no network training, no learned parameters.
- **Label-free at inference**: lung masks are obtained automatically by intensity thresholding and connected component analysis.
- **Fast**: approximately 60 s per EXP/INSP pair on a single RTX 4090.
- **Unimodal**: designed for intra-subject inspiratory-expiratory CT.

---

## Installation

### Requirements

- Python >= 3.8
- PyTorch >= 2.0.1
- CUDA >= 11.7 (GPU strongly recommended)
- NumPy, SciPy, SimpleITK

### Setup

```bash
git clone https://github.com/fuhao-guo/MSMFO.git
cd MSMFO
conda create -n msmfo python=3.10 -y
conda activate msmfo
pip install torch --index-url https://download.pytorch.org/whl/cu118
pip install numpy scipy SimpleITK
```

---

## Data preparation

Each case consists of one inspiratory (fixed) and one expiratory (moving) CT volume in NIfTI format:

```
data/
├── case_0001/
│   ├── insp.nii.gz     # fixed image
│   └── exp.nii.gz      # moving image
└── case_0002/
    ├── insp.nii.gz
    └── exp.nii.gz
```

Volumes are expected to be resampled to a common grid (`224 x 192 x 224`, 1.5 mm isotropic) before registration. Intensity truncation to `[-1000, -300]` HU and normalization are performed internally.

---

## Usage

Register a single pair:

```bash
python infer_convexadam.py \
    --fixed  data/case_0001/insp.nii.gz \
    --moving data/case_0001/exp.nii.gz \
    --outdir outputs/case_0001
```



### Arguments

| Argument | Description | Default |
|---|---|---|
| `--fixed` | Path to the fixed (inspiratory) volume | – |
| `--moving` | Path to the moving (expiratory) volume | – |
| `--outdir` | Output directory | `./outputs` |


### Outputs

```
outputs/case_0001/
└──  disp.nii.gz          # displacement field (3 channels, voxel units)

```

---

## Evaluation

To compute lobe Dice, fissure / costophrenic surface distances and the percentage of non-diffeomorphic volume (%NDV), use the official Learn2Breath evaluation scripts provided by the organizers.

---

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{guo2026msmfo,
  title     = {Multi-Scale Multi-Feature Optimization for Unsupervised
               Inspiratory-Expiratory {CT} Registration},
  author    = {Guo, Fuhao and Hu, Gang},
  booktitle = {Proceedings of the Learn2Reg Challenge, MICCAI 2026},
  series    = {Proceedings of Machine Learning Research},
  year      = {2026}
}
```

---

## Acknowledgements

This work was supported by NITFID, School of Statistics and Data Science, AAIS, LPMC, and KLMDASR, Nankai University.

---

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
