<div align="center">

# MARS: What Retrieval Signals Are Hidden in Multimodal Large Language Models for Text-Video Retrieval?

<p align="center">
    <img src="assets/mars_overview.png" width="900" style="margin-bottom: 0.2;"/>
</p>

</div>

<div align="center">

[![EMNLP 2026](https://img.shields.io/badge/EMNLP%202026-Main-blue)](https://aclanthology.org/2026.emnlp-main.1347/)
[![arXiv](https://img.shields.io/badge/arXiv-2609.02565-b31b1b.svg)](https://arxiv.org/abs/2609.02565)
[![GitHub](https://img.shields.io/badge/💻%20GitHub-Code-green)](https://github.com/sejong-rcv/MARS)
[![Dataset](https://img.shields.io/badge/🤗%20Dataset-MARS%20Data-ffca28)](https://huggingface.co/datasets/77UCME77/MARS-Data)

</div>

> **TL;DR.** MARS scores a video-text pair with **M learnable retrieval slots**
> instead of one pooled embedding. Each slot reads its own **learned weighted sum
> over all 28 decoder layers** rather than only the last hidden state, and a
> **hard-negative slot loss** makes the slots divide the confusable negatives
> among themselves. Only LoRA adapters, the slot embeddings, and the per-slot
> fusion weights are trained — about 3.9% of parameters.

# 📢 News
- [x] Accepted to the Main Conference of [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1347/)
- [x] Release the paper on [arXiv](https://arxiv.org/abs/2609.02565)
- [x] Release the trained checkpoints on [HuggingFace](https://huggingface.co/datasets/77UCME77/MARS-Data)
- [x] Release the code

# 🔥 Getting Started

## 🔨 Installation

* **Requirements:** Python 3.10, CUDA 12.1, 2 GPUs with ≥40GB each.

```bash
git clone https://github.com/sejong-rcv/MARS.git && cd MARS
conda create -n mars python=3.10 && conda activate mars
bash setup.sh
```

`setup.sh` installs torch 2.5.1 (cu121), transformers 4.48.3, flash-attn
2.7.4.post1, peft, and timm. `av`, `decord`, `imageio`, and `opencv-python` are
required **even if you only train on precomputed features** —
`videochat_flash/mm_utils.py` imports them at module load time.

## 🎞 Dataset & Models

### Dataset

* We evaluate on four text-video retrieval benchmarks: **DiDeMo**,
  **ActivityNet Captions**, **LSMDC**, and **MSRVTT**.

* Preprocessed video features and annotations are available at
  [🤗 77UCME77/MARS-Data](https://huggingface.co/datasets/77UCME77/MARS-Data).

* To extract features yourself, place the raw videos under
  `data/<DATASET>/videos/` and run:

  ```bash
  DATASET=DiDeMo NUM_CHUNK=4 GPUS=0,1,2,3 bash scripts/extract.sh
  ```

  This shards the video list across GPUs and writes one `.pth` per video.

* Once completed, your directory structure should look like this:

~~~~
├── data
   ├── DiDeMo
      ├── videos
      ├── features
      └── didemo_ret_{train,test}.json

   ├── ActivityNet
      ├── videos
      ├── features
      ├── anet_ret_train.json
      └── anet_ret_val_1.json

   ├── LSMDC
      ├── videos
      ├── features
      ├── lsmdc_ret_train.json
      └── lsmdc_ret_test_1000.json

   └── MSRVTT
      ├── videos
      ├── features
      └── msrvtt_ret_{train,test}.json
~~~~

Any other location works via `--data_root` (scripts accept `DATA_ROOT=...`).

### Model

* Download the **VideoChat-Flash-Qwen2-7B_res448** backbone into `./pretrained`:

~~~~
├── pretrained
   └── VideoChat-Flash-Qwen2-7B_res448
~~~~

* Any other location works via `MODEL_PATH=/your/path`.

* Trained MARS checkpoints for each dataset are available at
  [🤗 77UCME77/MARS-Data](https://huggingface.co/datasets/77UCME77/MARS-Data).
  Place them under `./checkpoint`:

~~~~
├── checkpoint
   ├── didemo.pth
   ├── activitynet.pth
   ├── lsmdc.pth
   └── msrvtt.pth
~~~~

## 📊 Results

Text-to-video (T2V) and video-to-text (V2T) recall on the standard test splits.
Each row is reproduced by the linked script.

| Dataset | Script | M | T2V R@1 | R@5 | R@10 | V2T R@1 | R@5 | R@10 |
|---|---|:-:|--:|--:|--:|--:|--:|--:|
| DiDeMo      | [`scripts/didemo.sh`](scripts/didemo.sh)           | 4 | **79.7** | 92.3 | 95.5 | 75.7 | 92.4 | 95.4 |
| ActivityNet | [`scripts/activitynet.sh`](scripts/activitynet.sh) | 4 | **75.7** | 93.0 | 96.8 | 73.2 | 92.6 | 97.0 |
| LSMDC       | [`scripts/lsmdc.sh`](scripts/lsmdc.sh)             | 4 | **51.0** | 70.9 | 78.8 | 50.0 | 71.5 | 79.0 |
| MSRVTT      | [`scripts/msrvtt.sh`](scripts/msrvtt.sh)           | 3 | **61.6** | 83.6 | 89.1 | 59.0 | 85.0 | 91.0 |

Slot similarities are combined with uniform weights (β = 1/M); β is not learned.

## 🚀 Training

Each script is self-contained and reproduces one row of the table above. All four
share the same entry point; MSRVTT additionally passes `--multi_positive`.

```bash
bash scripts/didemo.sh
bash scripts/activitynet.sh
bash scripts/lsmdc.sh
bash scripts/msrvtt.sh
```

Override any of these environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `GPUS` | `0,1` | `CUDA_VISIBLE_DEVICES` value |
| `NPROC` | `2` | processes for `torchrun` |
| `PORT` | per script | `torchrun --master_port` |
| `DATA_ROOT` | `./data` | dataset root |
| `MODEL_PATH` | `./pretrained/VideoChat-Flash-Qwen2-7B_res448` | backbone |
| `OUTPUT_DIR` | `./checkpoint/mars_<dataset>` | checkpoints and `eval.txt` |
| `USE_WANDB` | `0` | set to `1` to log to Weights & Biases |

## 📑 Evaluation

```bash
DATASET=DiDeMo M=4 CKPT=./checkpoint/didemo.pth bash scripts/eval.sh
```

---

# Acknowledgements 👍

* Source code is built upon [BLiM](https://github.com/mlvlab/BLiM) (ICCV 2025)
  and [LamRA](https://github.com/Code-kunkun/LamRA) (CVPR 2025).

* The backbone is [VideoChat-Flash](https://github.com/OpenGVLab/VideoChat-Flash).

* We thank the creators of the benchmarks this work builds on:
  [DiDeMo](https://github.com/LisaAnne/LocalizingMoments),
  [ActivityNet Captions](https://cs.stanford.edu/people/ranjaykrishna/densevid/),
  [LSMDC](https://sites.google.com/site/describingmovies/),
  and [MSRVTT](https://www.microsoft.com/en-us/research/publication/msr-vtt-a-large-video-description-dataset-for-bridging-video-and-language/).

# Citation 🎓

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{jung-etal-2026-mars,
    title = "{MARS}: What Retrieval Signals Are Hidden in Multimodal Large Language Models for Text-Video Retrieval?",
    author = "Jung, Uicheol  and
      Hong, Juyoung  and
      Lim, Geuntaek  and
      Choi, Yukyung",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.1347/",
    doi = "10.18653/2026.emnlp-main.1347",
    pages = "30716--30730"
}
```

# License 📄

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file
for details.
