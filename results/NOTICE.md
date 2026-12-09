# Third-party material in this release

The code of this repository is under the licence in `LICENSE`. A few shipped files are derived from
third-party datasets. They stay under the terms of their sources. No dataset image file is shipped.

## Label extracts: `results/labels_mini/`

| File | What it is | Source | Terms |
|---|---|---|---|
| `psg_mini.json` | Category lists and the panoptic segment records (category, area, flags) of 40 held-out images. No pixels, no masks. | OpenPSG annotations, built on the COCO 2017 annotations | COCO annotations: Creative Commons Attribution 4.0. OpenPSG: see the terms of the OpenPSG project. |
| `ade_mini.json` | Category list and the object boxes of 40 validation images. No pixels, no masks. | ADE20K (ADEChallengeData2016, instance annotations) | ADE20K terms of use: non-commercial research and educational purposes. |

These two files exist so that Supp. Table S3 can be rebuilt without downloading the datasets.
If you use them, cite the datasets and follow their terms.

## Photo crops inside `assets/care_method.png`

The method figure embeds three small, low-resolution photo crops taken from images of the
datasets used in the paper. They illustrate the task and remain under the terms of their source datasets
(COCO images: the terms of use of the COCO dataset and of the original photo owners; ADE20K images: the
ADE20K terms of use).

## Run logs: `results/runs/`

The logs hold model answers, scores and timings. They refer to dataset images by file name only
(for example `val2017/000000129492.jpg` or `ADE_val_00001847.jpg`). The answers name object categories
of the datasets and box coordinates. The same holds for `results/expected/supp_qual.json`.

## Models

The logs were produced with Qwen2.5-VL-3B-Instruct, Qwen2.5-VL-7B-Instruct, Qwen2.5-VL-32B-Instruct-AWQ
and OWLv2 (`google/owlv2-base-patch16-ensemble`). No model weights are shipped. Each model has its own
licence on its model card.
