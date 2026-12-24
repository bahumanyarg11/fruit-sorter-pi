# Fruit sorter for the Raspberry Pi 5

Finds apples, potatoes and stones with a USB webcam, judges ripeness and defects, and can push items aside with a motor-driven paddle.

| Folder | What it is |
|---|---|
| `fruit_yolo/` | **Fruit Finder**, the newest website (port 8001). YOLO26n finds objects, MobileCLIP-S0 names them, and the models in `fruit_sorter/models` judge apples and potatoes. Never moves the motor. |
| `fruit_sorter/` | The first dashboard (port 8000), the quality models, and the paddle motor server (port 8765). |
| `firmware/` | Alternative motor control with an ESP32. |
| `training/` | The two YOLO26n training scripts (run on Kaggle with a T4 GPU) and the script that builds the list of names. |

## Install on the Pi

```bash
git clone https://github.com/bahumanyarg11/fruit-sorter-pi.git
cd fruit-sorter-pi
./install.sh
~/fruit_yolo/start.sh
```

Then open `http://<pi-address>:8001`. Stop it with `~/fruit_yolo/stop.sh`. An existing `~/fruit_sorter` is left as it is.

The first dashboard starts with `~/fruit_sorter/start_live.sh`. The websites have no login: use them only on a network you trust.

## Motor

`~/fruit_sorter/start_paddle.sh` starts the motor server. Wiring and limits are described at the top of `paddle_pi.py`. **Centre the paddle by hand first**: the program assumes it is centred at start.

## Results

On a small set of photos also used to choose the final setup, so expect somewhat less on a real webcam. Counted at detection threshold 0.25; the site starts at 0.3:

| Photos | Correct |
|---|---|
| Stones | 6 of 6 |
| Potatoes | 7 of 8 |
| Apples | 10 of 12 |
| Other scenes without a false alarm | 15 of 16 |

## Known limits

- Fruit Finder has been tested on a Mac, but not yet on the Pi with the live webcam.
- The potato rot check is unreliable: it has called clean potatoes rotten.
- `fruit_sorter/` is the 21 December version. The Pi runs a newer dashboard that is not in this repository yet.
- `fruit_demo.py` needs a `samples/` folder of test photos, which is not included.

## Training data

LVIS fruits and vegetables, trash-sort, fruit and vegetable image recognition, two rock classification sets, shells or pebbles, vegetable image dataset (all on Kaggle), and COCO val2017 for backgrounds. Slugs: `henningheyen/lvis-fruits-and-vegetables-dataset`, `codingbearhsun/trash-sort`, `kritikseth/fruit-and-vegetable-image-recognition`, `stealthtechnologies/rock-classification`, `salmaneunus/rock-classification`, `vencerlanz09/shells-or-pebbles-an-image-classification-dataset`, `misrakahmed/vegetable-image-dataset`.

Round 2 starts from the round 1 weights. The training code for the MobileNet quality models is not included.

## Licences

- Code and the YOLO26n model: AGPL-3.0 (see `LICENSE`). The model is fine-tuned from [Ultralytics](https://ultralytics.com/license) YOLO26n.
- `fruit_yolo/models/namer.onnx` is Apple's MobileCLIP-S0 image encoder, unmodified from the ONNX conversion at [Xenova/mobileclip_s0](https://huggingface.co/Xenova/mobileclip_s0); `names.npz` was computed with its text encoder. Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement: **non-commercial research use only**. See `licenses/`.
