#!/usr/bin/env python3
"""Rebuild fruit_yolo/models/names.npz, the list of things the naming model can recognise.

Edit THINGS, then run (needs: pip install numpy onnxruntime tokenizers):
    B=https://huggingface.co/Xenova/mobileclip_s0/resolve/main
    curl -L -o text.onnx $B/onnx/text_model_int8.onnx
    curl -L -o tokenizer.json $B/tokenizer.json
    python3 make_names.py
"""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

OUT = Path(__file__).resolve().parent.parent / "fruit_yolo/models/names.npz"
THINGS = {
    "apple": ["a red apple", "a green apple", "an apple fruit", "a rotten apple", "a hand holding an apple"],
    "potato": ["a potato", "a raw brown potato", "a dirty potato", "potatoes", "a hand holding a potato", "a rotten potato"],
    "stone": ["a stone", "a rock", "a grey pebble", "a rough rock", "stones", "a hand holding a stone"],
    "orange": ["an orange fruit", "a mandarin orange"], "tomato": ["a red tomato"], "onion": ["an onion", "a red onion"],
    "lemon": ["a yellow lemon", "a lime"], "pear": ["a green pear"], "carrot": ["a carrot"], "banana": ["a banana"],
    "kiwi": ["a brown fuzzy kiwi fruit"], "bottle": ["a plastic bottle", "a glass bottle"], "can": ["a metal drink can"],
    "cup": ["a cup or mug"], "brick": ["a brick"], "ball": ["a ball"],
    # an empty name means "nothing of interest": such boxes are not shown
    "": ["a person", "a human face", "an empty hand", "clothing", "a chair", "a wall", "a window", "a laptop", "a mobile phone",
         "a room", "a cardboard box", "a blurry background", "a computer mouse", "leaves and branches", "a cat", "a building", "a flower"],
}
PHOTO = ("a photo of {}.", "a blurry webcam photo of {}.", "a close-up photo of {}.")

tok, model = Tokenizer.from_file("tokenizer.json"), ort.InferenceSession("text.onnx")
labels, rows = [], []
for name, texts in THINGS.items():
    for text in texts:
        e = []
        for p in PHOTO:
            ids = tok.encode(p.format(text)).ids[:77]
            z = model.run(None, {model.get_inputs()[0].name: np.array([ids + [0] * (77 - len(ids))], np.int64)})[0][0]
            e.append(z / np.linalg.norm(z))
        m = np.mean(e, 0)
        labels.append(name)
        rows.append(m / np.linalg.norm(m))
np.savez(OUT, labels=np.array(labels), emb=np.array(rows, np.float32))
print(f"{len(labels)} descriptions saved to {OUT}")
