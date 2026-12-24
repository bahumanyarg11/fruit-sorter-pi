#!/usr/bin/env python3
"""Rebuild fruit_yolo/models/names.npz (things the naming model can recognise) and states.npz (ripe, raw, rotten).

Edit THINGS or STATES, then run (needs: pip install numpy onnxruntime tokenizers):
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
    "orange": ["an orange fruit", "a mandarin orange"], "tomato": ["a red tomato", "a green tomato", "a rotten tomato", "tomatoes", "a hand holding a tomato"], "onion": ["an onion", "a red onion"],
    "lemon": ["a yellow lemon", "a lime"], "pear": ["a green pear"], "carrot": ["a carrot"], "banana": ["a banana"],
    "kiwi": ["a brown fuzzy kiwi fruit"], "bottle": ["a plastic bottle", "a glass bottle"], "can": ["a metal drink can"],
    "cup": ["a cup or mug"], "brick": ["a brick"], "ball": ["a ball"],
    # an empty name means "nothing of interest": such boxes are not shown
    "": ["a person", "a human face", "an empty hand", "clothing", "a chair", "a wall", "a window", "a laptop", "a mobile phone",
         "a room", "a cardboard box", "a blurry background", "a computer mouse", "leaves and branches", "a cat", "a building", "a flower"],
}
# how ripe or rotten an apple, tomato or potato looks (saved to states.npz)
STATES = {"apple":{"rotten":["a rotten apple","a decayed apple with brown rot","a mouldy apple","an old shrivelled brown apple","an apple with a large brown rotten spot","a half-rotten apple"],
 "ripe":["a ripe red apple","a fresh shiny apple","a fresh ripe apple","a ripe yellow and red apple","a healthy red apple"],
 "raw":["an unripe green apple","a green apple","a raw green apple","a granny smith apple","a small unripe apple on a tree"]},
"tomato":{"rotten":["a rotten tomato","a decayed tomato with black rot","a mouldy tomato","an old shrivelled wrinkled tomato","a tomato with a large brown rotten spot","a tomato with blight","a red tomato with a black rotten spot on the bottom","a tomato with blossom end rot","a tomato with white mould"],
 "ripe":["a ripe red tomato","a fresh shiny tomato","a fresh ripe tomato","a healthy red tomato","a ripe tomato on the vine"],
 "raw":["an unripe green tomato","a green tomato","a raw green tomato","a pale green unripe tomato","small unripe tomatoes on a plant"]},
"potato":{"rotten":["a rotten potato","a decayed potato with black rot","a mouldy potato","a potato with soft rot","a cut potato with brown rot inside","a diseased potato"],
 "good":["a fresh potato","a clean raw potato","a healthy brown potato","a pile of fresh potatoes","a potato with soil on it","a washed yellow potato"],
 "raw":["a green unripe potato","a potato with green skin","a potato turned green"]}}
PHOTO = ("a photo of {}.", "a blurry webcam photo of {}.", "a close-up photo of {}.")

tok, model = Tokenizer.from_file("tokenizer.json"), ort.InferenceSession("text.onnx")


def embed(text):
    e = []
    for p in PHOTO:
        ids = tok.encode(p.format(text)).ids[:77]
        z = model.run(None, {model.get_inputs()[0].name: np.array([ids + [0] * (77 - len(ids))], np.int64)})[0][0]
        e.append(z / np.linalg.norm(z))
    m = np.mean(e, 0)
    return m / np.linalg.norm(m)


def save(path, groups):
    pairs = [(name, embed(text)) for name, texts in groups.items() for text in texts]
    np.savez(path, labels=np.array([n for n, _ in pairs]), emb=np.array([e for _, e in pairs], np.float32))
    print(f"{len(pairs)} descriptions saved to {path}")


save(OUT, THINGS)
save(OUT.with_name("states.npz"), {f"{fruit}/{state}": texts for fruit, d in STATES.items() for state, texts in d.items()})
