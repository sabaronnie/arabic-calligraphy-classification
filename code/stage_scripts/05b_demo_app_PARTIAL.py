# Extracted from colab_docs/colab_05_viz_demo_and_accuracy_experiments_code.md. Colab cell code: needs /content/work with the files that step lists; run in a Colab T4 notebook cell.
# NOTE: verdict() and main() were not stored verbatim in the original document; rewrite from the comment at the bottom.
"""Arabic calligraphy style classifier demo (EECE 693)."""
import sys
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoModel

CLASSES = ["Diwani", "Kufic", "Naskh", "Nasta'liq", "Ruq'ah", "Thuluth"]
TEMP, THRESH = 1.534, 0.76
PAD = (124, 116, 104)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

def load_model(path):
    bb = AutoModel.from_pretrained("facebook/dinov2-base").eval()
    st = torch.load(path, map_location="cpu")
    for layer, s in zip(bb.encoder.layer[-4:], st["blocks"]):
        layer.load_state_dict(s)
    bb.layernorm.load_state_dict(st["ln"])
    head = nn.Sequential(nn.Dropout(0.1), nn.Linear(1536, 6))
    head.load_state_dict(st["head"])
    return bb.to(DEV), head.eval().to(DEV)

def letterbox(im, size=224):
    im = im.convert("RGB"); w, h = im.size; s = size / max(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), PAD)
    canvas.paste(im, ((size - im.size[0]) // 2, (size - im.size[1]) // 2))
    return canvas

@torch.no_grad()
def predict(model, im):
    bb, head = model
    a = (np.asarray(letterbox(im), dtype=np.float32) / 255 - MEAN) / STD
    x = torch.from_numpy(a.transpose(2, 0, 1)).unsqueeze(0).to(DEV)
    h = bb(pixel_values=x).last_hidden_state
    logits = head(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1))
    p = torch.softmax(logits.float() / TEMP, 1)[0].cpu().numpy()
    return {c: float(v) for c, v in zip(CLASSES, p)}
# verdict(): best label if p >= THRESH, else "Not sure: leaning X ..."; main() = gradio Interface (Image -> Label + Textbox) or CLI self-test
