"""Demo Gradio : segmentation de polypes. Lancer : python -m app.app"""
import numpy as np
import cv2
import gradio as gr
import torch

from src.dataset import load_split, read_image, read_mask
from src.metrics import binary_metrics
from src.models import build_model
from src.predict import predict_mask
from src.utils import ROOT, load_config

MODELS = {"U-Net ResNet34 (E2)": "e2_unet_aug", "SegFormer B0 (E4)": "e4_segformer_aug"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_cache = {}


def get_model(label):
    """Charge (et met en cache) le modele choisi."""
    if label not in _cache:
        exp = MODELS[label]; cfg = load_config(ROOT / "configs" / f"{exp}.yaml", inference=True)
        m = build_model(cfg["model"], pretrained=False).to(DEVICE)
        m.load_state_dict(torch.load(ROOT / "checkpoints" / exp / "best.pth", map_location=DEVICE))
        _cache[label] = (m.eval(), cfg["img_size"])
    return _cache[label]


def segment(image, gt_image, model_label, tta):
    if image is None:
        raise gr.Error("Deposez une image de coloscopie.")
    model, size = get_model(model_label)
    mask, _, dt = predict_mask(model, image, size, DEVICE, tta=tta)
    over = image.copy()
    over[mask == 1] = (0.6 * over[mask == 1] + 0.4 * np.array([255, 0, 0])).astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(over, cnts, -1, (0, 255, 0), max(2, image.shape[1] // 300))
    info = f"Surface du polype : {100 * mask.mean():.2f} % | Temps d'inference : {1000 * dt:.1f} ms ({DEVICE.type})"
    if gt_image is not None:
        gt = (cv2.cvtColor(gt_image, cv2.COLOR_RGB2GRAY) > 127).astype(np.uint8) if gt_image.ndim == 3 else (gt_image > 127).astype(np.uint8)
        if gt.shape == mask.shape:
            info += f" | Dice = {binary_metrics(mask, gt)['dice']:.3f}"
        else:
            info += " | (masque de verite ignore : taille differente)"
    return over, mask * 255, info


def build_ui():
    examples = [[str(p)] for p in load_split("test").image_path[:6]]
    with gr.Blocks(title="Segmentation de polypes") as ui:
        gr.Markdown("# Segmentation de polypes colorectaux\n"
                    "**Outil de recherche, pas un dispositif medical.** Modeles entraines sur Kvasir-SEG.")
        with gr.Row():
            with gr.Column():
                img = gr.Image(label="Image de coloscopie", type="numpy")
                gt = gr.Image(label="Masque de verite (optionnel)", type="numpy")
                model = gr.Dropdown(list(MODELS), value=list(MODELS)[0], label="Modele")
                tta = gr.Checkbox(False, label="TTA (retournements, plus lent)")
                btn = gr.Button("Segmenter", variant="primary")
            with gr.Column():
                out_over = gr.Image(label="Superposition (masque + contour)")
                out_mask = gr.Image(label="Masque binaire")
                out_txt = gr.Textbox(label="Resultats")
        gr.Examples(examples, inputs=[img], label="Exemples du jeu de test")
        btn.click(segment, [img, gt, model, tta], [out_over, out_mask, out_txt])
    return ui


if __name__ == "__main__":
    build_ui().launch()
