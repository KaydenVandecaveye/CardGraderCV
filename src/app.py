"""Web page for grading a card: front photo + back photo -> predicted PSA grade.

    python src/app.py                 # this computer only: http://127.0.0.1:7860
    python src/app.py --lan           # also phones on the same Wi-Fi (prints the address)
    python src/app.py --checkpoint path/to/best.pt

Everything runs on this computer; photos are not sent anywhere else.
"""

import argparse
import os
import socket

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import cv2
import gradio as gr

from card_crops import SIDES
from photo_crops import CardNotFound
from predict import CardGrader, load_photo

INTRO = """# Pokémon card grader
Add a photo of the front and the back of one card to get a predicted PSA grade.

**For a good photo:** lay the card flat on a plain surface that contrasts with its border, shoot from
straight above, fill most of the frame, and avoid glare and blur. Take the card out of its sleeve.
On a phone, tap the upload box and choose *Take Photo*."""

DISCLAIMER = ("This is a class project's estimate, not an official grade. The model learned from scans of "
              "cards in PSA slabs, so phone photos are harder for it.")


def photo_input(side):
    return gr.Image(label=f"{side.capitalize()} of the card", type="filepath", sources=["upload", "webcam"],
                    height=380, webcam_options=gr.WebcamOptions(
                        mirror=False, constraints={"video": {"facingMode": "environment",
                                                             "width": {"ideal": 3840}, "height": {"ideal": 2160}}}))


def summary(result):
    lines = [f"## Predicted grade: PSA {result.grade}",
             f"{result.confidence:.0%} sure of this exact grade, {result.within_one:.0%} sure it is within one grade."]
    if result.warnings:
        lines += ["**This prediction may be off:**", "\n".join(f"- {w}" for w in result.warnings)]
    lines.append("Check the green outlines below. If one doesn't follow the card's edge, retake that photo.")
    return "\n\n".join(lines)


def build(grader):
    def grade(front, back):
        missing = [s for s, path in zip(SIDES, (front, back)) if not path]
        if missing:
            raise gr.Error(f"Add a photo of the {' and the '.join(missing)} of the card.", print_exception=False)
        try:
            result = grader.grade(load_photo(front), load_photo(back))
        except (CardNotFound, ValueError) as e:
            raise gr.Error(str(e), duration=None, print_exception=False) from e
        rgb = [(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), label) for images, what in
               ((result.outlines, "photo, detected card"), (result.cards, "as the model sees it"))
               for side, img in images.items() for label in [f"{side.capitalize()}: {what}"]]
        probs = {f"PSA {g}": p for g, p in enumerate(result.probs, 1)}
        return (gr.update(value=summary(result), visible=True), gr.update(value=probs, visible=True),
                gr.update(value=rgb, visible=True))

    def hide():
        return [gr.update(visible=False)] * 3

    with gr.Blocks(title="Pokémon card grader", analytics_enabled=False, delete_cache=(600, 1800)) as demo:
        gr.Markdown(INTRO)
        with gr.Row():
            photos = [photo_input(side) for side in SIDES]
        button = gr.Button("Grade this card", variant="primary", size="lg")
        with gr.Row():
            text = gr.Markdown(visible=False)
            # no heading: it would name the top bar, which isn't always the predicted grade
            # (the model predicts the grade the card most likely reaches)
            label = gr.Label(label="Probability of each grade", num_top_classes=4, show_heading=False,
                             visible=False)
        gallery = gr.Gallery(label="What was cropped", columns=4, height="auto", object_fit="contain",
                             visible=False)
        gr.Markdown(DISCLAIMER)
        outputs = [text, label, gallery]
        button.click(grade, photos, outputs, api_name="grade", concurrency_limit=1)
        for photo in photos:                              # don't leave an old grade next to a new photo
            photo.input(hide, None, outputs, show_progress="hidden")
    return demo


def lan_address():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 80))                  # sends nothing, only picks the interface
            return s.getsockname()[0]
        except OSError:
            return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", help="trained best.pt (default: lowest validation MAE in runs/)")
    p.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--lan", action="store_true", help="let other devices on this network open the page")
    args = p.parse_args()
    try:
        grader = CardGrader(args.checkpoint, args.device)
    except (RuntimeError, FileNotFoundError) as e:
        raise SystemExit(str(e))
    print(f"Model: {grader.checkpoint}")
    if args.lan and lan_address():
        print(f"On your phone (same Wi-Fi): http://{lan_address()}:{args.port}", flush=True)
    build(grader).launch(server_name="0.0.0.0" if args.lan else "127.0.0.1", server_port=args.port,
                         share=False, max_file_size="40mb", show_error=True)


if __name__ == "__main__":
    main()
