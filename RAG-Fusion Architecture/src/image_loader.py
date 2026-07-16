"""
Multi-modal source: turn images into searchable text (+ keep the image itself).

This implements TWO of the three multi-modal approaches:

  Approach 1 (caption + OCR):  a vision model looks at each image and writes both
      a short DESCRIPTION (what it shows) and a TRANSCRIPTION of any text in it.
      That combined text is embedded like any other chunk, so images become
      findable through the normal text pipeline. Both caption AND OCR come from a
      single vision call — no separate OCR engine needed.

  Approach 3 (store & return the image):  each document carries the image's file
      path (`image_path`). It's stored in the index metadata, so when a chunk is
      retrieved the app can hand back the actual image to display.

Output shape matches every other loader, plus two extra keys:
    {"source", "doc_id", "text", "source_type": "image", "image_path"}

Uses your existing OpenAI vision model (config.VISION_MODEL) — no new dependency.
"""
import os
import glob
import base64
import mimetypes

from openai import OpenAI

import config

_client = OpenAI(api_key=config.OPENAI_API_KEY)

_IMAGE_EXTS = ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.gif", "*.bmp")

_VISION_PROMPT = (
    "Look at this image and produce TWO things:\n"
    "1) Description: 1-3 sentences describing what the image shows (diagram, "
    "screenshot, logo, photo, chart, etc.) and its key visual elements.\n"
    "2) Text: transcribe VERBATIM any text visible in the image; if there is no "
    "text, write 'none'.\n"
    "Respond exactly in this format:\nDescription: <...>\nText: <...>"
)


def _data_uri(path: str) -> str:
    """Read an image file and encode it as a base64 data URI for the vision API."""
    mime = mimetypes.guess_type(path)[0] or "image/jpeg"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def caption_and_ocr(path: str) -> str:
    """Ask the vision model for a description + OCR transcription of one image."""
    resp = _client.chat.completions.create(
        model=config.VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": _VISION_PROMPT},
                {"type": "image_url", "image_url": {"url": _data_uri(path)}},
            ],
        }],
        temperature=0.0,
    )
    return resp.choices[0].message.content.strip()


def load_single_image(path: str) -> list[dict]:
    """Turn ONE image into a searchable document that also remembers its file path."""
    name = os.path.basename(path)
    described = caption_and_ocr(path)
    # Prefix with the filename so a query mentioning the image name can match too.
    text = f"[Image: {name}]\n{described}"
    return [{
        "source": name,
        "doc_id": name,
        "text": text,
        "source_type": "image",
        "image_path": os.path.abspath(path),   # Approach 3: keep the image reference
    }]


def load_image_documents(image_dir: str) -> list[dict]:
    """Caption + OCR every image in image_dir. One document per image."""
    paths = []
    for ext in _IMAGE_EXTS:
        paths.extend(glob.glob(os.path.join(image_dir, ext)))
    docs: list[dict] = []
    for path in sorted(paths):
        print(f"  [image] describing {os.path.basename(path)} ...")
        docs.extend(load_single_image(path))
    return docs
