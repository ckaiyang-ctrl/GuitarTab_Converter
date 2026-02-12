#!/usr/bin/env python3
"""
Guitar Tab OCR - Convert guitar tab images/PDFs to ASCII text.

Supports two modes:
  1. Vision LLM (default) - Uses Claude or OpenAI vision APIs for high accuracy
  2. OCR fallback - Uses Tesseract for free offline processing (lower accuracy)

Usage:
  python guitar_tab_ocr.py input.png                    # Vision LLM mode (Claude)
  python guitar_tab_ocr.py input.pdf -o output.txt      # Save to file
  python guitar_tab_ocr.py input.jpg --mode ocr          # Tesseract fallback
  python guitar_tab_ocr.py input.png --provider openai   # Use GPT-4o instead
"""

import argparse
import base64
import io
import json
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Image / PDF preprocessing
# ---------------------------------------------------------------------------

def load_images_from_path(input_path: str) -> list[tuple[bytes, str]]:
    """Load image(s) from a file path. Returns list of (image_bytes, mime_type).

    Supports: PNG, JPG, JPEG, WEBP, GIF, BMP, TIFF, PDF (multi-page).
    """
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return _load_pdf_pages(path)
    elif suffix in (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff", ".tif"):
        mime = _mime_for_suffix(suffix)
        return [(path.read_bytes(), mime)]
    else:
        raise ValueError(f"Unsupported file type: {suffix}")


def _load_pdf_pages(pdf_path: Path) -> list[tuple[bytes, str]]:
    """Convert each PDF page to a PNG image."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise ImportError(
            "PyMuPDF is required for PDF support. Install with: pip install PyMuPDF"
        )

    doc = fitz.open(str(pdf_path))
    pages = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        # Render at 2x for better OCR quality
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        png_bytes = pix.tobytes("png")
        pages.append((png_bytes, "image/png"))
    doc.close()
    return pages


def _mime_for_suffix(suffix: str) -> str:
    mapping = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
        ".bmp": "image/bmp",
        ".tiff": "image/tiff",
        ".tif": "image/tiff",
    }
    return mapping.get(suffix, "image/png")


def preprocess_image(image_bytes: bytes) -> bytes:
    """Enhance image for better OCR: grayscale, contrast, denoise, sharpen.

    Returns PNG bytes of the processed image.
    """
    try:
        from PIL import Image, ImageEnhance, ImageFilter
    except ImportError:
        # If Pillow isn't available, return raw bytes
        return image_bytes

    img = Image.open(io.BytesIO(image_bytes))

    # Convert to grayscale
    img = img.convert("L")

    # Increase contrast
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(1.5)

    # Sharpen
    img = img.filter(ImageFilter.SHARPEN)

    # Slight denoise via median filter
    img = img.filter(ImageFilter.MedianFilter(size=3))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Vision LLM parser
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are an expert guitar tablature transcriber. Your task is to convert a guitar \
tab sheet image into clean ASCII text that a guitarist can read and play from.

Rules:
1. Reproduce the TAB notation exactly using standard 6-line ASCII tab format:
   e|---0---1---3---|
   B|---1---1---0---|
   G|---0---2---0---|
   D|---2---3---0---|
   A|---3---3---2---|
   E|---x---1---3---|

2. Include chord names above the TAB where they appear in the image.

3. For chord diagrams shown at the top, output them as ASCII chord boxes:
   Cadd9       Am7
   x32030      x02010

4. Preserve the song structure: label sections (Intro, Verse, Chorus, etc.) \
if visible.

5. Include lyrics (in their original language) aligned beneath the TAB \
where they appear.

6. For strumming patterns, use: D = down strum, U = up strum, x = muted strum.

7. If numbered notation (jianpu/简谱) is present, include it as a separate \
section labeled "Numbered Notation" using digits 1-7 with . for dots above/below.

8. Output ONLY the ASCII transcription. No explanations or commentary.

9. Use monospace-friendly formatting. Ensure alignment is preserved.
"""


def parse_with_vision_llm(
    image_bytes: bytes,
    mime_type: str,
    provider: str = "anthropic",
    model: str | None = None,
) -> str:
    """Send image to a vision LLM and get ASCII tab transcription."""

    b64 = base64.standard_b64encode(image_bytes).decode("ascii")

    if provider == "anthropic":
        return _call_anthropic(b64, mime_type, model or "claude-sonnet-4-20250514")
    elif provider == "openai":
        return _call_openai(b64, mime_type, model or "gpt-4o")
    else:
        raise ValueError(f"Unknown provider: {provider}")


def _call_anthropic(b64: str, mime_type: str, model: str) -> str:
    try:
        import anthropic
    except ImportError:
        raise ImportError(
            "anthropic package required. Install with: pip install anthropic"
        )

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "ANTHROPIC_API_KEY environment variable is not set. "
            "Get your key at https://console.anthropic.com/"
        )

    client = anthropic.Anthropic(api_key=api_key)

    # Map non-standard MIME types to ones Claude accepts
    supported_mimes = {"image/png", "image/jpeg", "image/gif", "image/webp"}
    if mime_type not in supported_mimes:
        mime_type = "image/png"

    message = client.messages.create(
        model=model,
        max_tokens=8192,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": mime_type,
                            "data": b64,
                        },
                    },
                    {
                        "type": "text",
                        "text": "Please transcribe this guitar tab sheet into ASCII text.",
                    },
                ],
            }
        ],
    )

    return message.content[0].text


def _call_openai(b64: str, mime_type: str, model: str) -> str:
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError(
            "openai package required. Install with: pip install openai"
        )

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY environment variable is not set. "
            "Get your key at https://platform.openai.com/"
        )

    client = OpenAI(api_key=api_key)

    data_url = f"data:{mime_type};base64,{b64}"

    response = client.chat.completions.create(
        model=model,
        max_tokens=8192,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": data_url, "detail": "high"},
                    },
                    {
                        "type": "text",
                        "text": "Please transcribe this guitar tab sheet into ASCII text.",
                    },
                ],
            },
        ],
    )

    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# OCR fallback parser
# ---------------------------------------------------------------------------

def parse_with_ocr(image_bytes: bytes) -> str:
    """Use Tesseract OCR to extract text from a guitar tab image.

    This is a basic fallback — it extracts raw text but cannot reliably
    reconstruct the spatial layout of TAB notation.
    """
    try:
        from PIL import Image
    except ImportError:
        raise ImportError("Pillow is required. Install with: pip install Pillow")

    try:
        import pytesseract
    except ImportError:
        raise ImportError(
            "pytesseract is required for OCR mode. "
            "Install with: pip install pytesseract\n"
            "Also install Tesseract: https://github.com/tesseract-ocr/tesseract"
        )

    img = Image.open(io.BytesIO(image_bytes))

    # Use both English and Chinese trained data for mixed content
    # --psm 6: assume a single uniform block of text
    custom_config = r"--oem 3 --psm 6 -l eng+chi_sim"

    try:
        text = pytesseract.image_to_string(img, config=custom_config)
    except pytesseract.TesseractError:
        # Fall back to English only if Chinese data isn't available
        custom_config = r"--oem 3 --psm 6 -l eng"
        text = pytesseract.image_to_string(img, config=custom_config)

    return _postprocess_ocr_text(text)


def _postprocess_ocr_text(raw: str) -> str:
    """Clean up common OCR artifacts in guitar tab text."""
    lines = raw.split("\n")
    cleaned = []

    for line in lines:
        # Fix common OCR misreads in tab lines
        # e.g., 'e|' misread as 'el', '—' instead of '-'
        line = line.replace("—", "-").replace("–", "-")
        line = line.replace("|", "|")  # fullwidth pipe to ASCII

        # Skip completely empty lines (but keep single empty lines for spacing)
        cleaned.append(line)

    # Remove excessive trailing blank lines
    while cleaned and cleaned[-1].strip() == "":
        cleaned.pop()

    return "\n".join(cleaned)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Convert guitar tab images/PDFs to ASCII text.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  %(prog)s tab_sheet.png                         # Claude vision (default)
  %(prog)s tab_sheet.pdf -o output.txt           # Save to file
  %(prog)s tab_sheet.jpg --mode ocr              # Tesseract fallback (free)
  %(prog)s tab_sheet.png --provider openai       # Use GPT-4o
  %(prog)s tab_sheet.png --model claude-sonnet-4-20250514  # Specific model
  %(prog)s page1.png page2.png                   # Multiple files
""",
    )

    parser.add_argument(
        "input",
        nargs="+",
        help="Input image or PDF file(s). Supports: PNG, JPG, WEBP, GIF, BMP, TIFF, PDF",
    )
    parser.add_argument(
        "-o", "--output",
        help="Output file path (default: print to stdout)",
    )
    parser.add_argument(
        "--mode",
        choices=["vision", "ocr"],
        default="vision",
        help="Parser mode: 'vision' uses LLM API (default), 'ocr' uses Tesseract",
    )
    parser.add_argument(
        "--provider",
        choices=["anthropic", "openai"],
        default="anthropic",
        help="Vision LLM provider (default: anthropic)",
    )
    parser.add_argument(
        "--model",
        help="Specific model name to use (default depends on provider)",
    )
    parser.add_argument(
        "--preprocess",
        action="store_true",
        default=False,
        help="Apply image preprocessing (grayscale, contrast, sharpen). "
             "Useful for low-quality scans.",
    )
    parser.add_argument(
        "--page",
        type=int,
        nargs="+",
        help="For PDFs: specific page numbers to process (1-indexed). "
             "Default: all pages.",
    )

    args = parser.parse_args()

    all_results: list[str] = []

    for input_file in args.input:
        try:
            images = load_images_from_path(input_file)
        except (FileNotFoundError, ValueError, ImportError) as e:
            print(f"Error loading {input_file}: {e}", file=sys.stderr)
            sys.exit(1)

        # Filter pages if specified
        if args.page:
            filtered = []
            for p in args.page:
                idx = p - 1  # Convert to 0-indexed
                if 0 <= idx < len(images):
                    filtered.append(images[idx])
                else:
                    print(
                        f"Warning: page {p} out of range (1-{len(images)}), skipping",
                        file=sys.stderr,
                    )
            images = filtered

        if not images:
            print(f"No pages to process for {input_file}", file=sys.stderr)
            continue

        for i, (img_bytes, mime_type) in enumerate(images):
            if len(images) > 1:
                label = f"--- Page {i + 1} of {Path(input_file).name} ---"
                all_results.append(label)

            # Optional preprocessing
            if args.preprocess:
                img_bytes = preprocess_image(img_bytes)

            try:
                if args.mode == "vision":
                    result = parse_with_vision_llm(
                        img_bytes, mime_type, args.provider, args.model
                    )
                else:
                    result = parse_with_ocr(img_bytes)
            except (ImportError, EnvironmentError) as e:
                print(f"Error: {e}", file=sys.stderr)
                sys.exit(1)
            except Exception as e:
                print(f"Error processing {input_file}: {e}", file=sys.stderr)
                sys.exit(1)

            all_results.append(result)

    output_text = "\n\n".join(all_results)

    if args.output:
        Path(args.output).write_text(output_text, encoding="utf-8")
        print(f"Output written to {args.output}", file=sys.stderr)
    else:
        print(output_text)


if __name__ == "__main__":
    main()
