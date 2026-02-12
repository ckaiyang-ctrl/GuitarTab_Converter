# Guitar Tab OCR

Convert guitar tab/chord sheet images and PDFs into ASCII text.

## How It Works

The script offers two parsing modes:

- **Vision LLM mode** (default) — Sends the image to Claude or GPT-4o, which understands the spatial layout and musical semantics. This produces the best results for complex sheets with chord diagrams, TAB notation, lyrics, and strumming patterns.
- **OCR mode** — Uses Tesseract for free offline processing. Works reasonably for clean, simple tabs but struggles with chord diagrams and precise spatial alignment.

## Setup

```bash
pip install -r requirements.txt
```

For Vision LLM mode, set your API key:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."   # For Claude (default)
# or
export OPENAI_API_KEY="sk-..."          # For GPT-4o
```

For OCR mode, install Tesseract:

```bash
# macOS
brew install tesseract tesseract-lang

# Ubuntu/Debian
sudo apt install tesseract-ocr tesseract-ocr-chi-sim

# Windows: download from https://github.com/UB-Mannheim/tesseract/wiki
```

## Usage

```bash
# Basic usage — image to stdout
python guitar_tab_ocr.py tab_sheet.png

# Save output to file
python guitar_tab_ocr.py tab_sheet.png -o output.txt

# Process a PDF (all pages)
python guitar_tab_ocr.py songbook.pdf -o tabs.txt

# Process specific PDF pages
python guitar_tab_ocr.py songbook.pdf --page 1 3 5

# Use GPT-4o instead of Claude
python guitar_tab_ocr.py tab_sheet.png --provider openai

# Free offline mode (lower accuracy)
python guitar_tab_ocr.py tab_sheet.png --mode ocr

# Enhance a low-quality scan before processing
python guitar_tab_ocr.py blurry_scan.jpg --preprocess

# Multiple files at once
python guitar_tab_ocr.py page1.png page2.png -o full_song.txt
```

## Example Output

Input: A chord/tab sheet image

Output:
```
Song: 爱我别走 (Love Me Don't Go)
Artist: 张震岳
Capo: None

Chords:
  Cadd9    Cadd9/B    Am7      Fmaj7
  x32030   x22030     x02010   xx3210

Intro:
e|---0-------0-------0-------0-------|
B|---3-------3-------1-------1-------|
G|---0-------0-------0-------2-------|
D|---2-------0-------2-------3-------|
A|---3-------2-------0---------------|
E|-----------------------------------|

...
```

## Supported Input Formats

| Format | Extension |
|--------|-----------|
| PNG | .png |
| JPEG | .jpg, .jpeg |
| WebP | .webp |
| GIF | .gif |
| BMP | .bmp |
| TIFF | .tiff, .tif |
| PDF | .pdf (requires PyMuPDF) |

## Limitations

- **Vision LLM mode** requires an API key and incurs per-call costs (~$0.01-0.10 per page)
- **OCR mode** cannot reliably reconstruct TAB spatial alignment or read chord diagrams
- Very low resolution or heavily stylized images may produce errors
- The LLM may occasionally hallucinate notes — always verify against the original
