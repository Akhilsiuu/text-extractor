# Math Notes

Scan handwritten math notes, convert them to LaTeX, edit the equations with a live preview, and export a clean PDF.

## Stack

- Backend: Python Flask
- Frontend: React (Vite)
- Local math OCR: [Pix2Text](https://github.com/breezedeus/Pix2Text) (no paid API key)
- Optional vision OCR: Gemini if `GEMINI_API_KEY` is set, or GPT-4o if `OPENAI_API_KEY` is set
- Preview: KaTeX
- PDF: server-side render of the edited LaTeX

API keys are read only from environment variables. The app never stores keys in the project. If no key is set, local Pix2Text still runs.

## Requirements

- Python 3.10+
- Node.js 18+
- Network access on the first OCR run so Pix2Text can download its models

## Setup

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r backend\requirements.txt
cd frontend
npm install
npm run build
cd ..
```

On macOS or Linux, activate the virtualenv with `source .venv/bin/activate` and use `/` in paths.

## Run

```powershell
.\.venv\Scripts\activate
python backend\app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). If that port is already taken, set `PORT` first, for example `$env:PORT = "5055"`.

The first conversion can take a while because Pix2Text downloads formula-recognition models into the user cache (not into this repository).

### Optional vision keys

```powershell
$env:GEMINI_API_KEY = "your-key"
# or
$env:OPENAI_API_KEY = "your-key"
python backend\app.py
```

When a key is present, the UI offers that vision engine. Local Pix2Text remains available.

### Frontend development

In one terminal, start Flask as above. In another:

```powershell
cd frontend
npm run dev
```

Then open [http://127.0.0.1:5173](http://127.0.0.1:5173). Vite proxies `/api` to Flask.

## Use

1. Upload a photo of handwritten math, use the camera, or try the sample note (`samples/handwritten-math.png`).
2. Convert the image to LaTeX.
3. Edit the LaTeX; the KaTeX preview updates as you type.
4. Export a PDF of the edited equations.

Uploads are limited to 8 MB and must be PNG, JPEG, WEBP, or GIF.

## Limits

- Pix2Text is trained mostly on printed and rendered formulas, so messy handwriting may need manual correction.
- PDF export uses Matplotlib mathtext, which covers common school and undergraduate notation. Exotic TeX packages may render as source text in the PDF even if KaTeX can preview them.
- Camera capture needs browser permission and HTTPS or localhost.
