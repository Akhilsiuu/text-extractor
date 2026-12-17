import { useEffect, useMemo, useRef, useState } from "react";
import { renderLatexDocument } from "./latexPreview.js";

const SAMPLE_URL = "/sample-handwritten-math.png";

export default function App() {
  const fileInputRef = useRef(null);
  const videoRef = useRef(null);
  const streamRef = useRef(null);

  const [health, setHealth] = useState(null);
  const [engine, setEngine] = useState("local");
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [latex, setLatex] = useState("");
  const [title, setTitle] = useState("Math notes");
  const [status, setStatus] = useState("idle");
  const [message, setMessage] = useState("");
  const [usedEngine, setUsedEngine] = useState("");
  const [cameraOpen, setCameraOpen] = useState(false);
  const [dragOver, setDragOver] = useState(false);

  const preview = useMemo(() => renderLatexDocument(latex), [latex]);

  useEffect(() => {
    fetch("/api/health")
      .then((res) => res.json())
      .then((data) => {
        setHealth(data);
        setEngine("local");
      })
      .catch(() => {
        setMessage("The backend is not reachable. Start the Flask server and refresh.");
        setStatus("error");
      });
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      stopCamera();
    };
  }, [previewUrl]);

  function stopCamera() {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    setCameraOpen(false);
  }

  function acceptFile(nextFile) {
    if (!nextFile) return;
    if (!nextFile.type.startsWith("image/")) {
      setStatus("error");
      setMessage("Please choose an image file (PNG, JPEG, WEBP, or GIF).");
      return;
    }
    if (nextFile.size > 8 * 1024 * 1024) {
      setStatus("error");
      setMessage("The image is larger than 8 MB. Please upload a smaller photo.");
      return;
    }
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(nextFile);
    setPreviewUrl(URL.createObjectURL(nextFile));
    setStatus("idle");
    setMessage("");
  }

  async function loadSample() {
    try {
      const response = await fetch(SAMPLE_URL);
      if (!response.ok) throw new Error("Sample image is missing.");
      const blob = await response.blob();
      const sample = new File([blob], "sample-handwritten-math.png", { type: "image/png" });
      acceptFile(sample);
    } catch (error) {
      setStatus("error");
      setMessage(error.message || "Could not load the sample note.");
    }
  }

  async function openCamera() {
    if (!navigator.mediaDevices?.getUserMedia) {
      fileInputRef.current?.setAttribute("capture", "environment");
      fileInputRef.current?.click();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" } },
        audio: false,
      });
      streamRef.current = stream;
      setCameraOpen(true);
      requestAnimationFrame(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
      });
    } catch (_error) {
      fileInputRef.current?.setAttribute("capture", "environment");
      fileInputRef.current?.click();
    }
  }

  function capturePhoto() {
    const video = videoRef.current;
    if (!video) return;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth || 1280;
    canvas.height = video.videoHeight || 720;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob((blob) => {
      if (!blob) return;
      acceptFile(new File([blob], "camera-note.png", { type: "image/png" }));
      stopCamera();
    }, "image/png");
  }

  async function runOcr() {
    if (!file) {
      setStatus("error");
      setMessage("Upload or photograph a handwritten math note first.");
      return;
    }
    setStatus("ocr");
    setMessage("Reading the note and converting it to LaTeX…");
    const body = new FormData();
    body.append("image", file);
    body.append("engine", engine);
    try {
      const response = await fetch("/api/ocr", { method: "POST", body });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        setStatus("error");
        setMessage(data.error || "OCR failed. Try a clearer photo.");
        return;
      }
      setUsedEngine(data.engine || "");
      setLatex(data.latex || "");
      if (data.empty) {
        setStatus("empty");
        setMessage(data.warning || "No readable math was found in this image.");
        return;
      }
      setStatus("ready");
      setMessage(
        data.warning ||
          `Extracted LaTeX with ${labelForEngine(data.engine)}. Edit anything that looks off.`
      );
    } catch (_error) {
      setStatus("error");
      setMessage("Could not reach the OCR service. Is the Flask backend running?");
    }
  }

  async function exportPdf() {
    if (!latex.trim()) {
      setStatus("error");
      setMessage("There is no LaTeX to export yet. Scan a note or type an equation first.");
      return;
    }
    setStatus("pdf");
    setMessage("Building a clean PDF…");
    try {
      const response = await fetch("/api/export-pdf", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ latex, title }),
      });
      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        setStatus("error");
        setMessage(data.error || "PDF export failed.");
        return;
      }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "math-notes.pdf";
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
      setStatus("ready");
      setMessage("PDF downloaded.");
    } catch (_error) {
      setStatus("error");
      setMessage("Could not export the PDF.");
    }
  }

  const vision = health?.vision || {};
  const local = health?.local || {};
  const engines = [
    { id: "local", label: "Local Qwen3-VL" },
    { id: "pix2text", label: "Local Pix2Text" },
  ];
  if (vision.gemini) engines.push({ id: "gemini", label: "Gemini 3.5 Flash" });
  if (vision.openai) engines.push({ id: "openai", label: "GPT-4o vision" });

  return (
    <div className="page">
      <header className="hero">
        <p className="eyebrow">Handwritten math → LaTeX → PDF</p>
        <h1>Math Notes</h1>
        <p className="lede">
          Photograph a page of equations, review the extracted LaTeX, fix anything OCR missed,
          and export a clean PDF.
        </p>
        <div className="engine-row">
          <span className="pill">
            Local OCR: {local.vlm?.files_ready && local.vlm?.runtime_ready ? `${labelForEngine(local.vlm?.engine).replace("local ", "")} ready` : "Qwen3-VL setup needed"}
          </span>
          <span className="pill muted">
            Offline vision model on this PC — no API key
          </span>
        </div>
      </header>

      {message ? (
        <div className={`banner ${status === "error" || status === "empty" ? "bad" : "ok"}`} role="status">
          {message}
        </div>
      ) : null}

      <main className="layout">
        <section className="card">
          <h2>1. Scan a note</h2>
          <div
            className={`dropzone ${dragOver ? "over" : ""}`}
            onDragOver={(event) => {
              event.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(event) => {
              event.preventDefault();
              setDragOver(false);
              acceptFile(event.dataTransfer.files?.[0]);
            }}
          >
            {previewUrl ? (
              <img src={previewUrl} alt="Uploaded math note" className="note-preview" />
            ) : (
              <div className="drop-copy">
                <strong>Drop a photo here</strong>
                <span>PNG, JPEG, WEBP, or GIF up to 8 MB</span>
              </div>
            )}
          </div>

          <div className="actions">
            <button type="button" className="primary" onClick={() => fileInputRef.current?.click()}>
              Upload image
            </button>
            <button type="button" onClick={openCamera}>
              Use camera
            </button>
            <button type="button" className="ghost" onClick={loadSample}>
              Try sample note
            </button>
          </div>
          <input
            ref={fileInputRef}
            className="sr-only"
            type="file"
            accept="image/png,image/jpeg,image/webp,image/gif"
            onChange={(event) => acceptFile(event.target.files?.[0])}
          />

          {cameraOpen ? (
            <div className="camera">
              <video ref={videoRef} autoPlay playsInline muted />
              <div className="actions">
                <button type="button" className="primary" onClick={capturePhoto}>
                  Capture photo
                </button>
                <button type="button" onClick={stopCamera}>
                  Cancel
                </button>
              </div>
            </div>
          ) : null}

          <label className="field">
            OCR engine
            <select value={engine} onChange={(event) => setEngine(event.target.value)}>
              {engines.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.label}
                </option>
              ))}
            </select>
          </label>

          <button
            type="button"
            className="primary wide"
            onClick={runOcr}
            disabled={status === "ocr"}
          >
            {status === "ocr" ? "Scanning…" : "Convert to LaTeX"}
          </button>
        </section>

        <section className="card">
          <h2>2. Edit LaTeX</h2>
          <label className="field">
            Document title
            <input value={title} onChange={(event) => setTitle(event.target.value)} maxLength={80} />
          </label>
          <label className="field">
            Extracted LaTeX
            <textarea
              value={latex}
              onChange={(event) => setLatex(event.target.value)}
              placeholder="OCR output appears here. You can also type LaTeX directly."
              spellCheck="false"
            />
          </label>
          {!latex.trim() ? (
            <p className="hint">Nothing to preview yet. Scan a note or paste LaTeX to begin.</p>
          ) : (
            <p className="hint">
              {usedEngine ? `Last OCR engine: ${labelForEngine(usedEngine)}. ` : ""}
              Changes update the preview immediately.
            </p>
          )}
          <button type="button" className="primary wide" onClick={exportPdf} disabled={status === "pdf"}>
            {status === "pdf" ? "Exporting…" : "Export PDF"}
          </button>
        </section>

        <section className="card preview-card">
          <h2>3. Preview</h2>
          {preview.empty ? (
            <div className="empty-preview">Rendered equations will show here.</div>
          ) : (
            <div className="preview-body" dangerouslySetInnerHTML={{ __html: preview.html }} />
          )}
        </section>
      </main>
    </div>
  );
}

function labelForEngine(engine) {
  if (engine === "gemini") return "Gemini 3.5 Flash";
  if (engine === "openai") return "GPT-4o vision";
  if (engine === "pix2text") return "local Pix2Text";
  if (engine && engine.startsWith("qwen3-vl")) {
    const size = engine.split("-")[2];
    return size ? `local Qwen3-VL ${size.toUpperCase()}` : "local Qwen3-VL";
  }
  return engine || "OCR";
}
