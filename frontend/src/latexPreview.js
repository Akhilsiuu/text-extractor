import katex from "katex";

const TOKEN = /\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\$([^$\n]+?)\$|\\\(([\s\S]+?)\\\)/g;

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function renderMath(tex, displayMode) {
  try {
    return katex.renderToString(tex, {
      displayMode,
      throwOnError: false,
      strict: "ignore",
      trust: false,
      output: "html",
    });
  } catch (error) {
    return `<span class="math-error">${escapeHtml(error.message || "Could not render this equation.")}</span>`;
  }
}

export function renderLatexDocument(source) {
  const text = source || "";
  if (!text.trim()) {
    return { html: "", empty: true, errors: [] };
  }

  const errors = [];
  let html = "";
  let cursor = 0;
  let matched = false;

  for (const match of text.matchAll(TOKEN)) {
    matched = true;
    if (match.index > cursor) {
      html += `<p class="prose">${escapeHtml(text.slice(cursor, match.index)).replace(/\n/g, "<br />")}</p>`;
    }
    const display = match[1] ?? match[2];
    const inline = match[3] ?? match[4];
    if (display != null) {
      html += `<div class="math-display">${renderMath(display, true)}</div>`;
    } else if (inline != null) {
      html += `<span class="math-inline">${renderMath(inline, false)}</span>`;
    }
    cursor = match.index + match[0].length;
  }

  if (!matched) {
    const looksLikeMath = /\\[a-zA-Z]+|[_^=]/.test(text);
    if (looksLikeMath) {
      html = `<div class="math-display">${renderMath(text, true)}</div>`;
    } else {
      html = `<p class="prose">${escapeHtml(text).replace(/\n/g, "<br />")}</p>`;
    }
  } else if (cursor < text.length) {
    html += `<p class="prose">${escapeHtml(text.slice(cursor)).replace(/\n/g, "<br />")}</p>`;
  }

  return { html, empty: false, errors };
}
