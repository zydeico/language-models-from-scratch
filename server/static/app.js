"use strict";
/* lmfs chat GUI -- vanilla JS, no build step, no external dependencies.
   Talks to POST /chat/stream on this same private server and renders SSE
   chunks as a typewriter. Falls back to a plain error bubble if the
   server is unreachable. History lives in memory only. */

const $ = (id) => document.getElementById(id);
const chatEl = $("chat"), inputEl = $("input"), sendBtn = $("send");
const history = []; // [{role, content}] sent with every request
let busy = false;

// --- theme (remembered locally) -------------------------------------------
const savedTheme = localStorage.getItem("lmfs-theme");
if (savedTheme) document.documentElement.dataset.theme = savedTheme;
$("theme-toggle").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  localStorage.setItem("lmfs-theme", next);
});

// --- model info / demo banner ----------------------------------------------
async function loadHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    $("model-info").textContent =
      `${data.model} · ${data.mode} mode · ${data.device}` +
      (data.checkpoint ? ` · ${data.checkpoint}` : "");
    $("demo-banner").hidden = !data.demo;
    $("status").textContent = `server ok (${data.mode})`;
  } catch (_) {
    $("model-info").textContent = "server unreachable";
    $("status").textContent = "server unreachable";
  }
}
loadHealth();

// --- controls ----------------------------------------------------------------
function bindSlider(id, labelId, format) {
  const el = $(id), label = $(labelId);
  const update = () => { label.textContent = format(parseFloat(el.value)); };
  el.addEventListener("input", update); update();
  return () => parseFloat(el.value);
}
const getTemperature = bindSlider("temperature", "temperature-value", (v) => v.toFixed(2));
const getTopP = bindSlider("top-p", "top-p-value", (v) => v.toFixed(2));
const getMaxTokens = bindSlider("max-tokens", "max-tokens-value", (v) => String(Math.round(v)));

inputEl.addEventListener("input", () => {
  const text = inputEl.value;
  const estimate = text ? Math.max(1, Math.round(text.length / 4)) : 0;
  $("token-counter").textContent = `~${estimate} tokens`;
});
inputEl.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    $("composer").requestSubmit();
  }
});

// --- markdown-lite (escaped first, then code blocks / inline code / bold) ----
function escapeHtml(text) {
  return text.replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}
function renderMarkdownLite(text) {
  const parts = text.split(/```(\w*)\n?([\s\S]*?)(?:```|$)/g);
  let html = "";
  for (let i = 0; i < parts.length; i += 3) {
    const prose = escapeHtml(parts[i] || "")
      .replace(/`([^`]+)`/g, '<code class="inline-code">$1</code>')
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    if (prose.trim()) html += prose.split(/\n{2,}/).map((p) => `<p>${p}</p>`).join("");
    if (parts[i + 2] !== undefined && parts[i + 2] !== "") {
      html += `<pre><code>${escapeHtml(parts[i + 2].replace(/\n$/, ""))}</code></pre>`;
    }
  }
  return html || "<p></p>";
}

// --- bubbles ------------------------------------------------------------------
function addBubble(role, text) {
  $("empty-state")?.remove();
  const row = document.createElement("div");
  row.className = `row ${role}`;
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  const body = document.createElement("div");
  body.innerHTML = renderMarkdownLite(text);
  bubble.appendChild(body);
  const meta = document.createElement("div");
  meta.className = "meta";
  const who = document.createElement("span");
  who.textContent = role === "user" ? "You" : "Assistant";
  const copy = document.createElement("button");
  copy.type = "button"; copy.className = "copy-btn"; copy.textContent = "Copy";
  copy.addEventListener("click", async () => {
    await navigator.clipboard.writeText(body.dataset.raw || text);
    copy.textContent = "Copied";
    setTimeout(() => { copy.textContent = "Copy"; }, 1200);
  });
  meta.append(who, copy);
  bubble.appendChild(meta);
  row.appendChild(bubble);
  chatEl.appendChild(row);
  row.scrollIntoView({ behavior: "smooth", block: "end" });
  return { body, bubble };
}

$("clear-chat").addEventListener("click", () => {
  history.length = 0;
  chatEl.innerHTML = "";
  inputEl.focus();
});
document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    inputEl.value = chip.textContent.trim();
    inputEl.dispatchEvent(new Event("input"));
    $("composer").requestSubmit();
  });
});

// --- sending + SSE streaming ---------------------------------------------------
async function sendMessage(text) {
  history.push({ role: "user", content: text });
  addBubble("user", text);
  const { body } = addBubble("assistant", "");
  body.classList.add("cursor");
  let reply = "";
  try {
    const res = await fetch("/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        temperature: getTemperature(),
        top_p: getTopP(),
        max_tokens: Math.round(getMaxTokens()),
        messages: [
          { role: "system", content: $("system-prompt").value.trim() },
          ...history,
        ],
      }),
    });
    if (!res.ok || !res.body) {
      const detail = await res.text().catch(() => "");
      throw new Error(`HTTP ${res.status} ${detail.slice(0, 200)}`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";
      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed.startsWith("data:")) continue;
        const data = trimmed.slice(5).trim();
        if (data === "[DONE]") continue;
        try {
          const chunk = JSON.parse(data);
          const delta = chunk.delta || "";
          if (delta) {
            reply += delta;
            body.innerHTML = renderMarkdownLite(reply);
            body.dataset.raw = reply;
            chatEl.lastElementChild?.scrollIntoView({ block: "end" });
          }
        } catch (_) { /* ignore partial/keepalive lines */ }
      }
    }
    if (!reply.trim()) reply = "(empty reply — try a higher max-tokens value)";
    body.innerHTML = renderMarkdownLite(reply);
    body.dataset.raw = reply;
    history.push({ role: "assistant", content: reply });
  } catch (error) {
    reply = `Could not reach the model server. ${error.message}\n\n` +
      "Check that the server is running and /health answers.";
    body.innerHTML = renderMarkdownLite(reply);
    body.dataset.raw = reply;
  } finally {
    body.classList.remove("cursor");
  }
}

$("composer").addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = inputEl.value.trim();
  if (!text || busy) return;
  busy = true; sendBtn.disabled = true;
  inputEl.value = "";
  inputEl.dispatchEvent(new Event("input"));
  try { await sendMessage(text); }
  finally { busy = false; sendBtn.disabled = false; inputEl.focus(); }
});
