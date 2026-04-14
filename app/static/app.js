const uploadForm = document.getElementById("upload-form");
const fileInput = document.getElementById("pdf-file");
const uploadStatus = document.getElementById("upload-status");
const uploadSummary = document.getElementById("upload-summary");
const uploadError = document.getElementById("upload-error");

const questionForm = document.getElementById("question-form");
const questionInput = document.getElementById("question-input");
const topKInput = document.getElementById("top-k-input");
const askButton = document.getElementById("ask-button");
const questionStatus = document.getElementById("question-status");
const questionError = document.getElementById("question-error");

const answerPanel = document.getElementById("answer-panel");
const chunksPanel = document.getElementById("chunks-panel");
const historyPanel = document.getElementById("history-panel");

let currentDocumentId = null;

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearMessage(uploadError);

  const selectedFile = fileInput.files[0];
  if (!selectedFile) {
    showMessage(uploadError, "Selecciona un archivo PDF antes de continuar.");
    return;
  }

  const formData = new FormData();
  formData.append("file", selectedFile);

  setUploadState("Procesando PDF...", true);
  disableQuestionArea(true);

  try {
    const response = await fetch("/api/documents/upload", {
      method: "POST",
      body: formData,
    });

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Ocurrió un error procesando el documento.");
    }

    currentDocumentId = payload.document_id;
    renderUploadSummary(payload);
    setUploadState("Documento procesado", false);
    questionStatus.textContent = "Documento listo para preguntas";
    disableQuestionArea(false);
    questionInput.focus();
    answerPanel.classList.add("hidden");
    renderEmptyChunks();
  } catch (error) {
    currentDocumentId = null;
    setUploadState("Error al procesar", false);
    disableQuestionArea(true);
    showMessage(uploadError, error.message);
  }
});

questionForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearMessage(questionError);

  if (!currentDocumentId) {
    showMessage(questionError, "Primero debes cargar y procesar un PDF.");
    return;
  }

  const question = questionInput.value.trim();
  const topK = Number.parseInt(topKInput.value, 10) || 3;

  if (!question) {
    showMessage(questionError, "Escribe una pregunta antes de consultar.");
    return;
  }

  askButton.disabled = true;
  askButton.textContent = "Consultando...";
  questionStatus.textContent = "Buscando chunks relevantes";

  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        document_id: currentDocumentId,
        question,
        top_k: topK,
      }),
    });

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "No se pudo responder la pregunta.");
    }

    renderAnswer(payload);
    renderChunks(payload.retrieved_chunks);
    appendHistory(payload.question, payload.answer);
    questionStatus.textContent = "Respuesta generada";
  } catch (error) {
    showMessage(questionError, error.message);
    questionStatus.textContent = "Error al consultar";
  } finally {
    askButton.disabled = false;
    askButton.textContent = "Preguntar al documento";
  }
});

function setUploadState(message, working) {
  uploadStatus.textContent = message;
  uploadStatus.classList.toggle("muted", !working && message !== "Documento procesado");
}

function disableQuestionArea(disabled) {
  questionInput.disabled = disabled;
  askButton.disabled = disabled;
}

function renderUploadSummary(payload) {
  uploadSummary.classList.remove("hidden");
  uploadSummary.innerHTML = `
    <div class="summary-grid">
      <div class="summary-item">
        <span class="summary-label">Documento</span>
        <span class="summary-value">${escapeHtml(payload.filename)}</span>
      </div>
      <div class="summary-item">
        <span class="summary-label">Páginas extraídas</span>
        <span class="summary-value">${payload.total_pages}</span>
      </div>
      <div class="summary-item">
        <span class="summary-label">Chunks generados</span>
        <span class="summary-value">${payload.total_chunks}</span>
      </div>
      <div class="summary-item">
        <span class="summary-label">Chunk size</span>
        <span class="summary-value">${payload.chunk_size}</span>
      </div>
      <div class="summary-item">
        <span class="summary-label">Chunk overlap</span>
        <span class="summary-value">${payload.chunk_overlap}</span>
      </div>
      <div class="summary-item">
        <span class="summary-label">Procesamiento</span>
        <span class="summary-value">${payload.processing_seconds}s</span>
      </div>
    </div>
    <p><strong>Embeddings:</strong> ${escapeHtml(payload.embedding_model)}</p>
    <p><strong>Vector store:</strong> ${escapeHtml(payload.vector_store)}</p>
    <p><strong>Vista previa del texto:</strong> ${escapeHtml(payload.text_preview)}...</p>
  `;
}

function renderAnswer(payload) {
  answerPanel.classList.remove("hidden");
  const contextClass = payload.enough_context ? "context-chip" : "context-chip low";
  const contextLabel = payload.enough_context
    ? "Contexto suficiente"
    : "Contexto insuficiente";

  answerPanel.innerHTML = `
    <div class="answer-title">
      Respuesta generada
      <span class="${contextClass}">${contextLabel}</span>
    </div>
    <p class="answer-text">${escapeHtml(payload.answer)}</p>
    <p><strong>LLM:</strong> ${escapeHtml(payload.chat_model)}</p>
  `;
}

function renderChunks(chunks) {
  if (!chunks || chunks.length === 0) {
    renderEmptyChunks();
    return;
  }

  chunksPanel.classList.remove("empty");
  chunksPanel.innerHTML = chunks
    .map(
      (chunk) => `
        <article class="chunk-card">
          <div class="chunk-meta">
            ${escapeHtml(chunk.chunk_id)} | página ${chunk.page_number}
            <span class="score-chip">score ${Number(chunk.score).toFixed(4)}</span>
          </div>
          <div class="chunk-text">${escapeHtml(chunk.text)}</div>
        </article>
      `,
    )
    .join("");
}

function renderEmptyChunks() {
  chunksPanel.classList.add("empty");
  chunksPanel.innerHTML =
    "Cuando hagas una pregunta, aquí aparecerán los fragmentos recuperados que se usaron para responder.";
}

function appendHistory(question, answer) {
  historyPanel.classList.remove("empty");
  const entry = document.createElement("article");
  entry.className = "history-item";
  entry.innerHTML = `
    <div class="history-question">Pregunta: ${escapeHtml(question)}</div>
    <div class="history-answer">${escapeHtml(answer)}</div>
  `;
  historyPanel.prepend(entry);
}

function showMessage(target, message) {
  target.classList.remove("hidden");
  target.textContent = message;
}

function clearMessage(target) {
  target.classList.add("hidden");
  target.textContent = "";
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

