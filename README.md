# Chat with your PDF

Sistema web tipo RAG que permite subir un PDF, procesarlo y hacer preguntas sobre su contenido. La aplicación implementa de manera explícita el flujo completo pedido en la tarea:

`PDF -> extracción de texto -> chunking -> embeddings -> vector store -> retrieval -> respuesta final con LLM`

## Descripción general

El usuario sube un archivo PDF desde la interfaz web. El backend extrae el texto con `pypdf`, divide el contenido en fragmentos con `RecursiveCharacterTextSplitter`, genera embeddings con OpenAI, almacena esos vectores en `FAISS` y, cuando llega una pregunta, recupera los `top-k` chunks más relevantes mediante similitud semántica. Luego un LLM redacta la respuesta final usando solo ese contexto recuperado.

Además de la respuesta, la UI muestra los chunks recuperados, sus páginas y su score de similitud para que el flujo de recuperación sea visible.

## Arquitectura del sistema

### Backend

- `FastAPI` expone la API y sirve la interfaz web.
- `pypdf` extrae el texto de PDFs digitales.
- `RecursiveCharacterTextSplitter` realiza el chunking.
- `OpenAI Embeddings` convierte chunks y consultas en vectores.
- `FAISS` almacena los embeddings y permite similarity search local.
- `OpenAI Chat Model` genera la respuesta final basada en contexto recuperado.

### Frontend

- Interfaz web en `HTML/CSS/JavaScript`.
- Permite subir un PDF, procesarlo, hacer preguntas y ver los chunks recuperados.

### Estructura del repositorio

```text
app/
  config.py
  main.py
  schemas.py
  services/rag.py
  static/
    index.html
    styles.css
    app.js
samples/
  rag_demo_document.pdf
  README.md
storage/
  documents/
.env.example
requirements.txt
README.md
```

## Tecnologías usadas

- Python 3.12
- FastAPI
- pypdf
- langchain-text-splitters
- OpenAI API
- FAISS
- HTML, CSS y JavaScript

## Cómo ejecutar la aplicación

### 1. Crear entorno virtual

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 2. Instalar dependencias

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configurar variables de entorno

```bash
cp .env.example .env
```

Edita `.env` y agrega tu llave:

```env
OPENAI_API_KEY=tu_api_key
OPENAI_CHAT_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

### 4. PDF de prueba

El repositorio ya incluye `samples/rag_demo_document.pdf`, así que puedes usarlo directamente para probar la aplicación.

### 5. Ejecutar el servidor

```bash
uvicorn app.main:app --reload
```

Abre:

```text
http://127.0.0.1:8000
```

## Cómo usar la aplicación

### Subir un PDF

1. Selecciona un archivo PDF desde la tarjeta principal.
2. Presiona `Procesar documento`.
3. El sistema extraerá el texto, lo dividirá en chunks, generará embeddings y almacenará todo en FAISS.

### Hacer preguntas

1. Escribe una pregunta sobre el contenido del PDF.
2. Ajusta `top-k` si quieres recuperar más o menos fragmentos.
3. Presiona `Preguntar al documento`.
4. La UI mostrará:
   - respuesta generada por el LLM,
   - si hubo contexto suficiente,
   - chunks recuperados,
   - score de similitud y página de cada chunk.

## Flujo técnico

1. El usuario sube un PDF desde la UI.
2. `pypdf` extrae el texto del documento.
3. El texto se divide con `RecursiveCharacterTextSplitter`.
4. Cada chunk se transforma en embedding usando `text-embedding-3-small`.
5. Los embeddings se almacenan localmente en `FAISS`.
6. Cuando el usuario hace una pregunta, esa pregunta también se convierte en embedding.
7. `FAISS` recupera los `top-k` chunks más similares.
8. El LLM recibe la pregunta junto con el contexto recuperado y genera la respuesta final.
9. La UI muestra la respuesta y los fragmentos usados.

## Manejo de errores

La aplicación maneja errores básicos para no romper la experiencia:

- archivo vacío,
- archivo que no es PDF,
- PDF dañado o cifrado,
- PDF sin texto extraíble,
- ausencia de `OPENAI_API_KEY`,
- preguntas vacías,
- documento no procesado.

Si no existe contexto suficiente para responder, el sistema devuelve una respuesta prudente y evita inventar información.

## Recomendación para la demostración

Para una demo consistente, usa el PDF incluido en `samples/rag_demo_document.pdf`.

## Referencias técnicas

- LangChain Text Splitters: https://python.langchain.com/docs/how_to/recursive_text_splitter/
- OpenAI Embeddings: https://platform.openai.com/docs/guides/embeddings
- PyPDF Text Extraction: https://pypdf.readthedocs.io/en/stable/user/extract-text.html
- FAISS: https://github.com/facebookresearch/faiss
