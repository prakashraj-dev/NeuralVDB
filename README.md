# NeuralVDB — Vector Database from Scratch in C++

> A fully working **Vector Database** built from scratch in C++ with a web UI.
> Implements **HNSW**, **KD-Tree**, and **Brute Force** search algorithms side-by-side, plus a **RAG pipeline** powered by a local LLM via Ollama.

---

## What This Project Does

| Feature | Description |
|---------|-------------|
| **3 Search Algorithms** | HNSW (production-grade), KD-Tree, Brute Force — run all three and compare speed |
| **3 Distance Metrics** | Cosine similarity, Euclidean distance, Manhattan distance |
| **20 Demo Vectors** | Pre-loaded 16D semantic vectors across 4 categories (CS, Math, Food, Sports) |
| **2D PCA Scatter Plot** | Live visualization of semantic space — watch clusters form |
| **Real Document Embedding** | Paste any text → Ollama embeds it with `nomic-embed-text` (768D) |
| **RAG Pipeline** | Ask questions about your docs → HNSW retrieves context → local LLM answers |
| **Full REST API** | CRUD endpoints: insert, delete, search, benchmark, hnsw-info |

---

## How It Works

```
Your Text
    │
    ▼
Ollama (nomic-embed-text)      ← converts text → 768-dimensional float vector
    │
    ▼
HNSW Index (C++)               ← stores vector in a multilayer graph
    │
    ▼
Semantic Search                ← finds nearest neighbors in vector space
    │
    ▼
Ollama (llama3.2)              ← reads retrieved chunks → generates answer
    │
    ▼
Answer
```

> HNSW is the same algorithm used by **Pinecone, Weaviate, Chroma, and Milvus**.

---

## Project Structure

```
NeuralVDB/
├── main.cpp        ← C++ backend (HNSW + KD-Tree + BruteForce + HTTP server + RAG)
├── httplib.h       ← Single-header HTTP server library (cpp-httplib)
├── index.html      ← Frontend (PCA scatter plot, search UI, RAG chat)
└── README.md       ← This file
```

---

## Prerequisites

| Tool | Purpose |
|------|---------|
| **MSYS2** | Gives you the g++ C++ compiler on Windows |
| **Ollama** | Runs local AI models (embedding + generation) |

---

## Setup (Windows)

### Step 1 — Install MSYS2

1. Download from **https://www.msys2.org**
2. Run installer, keep default path `C:\msys64`
3. Open **MSYS2 UCRT64** from Start Menu
4. Run:

```bash
pacman -Syu
pacman -S mingw-w64-ucrt-x86_64-gcc
```

5. Add `C:\msys64\ucrt64\bin` to your Windows **PATH** environment variable
6. Verify in a new PowerShell:

```bash
g++ --version
# Should show: g++ (GCC) 15.x.x
```

---

### Step 2 — Install Ollama

1. Download from **https://ollama.com**
2. Pull the required models:

```bash
ollama pull nomic-embed-text   # ~274 MB — embedding model
ollama pull llama3.2           # ~2 GB  — language model
```

---

### Step 3 — Get httplib.h

Download the single header file and place it in your project folder:

```
https://raw.githubusercontent.com/yhirose/cpp-httplib/master/httplib.h
```

Open that URL in browser → press `Ctrl+S` → save as `httplib.h` (All Files type) into your project folder.

---

### Step 4 — Compile

```bash
cd C:\NeuralVDB
g++ -std=c++17 -O2 main.cpp -o db -lws2_32
```

Takes 10–20 seconds. Produces `db.exe`.

> **Linux/Mac:** `g++ -std=c++17 -O2 main.cpp -o db -lpthread`

---

### Step 5 — Run

```bash
.\db.exe
```

You should see:

```
╔══════════════════════════════════╗
║       NeuralVDB Engine           ║
╚══════════════════════════════════╝
  http://localhost:8080
  20 demo vectors | 16 dims
  Algorithms: HNSW + KD-Tree + BruteForce
  Ollama: ONLINE ✓
    embed: nomic-embed-text  gen: llama3.2
```

Open your browser → **http://localhost:8080**

---

## REST API Reference

### Demo Vector Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/search?v=f1,f2,...&k=5&metric=cosine&algo=hnsw` | K-NN search |
| `POST` | `/insert` | Insert a demo vector |
| `DELETE` | `/delete/:id` | Delete by ID |
| `GET` | `/items` | List all vectors |
| `GET` | `/benchmark?v=...&k=5&metric=cosine` | Compare all 3 algorithms |
| `GET` | `/hnsw-info` | HNSW graph structure and layer stats |
| `GET` | `/stats` | Database statistics |

### Document & RAG Endpoints

| Method | Endpoint | Body | Description |
|--------|----------|------|-------------|
| `POST` | `/doc/insert` | `{"title":"...","text":"..."}` | Embed and store document |
| `GET` | `/doc/list` | — | List all stored chunks |
| `DELETE` | `/doc/delete/:id` | — | Delete a chunk |
| `POST` | `/doc/ask` | `{"question":"...","k":3}` | RAG: retrieve + generate |
| `GET` | `/status` | — | Ollama status and model info |

---

## Algorithm Deep Dive

### Brute Force — O(N·d)
Computes exact distance from the query to **every single stored vector**. Always correct but slow. Used as a benchmark baseline.

### KD-Tree — O(log N) average
Binary space partitioning — splits the vector space along each axis. Prunes entire subtrees during search. Works great at low dimensions but **degrades at high dimensions** (curse of dimensionality).

### HNSW — O(log N) approximate
Builds a **multilayer graph**:
- **Layer 0** — all nodes, many short-range connections
- **Higher layers** — exponentially fewer nodes, long-range "highway" connections

**Insert:** random layer assigned → greedy descent from top → beam-search at each layer → connect to M nearest neighbors bidirectionally → prune if over capacity.

**Search:** greedy highway descent to get near the answer → zoom in at layer 0 with beam search.

Graph-based approach does **not** suffer from the curse of dimensionality — works great at 768D.

---

## Common Issues

| Problem | Fix |
|---------|-----|
| `Ollama: OFFLINE` | Run `ollama serve` in a terminal |
| Embedding is slow | First run downloads the model, wait ~2 min |
| `g++: command not found` | Add `C:\msys64\ucrt64\bin` to PATH, open a new PowerShell |
| Port 8080 in use | `netstat -ano \| findstr 8080` then `taskkill /PID <pid> /F` |
| LLM answer is slow | Normal on CPU (10–30s). Use `llama3.2:1b` for faster responses |

### Use a Smaller/Faster LLM

```bash
ollama pull llama3.2:1b
```

In `main.cpp` change:
```cpp
std::string genModel = "llama3.2";
// to:
std::string genModel = "llama3.2:1b";
```

Recompile and restart.

---

## Tech Stack

- **C++17** — backend, all algorithms from scratch
- **cpp-httplib** — single-header HTTP server
- **Ollama** — local LLM inference (no cloud, no API keys)
- **Vanilla HTML/CSS/JS** — frontend, no frameworks
- **PCA** — implemented in JS for 2D visualization

---

## License

MIT — use however you want.
