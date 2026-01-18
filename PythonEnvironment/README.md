# 💕 Girlfriend 101 - RAG Relationship Advisor

A simple Retrieval-Augmented Generation (RAG) system that answers relationship questions using a local knowledge base.

## 📋 Prerequisites

- Python 3.9+
- Ollama (for local LLM)

## 🚀 Quick Start

### 1. Open Terminal and navigate to the project

```bash
cd /Users/machina/Downloads/Conclave/PythonEnvironment
```

### 2. Activate the virtual environment

```bash
source venv/bin/activate
```

### 3. Make sure Ollama is running

```bash
# Start Ollama service
brew services start ollama

# Verify it's running
ollama list
```

### 4. Run the interactive chat

```bash
python rag_chat.py
```

## 💬 Using the Chat

Once running, you can:

| Command | Description |
|---------|-------------|
| Type a question | Get an AI answer based on the knowledge base |
| `add` | Add a new document to the knowledge base |
| `list` | See all documents in the knowledge base |
| `quit` | Exit the program |

### Example Questions

```
You: How can I be a better listener?
You: What are the love languages?
You: How do I handle arguments?
You: How can I show appreciation?
```

## 📁 Files

| File | Description |
|------|-------------|
| `rag_chat.py` | Interactive chat interface |
| `sample.py` | Original tutorial implementation |
| `.env` | API keys (for cloud services) |

## 🔧 Customization

### Add Your Own Documents

1. Run `python rag_chat.py`
2. Type `add`
3. Enter your document text

Or edit the `documents` list in the Python files directly.

### Use a Different Model

Edit the `OLLAMA_MODEL` variable:

```python
# Smaller/faster
OLLAMA_MODEL = "llama3.2:1b"

# Larger/smarter
OLLAMA_MODEL = "llama3.2:3b"

# Even smarter (requires more RAM)
OLLAMA_MODEL = "llama3.1:8b"
```

To download a new model:
```bash
ollama pull llama3.2:3b
```

## 🛑 Stopping Ollama

When you're done:
```bash
brew services stop ollama
```

## 🔗 Resources

- [Qdrant Documentation](https://qdrant.tech/documentation/)
- [Ollama Models](https://ollama.com/library)
- [Original Tutorial](https://qdrant.tech/documentation/rag-deepseek/)
