# Technologies Used

This document outlines the Databricks and Open Source technologies powering DhaaraVani.

| Category | Technology/Model | Purpose |
| :--- | :--- | :--- |
| **Storage** | Delta Lake | ACID transactions, CDF for audit trail |
| **Compute** | Apache Spark | Distributed PDF processing & chunking |
| **Search** | Vector Search | Semantic retrieval (Delta Sync) |
| **Governance** | Unity Catalog | Access control, data lineage |
| **Storage** | Volumes | PDF document management |
| **Serving** | Model Serving | Autoscaling RAG API endpoint |
| **Lifecycle** | MLflow | Model versioning, tracking, deployment |
| **Analytics** | Lakeview | Real-time usage dashboards |
| **UI** | Databricks Apps | User-facing Gradio deployment |
| **LLM** | Llama 3.1 8B | Legal text generation |
| **Framework** | LangChain | RAG pipeline orchestration |
| **Tokenizer** | Llama Tokenizer | Context-aware chunking |
| **PDF** | PyPDF | Document text extraction |
| **Web UI** | Gradio | Interactive chat interface |
| **STT** | Web Speech API | Speech-to-Text voice input for accessibility |
| **ML** | PyTorch/Transformers | Model loading & inference |

*(Note: The TTS/gTTS entry was updated to STT/Web Speech API to reflect your earlier change that the app uses Speech-to-Text instead of Text-to-Speech).*