# 🏛️ DhaaraVani - Voice of Law

**AI-powered legal education assistant for India's Bharatiya Nyaya Sanhita (BNS) 2023.** DhaaraVani democratizes access to India's new criminal code through a production-grade RAG system built on Databricks Lakehouse architecture, providing bilingual (English/Hindi) legal information with voice input support for accessibility.

[![Databricks](https://img.shields.io/badge/Databricks-Lakehouse-FF3621?logo=databricks)](https://databricks.com)
[![MLflow](https://img.shields.io/badge/MLflow-Model%20Serving-0194E2?logo=mlflow)](https://mlflow.org)
[![Delta Lake](https://img.shields.io/badge/Delta%20Lake-ACID-00ADD8)](https://delta.io)
[![Unity Catalog](https://img.shields.io/badge/Unity%20Catalog-Governed-4B8BBE)](https://databricks.com/product/unity-catalog)

---

## 📋 Table of Contents

- [What It Does](#what-it-does)
- [Architecture](#architecture)
- [Technologies Used](#technologies-used)
- [Setup & Installation](#setup--installation)
- [How to Run](#how-to-run)
- [Demo Steps](#demo-steps)
- [Project Structure](#project-structure)
- [Key Features](#key-features)
- [Contributing](#contributing)

---

## 🎯 What It Does

DhaaraVani (धारावाणी - "Voice of Law") is a Retrieval-Augmented Generation (RAG) assistant that makes India's new Bharatiya Nyaya Sanhita 2023 accessible to 1.4 billion citizens. It processes 397 legal sections through semantic search, generates contextual legal education in English or Hindi, and supports voice input to bridge literacy gaps for 287 million illiterate Indians.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                           USER INTERACTION                           │
│                    Gradio App (Databricks Apps)                      │
│              🇮🇳 English/Hindi | 🎤 Voice Input                     │
└──────────────────────────────┬──────────────────────────────────────┘
                                │
                                ↓
┌─────────────────────────────────────────────────────────────────────┐
│                     MODEL SERVING (MLflow v7)                        │
│                  dhaaravani-bns-assistant                         │
│                    Scale-to-zero | REST API                          │
└──────────────────────────────┬──────────────────────────────────────┘
                                │
                                ↓
┌─────────────────────────────────────────────────────────────────────┐
│                         RAG CHAIN PIPELINE                           │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐  │
│  │ User Query   │ →  │ Vector Search│ →  │ Llama 3.1 8B         │  │
│  │ [LANG:hindi] │    │ (k=5 chunks) │    │ (temp=0.3)           │  │
│  └──────────────┘    └──────────────┘    └──────────────────────┘  │
│                             ↓                        ↓               │
│                  ┌──────────────────┐    ┌──────────────────────┐  │
│                  │ Delta Sync Index │    │ Legal Education      │  │
│                  │ demo.default.    │    │ Response             │  │
│                  │ demo_idx         │    │ (Hindi/English)      │  │
│                  └──────────────────┘    └──────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                ↓
┌─────────────────────────────────────────────────────────────────────┐
│                       LAKEHOUSE DATA LAYER                           │
│                                                                      │
│  ┌────────────────────────────────────────────────────────────┐    │
│  │  Unity Catalog: demo.default                               │    │
│  │                                                             │    │
│  │  📊 bns_2023 (Delta)          → 397 BNS sections           │    │
│  │     ├─ id (BIGINT)                                          │    │
│  │     └─ chunk_text (STRING)                                  │    │
│  │                                                             │    │
│  │  📈 bns_usage_tracking (Delta) → Analytics                 │    │
│  │     ├─ bns_section (STRING)    [MERGE operations]          │    │
│  │     ├─ section_name (STRING)   [ACID transactions]         │    │
│  │     ├─ count (BIGINT)          [Change Data Feed]          │    │
│  │     ├─ first_mentioned (TIMESTAMP)                          │    │
│  │     └─ last_mentioned (TIMESTAMP)                           │    │
│  │                                                             │    │
│  │  🔍 demo_idx (Vector Search)   → Semantic retrieval        │    │
│  │     └─ Delta Sync (auto-updates)                            │    │
│  │                                                             │    │
│  │  📁 /Volumes/demo/default/documents/                        │    │
│  │     └─ bns_2023.pdf                                         │    │
│  └────────────────────────────────────────────────────────────┘    │
│                                                                      │
│  ⚡ Processed by: Apache Spark (distributed chunking)               │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                ↓
┌─────────────────────────────────────────────────────────────────────┐
│                     ANALYTICS & OBSERVABILITY                        │
│                                                                      │
│  📊 Lakeview Dashboard     │  📈 MLflow Tracking                    │
│  • Top 5 BNS sections      │  • Model versions (v7)                 │
│  • Real-time queries       │  • Retrieval traces                    │
│  • Trending topics         │  • Token usage stats                   │
└─────────────────────────────────────────────────────────────────────┘
```

### **Data Flow:**
1. **User Input** → Gradio app (text/voice in English or Hindi)
2. **Query Processing** → Language detection + prefix tagging
3. **Semantic Search** → Vector Search retrieves 5 most relevant BNS sections
4. **Context Augmentation** → Format sections as legal context
5. **LLM Generation** → Llama 3.1 8B generates educational response
6. **Multi-Output** → Text response + analytics logging
7. **Real-Time Analytics** → MERGE to Delta table for dashboard

---

## 🛠️ Technologies Used

### **Databricks Platform (9 components)**
| Technology | Purpose |
|------------|---------|
| **Delta Lake** | ACID transactions, Change Data Feed for audit compliance |
| **Apache Spark** | Distributed PDF processing and token-aware chunking |
| **Vector Search** | Delta Sync semantic retrieval over legal sections |
| **Unity Catalog** | Data governance, access control, lineage tracking |
| **Volumes** | Managed storage for PDF documents |
| **Model Serving** | Autoscaling RAG endpoint (v7) with REST API |
| **MLflow** | Model lifecycle: versioning, tracking, deployment |
| **Lakeview Dashboards** | Real-time analytics on user queries |
| **Databricks Apps** | Hosted Gradio application deployment |

### **Open-Source Stack (7 components)**
| Technology | Purpose |
|------------|---------|
| **Meta Llama 3.1 8B Instruct** | Foundation LLM for legal text generation |
| **LangChain** | RAG orchestration and chain management |
| **Llama Tokenizer** | Token-aware chunking (500 tokens/chunk) |
| **PyPDF** | PDF text extraction from BNS document |
| **Gradio** | Interactive web UI with multilingual support |
| **PyTorch & Transformers** | ML framework for model inference |

---

## 🚀 Setup & Installation

### **Prerequisites**
- Databricks workspace (AWS/Azure/GCP)
- Unity Catalog enabled
- Serverless or cluster compute

### **Step 1: Clone Repository**
```bash
git clone https://github.com/your-username/dhaaravani.git
cd dhaaravani
```

### **Step 2: Upload to Databricks Workspace**

**Option A: Using Databricks CLI**
```bash
# Install CLI
pip install databricks-cli

# Configure authentication
databricks configure --token

# Upload project
databricks workspace import_dir . /Users/your-email@domain.com/dhaaravani
```

**Option B: Using Databricks Repos**
1. Navigate to **Workspace** → **Repos**
2. Click **Add Repo**
3. Enter repository URL
4. Click **Create**

### **Step 3: Create Unity Catalog Assets**

Run the following SQL in Databricks SQL Editor:

```sql
-- Create catalog and schema
CREATE CATALOG IF NOT EXISTS demo;
USE CATALOG demo;
CREATE SCHEMA IF NOT EXISTS default;

-- Create BNS chunks table
CREATE TABLE IF NOT EXISTS demo.default.bns_2023 (
    id BIGINT GENERATED BY DEFAULT AS IDENTITY,
    chunk_text STRING
) TBLPROPERTIES (delta.enableChangeDataFeed = true);

-- Create analytics tracking table
CREATE TABLE IF NOT EXISTS demo.default.bns_usage_tracking (
    bns_section STRING,
    section_name STRING,
    count BIGINT,
    first_mentioned TIMESTAMP,
    last_mentioned TIMESTAMP
) TBLPROPERTIES (delta.enableChangeDataFeed = true);

-- Create Volume for PDFs
CREATE VOLUME IF NOT EXISTS demo.default.documents;
```

### **Step 4: Upload BNS 2023 PDF**
1. Navigate to **Catalog** → **demo** → **default** → **documents**
2. Click **Upload Files**
3. Upload `bns_2023.pdf`

---

## ▶️ How to Run

### **Phase 1: Data Processing (10 minutes)**

1. **Open chunking notebook:**
   ```
   /Users/videep.ekbote@gmail.com/Drafts/Chunking Data Pt2
   ```

2. **Run all cells** (Cmd+Shift+Enter or Run All):
   - Cell 1: Install dependencies
   - Cell 2-3: Process PDF → 397 chunks → Delta table

3. **Verify data:**
   ```sql
   SELECT COUNT(*) FROM demo.default.bns_2023;
   -- Expected: 397 rows
   ```

### **Phase 2: Vector Search Index (5 minutes)**

**Option A: Via UI**
1. Navigate to **Compute** → **Vector Search**
2. Click **Create Index**
3. Configure:
   - **Index name**: `demo.default.demo_idx`
   - **Source table**: `demo.default.bns_2023`
   - **Primary key**: `id`
   - **Embedding source**: `chunk_text`
   - **Sync type**: Delta Sync
4. Click **Create**

**Option B: Via Python** (in notebook)
```python
from databricks.vector_search.client import VectorSearchClient

vsc = VectorSearchClient()
vsc.create_delta_sync_index(
    endpoint_name="demo",
    index_name="demo.default.demo_idx",
    source_table_name="demo.default.bns_2023",
    pipeline_type="TRIGGERED",
    primary_key="id",
    embedding_source_column="chunk_text"
)
```

### **Phase 3: Deploy RAG Model (15 minutes)**

1. **Open main notebook:**
   ```
   /Users/videep.ekbote@gmail.com/DhaaraVani Legal Assistant
   ```

2. **Run cells 1-16** to:
   - Configure RAG chain
   - Test vector retrieval
   - Register model in Unity Catalog
   - Deploy to Model Serving

3. **Verify endpoint:**
   ```
   Model Serving → dhaaravani-bns-assistant → Status: READY
   ```

### **Phase 4: Launch Gradio App (2 minutes)**

**Option A: Run in Notebook** (quick test)
```python
%pip install gradio databricks-sdk
import gradio as gr
# ... (see app_multilingual.py)
demo.launch()
```

**Option B: Deploy as Databricks App** (production)
```bash
# Navigate to app directory
cd /Users/videep.ekbote@gmail.com/

# Deploy
databricks apps create dhaaravani \
  --source-code-path . \
  --app-file app_multilingual.py
```

Access at: `https://<workspace>/apps/dhaaravani`

---

## 🎬 Demo Steps

### **Demo 1: English Legal Query**

1. **Open Gradio App**
   - Navigate to `/apps/demoapp` or run `demo.launch()` in notebook

2. **Select Language**
   - Radio button: **English**

3. **Enter Query**
   ```
   Someone slapped me yesterday at a public event. What are my legal rights under BNS 2023?
   ```

4. **Click "Send"**

5. **Observe Output:**
   - ✅ Response explains **BNS Section 115 (Voluntarily Causing Hurt)**
   - ✅ Lists applicable sections, punishments, and legal options
   - ✅ Dashboard updates in real-time (Section 115 count increments)

---

### **Demo 2: Hindi Legal Query**

1. **Switch Language**
   - Radio button: **हिंदी (Hindi)**
   - UI updates: buttons change to Hindi text

2. **Enter Hindi Query** (or use microphone)
   ```
   मेरे फोन की चोरी हो गई। मैं क्या कर सकता हूं?
   (My phone was stolen. What can I do?)
   ```

3. **Click "भेजें" (Send)**

4. **Observe Output:**
   - ✅ Response in Hindi explaining theft sections
   - ✅ BNS sections cited with Hindi explanations
   - ✅ Analytics table updates

---

### **Demo 3: Voice Input (Accessibility)**

1. **Click Microphone Icon** 🎤

2. **Speak your question:**
   ```
   "What is BNS Section 64 about domestic violence?"
   ```

3. **Browser transcribes** (automatic speech-to-text)

4. **Click "Send"**
   - Demonstrates accessibility for illiterate users

---

### **Demo 4: Analytics Dashboard**

1. **Open Lakeview Dashboard**
   ```
   SQL → Dashboards → DhaaraVani BNS Analytics
   ```

2. **Observe Real-Time Data:**
   - Bar chart showing **Top 5 BNS Sections**
   - Current leaders:
     - **Section 115**: Voluntarily Causing Hurt
     - **Section 64**: Cruelty by Husband
     - **Section 85**: Dowry Death

3. **Run Another Query** in Gradio app

4. **Refresh Dashboard** → See counts update immediately

---

### **Demo 5: MLflow Model Tracking**

1. **Navigate to Model Serving**
   ```
   Machine Learning → Serving → dhaaravani-bns-assistant
   ```

2. **View Metrics:**
   - ✅ Version 7 deployed
   - ✅ Autoscaling status
   - ✅ Request latency (~2-3 seconds)
   - ✅ Token usage stats

3. **Check MLflow Registry**
   ```
   Catalog → demo → default → nyaya_sahayak_bns_assistant
   ```
   - ✅ Model versions (v1-v7)
   - ✅ Configuration history
   - ✅ Deployment lineage

---

## 📁 Project Structure

```
dhaaravani/
│
├── 📓 DhaaraVani Legal Assistant.ipynb    # Main notebook (397 sections)
│
├── 📂 Drafts/
│   └── Chunking Data Pt2.ipynb               # PDF processing notebook
│
├── 🐍 RAG Chain Files:
│   ├── chain.py                              # Basic RAG chain
│   ├── chain_multilingual.py                 # Hindi/English RAG
│   └── rag_chain_config.yaml                 # LLM configuration
│
├── 🌐 Web Applications:
│   ├── app.py                                # Basic Gradio app
│   ├── app_multilingual.py                   # Full-featured app (STT)
│   └── app.yaml                              # Deployment config
│
├── 📦 Dependencies:
│   ├── requirements.txt                      # Basic deps
│   └── requirements_multilingual.txt         # Multilingual deps
│
├── 📊 Data Assets:
│   ├── demo.default.bns_2023                 # Delta table (397 rows)
│   ├── demo.default.bns_usage_tracking       # Analytics table
│   └── demo.default.demo_idx                 # Vector Search index
│
└── 📄 README.md                              # This file
```

---

## ✨ Key Features

### **🌏 Multilingual Support**
- **English**: Professional legal English responses
- **Hindi (हिंदी)**: Native Hindi with cultural context
- Dynamic UI language switching
- Separate language-specific system prompts

### **🎤 Voice Input Accessibility**
- **Speech-to-Text**: Browser-based microphone input
- **Use Case**: Bridges literacy gaps for 287M illiterate Indians

### **📊 Real-Time Analytics**
- **ACID MERGE**: Concurrent-safe section tracking
- **Change Data Feed**: Complete audit trail
- **Live Dashboard**: Lakeview visualization updates in real-time
- **Policy Insights**: See which legal issues citizens face most

### **🏛️ Legal Accuracy**
- **Prompt Engineering**: "Ultra-strengthened" to prevent refusal
- **Educational Framing**: Information, not personal advice
- **Structured Responses**: Situation → Sections → Options
- **Temperature 0.3**: Reduces hallucination for factual output

### **⚡ Production-Grade Architecture**
- **Delta Sync Vector Search**: Auto-updates with source data
- **MLflow Version Control**: Rollback to any previous version
- **Scale-to-Zero Serving**: Cost-efficient autoscaling
- **Unity Catalog Governance**: Access control for legal data

---

## 🎯 Success Metrics

| Metric | Value | Impact |
|--------|-------|--------|
| **BNS Sections Processed** | 397 | Complete 2023 criminal code |
| **Languages Supported** | 2 | English + Hindi (70% of Indians) |
| **Potential Users** | 1.4B | All Indian citizens |
| **Literacy Gap Bridged** | 287M | Illiterate adults via voice input |
| **Query Latency** | ~2-3s | Real-time responses |
| **Model Version** | v7 | Production-stable deployment |
| **Analytics Latency** | <1s | Real-time dashboard updates |
| **Uptime** | 99%+ | Serverless compute reliability |

---

## 🤝 Contributing

We welcome contributions! Areas for enhancement:

1. **Indian Model Integration**: Add Sarvam AI, IndicTrans2, or Airavata
2. **More Languages**: Tamil, Telugu, Bengali, Marathi support
3. **Legal Corpus Expansion**: IPC comparison, CrPC, Evidence Act
4. **Fine-tuning**: Domain-specific legal model training
5. **Mobile App**: React Native wrapper for Gradio UI

### **How to Contribute:**
1. Fork the repository
2. Create feature branch: `git checkout -b feature/indian-models`
3. Commit changes: `git commit -m 'Add Sarvam AI integration'`
4. Push to branch: `git push origin feature/indian-models`
5. Open Pull Request

---

## 📜 License

MIT License - See LICENSE file for details

---

## 👥 Team

Built for Databricks Hackathon 2024

**Contact**: [Your Email]  
**Workspace**: [Your Databricks Workspace URL]  
**Demo**: [Live App URL]

---

## 🙏 Acknowledgments

- **BNS 2023**: Government of India Ministry of Home Affairs
- **Databricks**: Lakehouse platform and Model Serving
- **Meta AI**: Llama 3.1 8B Instruct model
- **AI4Bharat**: Inspiration from Indian language models
- **Legal Community**: For validating educational approach

---

## 📞 Support

**Issues?** Open a GitHub issue or contact:
- Email: [your-email@domain.com]
- Workspace: [your-workspace.databricks.com]

**Resources:**
- [Databricks Documentation](https://docs.databricks.com)
- [Vector Search Guide](https://docs.databricks.com/vector-search/)
- [MLflow Documentation](https://mlflow.org/docs/latest/)
- [Unity Catalog Guide](https://docs.databricks.com/data-governance/unity-catalog/)

---

<div align="center">

**DhaaraVani** (धारावाणी) - *Empowering India with Legal Knowledge*

🏛️ Built on Databricks | 🤖 Powered by AI | 🇮🇳 Made for India

[Demo](your-demo-url) • [Docs](your-docs-url) • [Report Bug](your-issues-url)

</div>
