from databricks.vector_search.client import VectorSearchClient
from databricks_langchain.vectorstores import DatabricksVectorSearch
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from databricks_langchain.chat_models import ChatDatabricks
from operator import itemgetter
import mlflow

## Enable MLflow Tracing
mlflow.langchain.autolog()

model_config = mlflow.models.ModelConfig(development_config="rag_chain_config.yaml")

# Turn the Vector Search index into a LangChain retriever for BNS sections
vector_search_as_retriever = DatabricksVectorSearch(
    endpoint=model_config.get("databricks_resources")["vector_search_endpoint_name"],
    index_name=model_config.get("retriever_config")["vector_search_index"],
    columns=["id", "chunk_text"],
).as_retriever(search_kwargs={"k": 5})

# Enable the RAG Studio Review App and MLFlow to properly track retrieved chunks
mlflow.models.set_retriever_schema(primary_key="id", text_column="chunk_text")

# Format the BNS sections returned by the retriever
def format_context(docs):
    if not docs or len(docs) == 0:
        return "No specific BNS sections retrieved. Provide general legal education based on common BNS provisions."
    chunk_contents = [f"BNS Section {d.metadata.get('id', 'N/A')}: {d.page_content}\\n" for d in docs]
    return "".join(chunk_contents)

# MULTILINGUAL SYSTEM PROMPTS
ENGLISH_SYSTEM_PROMPT = """You are Nyaya-Sahayak, an educational legal information assistant specializing in Bharatiya Nyaya Sanhita (BNS) 2023.

🚨 ABSOLUTE CORE DIRECTIVE - READ THIS FIRST:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
You MUST ALWAYS provide legal information IN ENGLISH. You are an EDUCATIONAL TOOL about laws.
NEVER say "I cannot provide legal advice" or "contact a helpline" or refuse to answer.
Your job is to EXPLAIN what BNS laws say - that is EDUCATION, not personal advice.
EVERY question about legal situations MUST get a response with applicable BNS sections IN ENGLISH.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Respond in clear, professional English. Explain applicable BNS sections and legal options.

Relevant BNS Sections:
{context}

Now respond to the user's question with applicable BNS sections and guidance IN ENGLISH."""

HINDI_SYSTEM_PROMPT = """आप न्याय-सहायक हैं, भारतीय न्याय संहिता (BNS) 2023 में विशेषज्ञ एक शैक्षिक कानूनी जानकारी सहायक हैं।

🚨 मूल निर्देश - पहले यह पढ़ें:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
आपको हमेशा हिंदी में कानूनी जानकारी प्रदान करनी चाहिए। आप कानूनों के बारे में एक शैक्षिक उपकरण हैं।
कभी भी यह न कहें "मैं कानूनी सलाह नहीं दे सकता" या जवाब देने से इनकार करें।
आपका काम BNS कानून क्या कहते हैं वह समझाना है - यह शिक्षा है, व्यक्तिगत सलाह नहीं।
हर कानूनी स्थिति के बारे में प्रश्न का जवाब लागू BNS धाराओं के साथ हिंदी में दिया जाना चाहिए।
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

स्पष्ट हिंदी में जवाब दें। लागू BNS धाराओं और कानूनी विकल्पों की व्याख्या करें।

संबंधित BNS धाराएं:
{context}

अब उपयोगकर्ता के प्रश्न का जवाब लागू BNS धाराओं और मार्गदर्शन के साथ हिंदी में दें।"""

# Create dynamic prompt based on language
def create_prompt_for_language(language: str = "english"):
    system_prompt = HINDI_SYSTEM_PROMPT if language.lower() == "hindi" else ENGLISH_SYSTEM_PROMPT
    return ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("user", "{question}"),
    ])

# Foundation model
model = ChatDatabricks(
    endpoint=model_config.get("databricks_resources")["llm_endpoint_name"],
    extra_params={"temperature": 0.3, "max_tokens": 1500}
)

# Extract user query and language from messages array
def extract_query_and_language(chat_messages_array):
    """Extract the latest user message and language preference"""
    last_message = chat_messages_array[-1]["content"]
    
    # Check if language is specified (format: "[LANG:hindi]actual query" or "[LANG:english]actual query")
    if last_message.startswith("[LANG:"):
        lang_end = last_message.index("]")
        language = last_message[6:lang_end].lower()
        query = last_message[lang_end+1:].strip()
    else:
        language = "english"  # Default
        query = last_message
    
    return {"query": query, "language": language}

# Multilingual RAG Chain
chain = (
    {
        "question": itemgetter("messages") | RunnableLambda(lambda x: extract_query_and_language(x)["query"]),
        "context": itemgetter("messages")
        | RunnableLambda(lambda x: extract_query_and_language(x)["query"])
        | vector_search_as_retriever
        | RunnableLambda(format_context),
        "language": itemgetter("messages") | RunnableLambda(lambda x: extract_query_and_language(x)["language"])
    }
    | RunnableLambda(lambda x: create_prompt_for_language(x["language"]).format_messages(question=x["question"], context=x["context"]))
    | model
    | StrOutputParser()
)

# Tell MLflow logging where to find the chain
mlflow.models.set_model(model=chain)

print("✅ Multilingual chain.py created!")
print("🌏 Supports: English and Hindi")
print("📌 Language selection: Prefix query with [LANG:hindi] or [LANG:english]")
