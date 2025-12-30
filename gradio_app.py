import logging
import gradio as gr
from chroma_store import search as chroma_search
from main import run_rag_pipeline
from embedding import embed_text
from llm_client import llm
from sentence_transformers import SentenceTransformer

# ------------------------------------------------------------------
# Logging Configuration
# ------------------------------------------------------------------
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

handler = logging.StreamHandler()
formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
handler.setFormatter(formatter)

if not logger.handlers:
    logger.addHandler(handler)

# ------------------------------------------------------------------
# Model Initialization
# ------------------------------------------------------------------
try:
    logger.info("Loading SentenceTransformer model")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    logger.info("SentenceTransformer model loaded successfully")
except Exception:
    logger.exception("Failed to load SentenceTransformer model")
    raise


# ------------------------------------------------------------------
# Session State
# ------------------------------------------------------------------
conversation_summary = ""
conversation_summary_embedding = None
current_topic_embedding = None  


# ------------------------------------------------------------------
# Vector DB Adapter
# ------------------------------------------------------------------
class VectorDBAdapter:
    def search(self, query: str, top_k=5):
        logger.info("VectorDB search called | top_k=%d", top_k)
        try:
            query_embedding = embed_text(model.encode, query)
            results = chroma_search(query_embedding, top_k)
            logger.info("VectorDB search returned %d documents", len(results))
            return results
        except Exception:
            logger.exception("VectorDB search failed")
            raise


vector_db = VectorDBAdapter()


# ------------------------------------------------------------------
# Chat Handler
# ------------------------------------------------------------------
def chat_fn(user_message: str, history, request: gr.Request | None = None):
    """
    Gradio ChatInterface callback.
    NOTE: some Gradio versions pass (message, history, request), so we accept request to avoid warnings.
    """
    global conversation_summary
    global conversation_summary_embedding
    global current_topic_embedding

    logger.info("New chat message received")

    result = run_rag_pipeline(
        user_query=user_message,
        llm=llm,
        embedder=model.encode,
        vector_db=vector_db,
        conversation_summary=conversation_summary,
        conversation_summary_embedding=conversation_summary_embedding,
        current_topic_embedding=current_topic_embedding, 
    )

    # Update memory
    conversation_summary = result["conversation_summary"]
    conversation_summary_embedding = result["conversation_summary_embedding"]
    current_topic_embedding = result["current_topic_embedding"]

    topic_relation = result.get("topic_relation", "")
    topic_similarity = float(result.get("topic_similarity", 0.0))

    logger.info("Topic relation: %s | Similarity: %.4f", topic_relation, topic_similarity)

    # UI prefix
    if topic_relation == "new_topic":
        ui_prefix = "New topic \n\n"
    elif topic_relation == "same_topic":
        ui_prefix = "Continuing on the same topic \n\n"
    elif topic_relation == "partial":
        ui_prefix = "Partially related topic \n\n"
    elif topic_relation == "out_of_context":
        ui_prefix = "Out of context \n\n"
    elif topic_relation == "greeting":
        ui_prefix = "Hello! \n\n"
    else:
        ui_prefix = ""

    return ui_prefix + result["answer"]


# ------------------------------------------------------------------
# Gradio UI
# ------------------------------------------------------------------
demo = gr.ChatInterface(
    fn=chat_fn,
    title="RAG Chatbot (Topic-Aware)",
    description=(
        "Retrieval-Augmented chatbot with topic detection, "
        "current-topic tracking, guardrails, and confidence gating."
    ),
    examples=[
        "Hi",
        "What is a transformer model?",
        "Explain self-attention",
        "What is SQL LEFT JOIN?",
    ],
)

if __name__ == "__main__":
    logger.info("Launching Gradio app")
    demo.launch()
