
"""Main Streamlit application for the RAGNEXUS AI-platform."""

import logging

import streamlit as st

from backend.cleanup import SessionCleanup
from backend.cleanup_queue import CleanupQueue
from backend.cleanup_worker import CleanupWorker
from backend.config import get_settings
from backend.corpus_coordinator import CorpusCoordinator
from backend.evaluation import RAGEvaluator
from backend.graph import build_rag_graph
from backend.ingestion import DocumentIngestion
from backend.neo4j import SessionGraphStore
from backend.redis_client import RedisClient
from backend.retriever import SessionKeywordStore, SessionVectorStore
from backend.semantic_cache import SemanticCache
from backend.session_cache import SessionCache
from backend.session_lifecycle import SessionLifecycle
from backend.session_manager import SessionManager
from backend.state import SessionState

from frontend.chat import ChatDependencies, render_chat
from frontend.evaluation_dashboard import render_evaluation_dashboard
from frontend.monitoring import render_monitoring


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


st.set_page_config(
    page_title="RAGNEXUS AI ✨",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# pylint: disable=too-many-locals
@st.cache_resource(show_spinner="Initializing application services...")
def initialize_application():
    """Initialize and share application-wide backend resources."""

    settings = get_settings()

    redis_client = None
    vector_store = None
    keyword_store = None
    graph_store = None
    session_manager = None
    cleanup_service = None
    cleanup_worker = None

    try:
        redis_client = RedisClient()

        if not redis_client.ping():
            raise ConnectionError(
                "Redis connection could not be verified."
            )

        session_cache = SessionCache(redis_client)

        session_manager = SessionManager(
            storage_dir=settings.session_storage_dir,
            session_cache=session_cache,
        )

        cleanup_queue = CleanupQueue(redis_client)

        session_lifecycle = SessionLifecycle(
            session_manager=session_manager,
            cleanup_queue=cleanup_queue,
        )

        # One shared coordinator manages corpus generations.
        # Both ingestion and the RAG workflow must use this instance.
        corpus_coordinator = CorpusCoordinator()

        vector_store = SessionVectorStore()
        keyword_store = SessionKeywordStore()
        graph_store = SessionGraphStore()
        semantic_cache = SemanticCache(redis_client)

        ingestion = DocumentIngestion(
            vector_store=vector_store,
            graph_store=graph_store,
            semantic_cache=semantic_cache,
            keyword_store=keyword_store,
            corpus_coordinator=corpus_coordinator,
        )

        # Pass the same coordinator to the RAG workflow.
        rag_graph = build_rag_graph(
            vector_store=vector_store,
            graph_store=graph_store,
            semantic_cache=semantic_cache,
            keyword_store=keyword_store,
            corpus_coordinator=corpus_coordinator,
        )

        evaluator = RAGEvaluator()

        cleanup_service = SessionCleanup(
            session_manager=session_manager,
            vector_store=vector_store,
            graph_store=graph_store,
            semantic_cache=semantic_cache,
            keyword_store=keyword_store,
        )

        cleanup_worker = CleanupWorker(
            cleanup_service=cleanup_service,
            cleanup_queue=cleanup_queue,
            session_lifecycle=session_lifecycle,
            interval_seconds=settings.cleanup_interval_seconds,
        )

        cleanup_worker.start()

        logger.info(
            "Application services initialized successfully."
        )

        return {
            "redis_client": redis_client,
            "session_cache": session_cache,
            "session_manager": session_manager,
            "cleanup_queue": cleanup_queue,
            "session_lifecycle": session_lifecycle,
            "corpus_coordinator": corpus_coordinator,
            "vector_store": vector_store,
            "keyword_store": keyword_store,
            "graph_store": graph_store,
            "semantic_cache": semantic_cache,
            "ingestion": ingestion,
            "rag_graph": rag_graph,
            "evaluator": evaluator,
            "cleanup_service": cleanup_service,
            "cleanup_worker": cleanup_worker,
        }

    except Exception:  # pylint: disable=broad-exception-caught
        logger.exception("Application initialization failed.")

        if cleanup_worker is not None:
            cleanup_worker.stop()

        if cleanup_service is not None:
            cleanup_service.close()

        if session_manager is not None:
            session_manager.close()

        if graph_store is not None:
            graph_store.close()

        if keyword_store is not None:
            keyword_store.close()

        if vector_store is not None:
            vector_store.close()

        if redis_client is not None:
            redis_client.close()

        raise


def _restore_corpus_state(
    session,
    corpus_coordinator,
    semantic_cache,
) -> None:
    """Restore a session's persisted corpus generation and cache version."""
    get_corpus_version = getattr(
        semantic_cache,
        "get_corpus_version",
        None,
    )

    if not callable(get_corpus_version):
        raise TypeError(
            "Semantic cache must provide get_corpus_version() "
            "to restore persisted corpus state."
        )

    restore = getattr(
        corpus_coordinator,
        "restore",
        None,
    )

    if not callable(restore):
        raise TypeError(
            "Corpus coordinator must provide restore() "
            "to recover persisted corpus state."
        )

    corpus_version = str(
        get_corpus_version(session.session_id)
    )

    restore(
        session.session_id,
        session.corpus_generation,
        corpus_version,
    )

    logger.info(
        "Restored corpus state for session %s: generation=%s, version=%s",
        session.session_id,
        session.corpus_generation,
        corpus_version,
    )


def get_or_create_session(
    session_lifecycle,
    session_manager,
    corpus_coordinator=None,
    semantic_cache=None,
) -> str:
    """Get the current anonymous session or create a new one."""

    session_id = st.session_state.get("session_id")

    if isinstance(session_id, SessionState):
        session_id = session_id.session_id
        st.session_state["session_id"] = session_id

    previous_session_id = session_id

    if session_id:
        try:
            session = session_manager.get_session(session_id)
        except ValueError:
            logger.warning("Stored session ID is invalid.")
            session = None
            previous_session_id = None

        if session is not None:
            # Restore the persisted corpus state before RAG requests run.
            if (
                corpus_coordinator is not None
                and semantic_cache is not None
            ):
                _restore_corpus_state(
                    session,
                    corpus_coordinator,
                    semantic_cache,
                )

            return session_id

    new_session = session_lifecycle.create_session(
        previous_session_id=previous_session_id
    )

    session_id = new_session.session_id
    st.session_state["session_id"] = session_id

    logger.info("Created application session %s", session_id)

    return session_id


def render_sidebar(session_id: str) -> str:
    """Render navigation and session information."""

    with st.sidebar:
        st.title("🧠 RAGNEXUS AI ✨")
        st.caption("An End-to-End Intelligent RAG Platform")
        st.divider()

        selected_page = st.radio(
            "Navigation",
            ["Chat", "Evaluation", "Monitoring"],
            index=0,
            key="application_navigation",
        )

        st.divider()
        st.subheader("Session Information")
        st.code(session_id, language=None)
        st.caption("Anonymous session")
        st.divider()

        st.caption(
            "Your documents and knowledge graph are isolated "
            "from other sessions."
        )

        st.divider()
        st.caption("Developed by")
        st.markdown("**Mahesh M S**")
        st.caption("AI / ML Engineer")

        st.markdown(
            """
            [GitHub ↗](https://github.com/maheshmsgowda58) ·
            [LinkedIn ↗](https://www.linkedin.com/in/maheshmsgowda58) ·
            [Portfolio ↗](https://mahesh-ms.bolt.host/)
            """
        )

    return selected_page


def render_application():
    """Render the main application interface."""

    st.title("🧠 RAGNEXUS AI ✨")

    st.subheader("An End-to-End Intelligent RAG Platform")

    st.markdown(
        """
        **Hybrid Search | Self-RAG | Redis Semantic Caching |
        Dynamic Knowledge Graph | Automated Evaluation**

        ---

        **Developed by Mahesh M S ❤️**

        AI / ML Engineer

        [GitHub 💼↗](https://github.com/maheshmsgowda58) ·
        [LinkedIn 🤝 ↗](https://www.linkedin.com/in/maheshmsgowda58) ·
        [Portfolio 🚀↗](https://mahesh-ms.bolt.host/)
        """
    )

    st.markdown(
        """
        Upload your documents, ask questions, and explore
        answer-specific knowledge graphs using Self-RAG and Hybrid Search.
        """
    )

    st.info(
        """
        **⚠️Demo Application Notice⚠️**

        RAGNEXUS AI is currently hosted for demonstration and evaluation
        purposes. For the best experience, please upload small PDF documents.

        Large documents may take longer to process and consume additional
        computing resources. Thank you for trying RAGNEXUS AI!
        """
    )

    try:
        services = initialize_application()

    except Exception:  # pylint: disable=broad-exception-caught
        logger.exception("Unable to start the application.")

        st.error(
            "Application initialization failed. "
            "Please check the configured backend services."
        )

        st.stop()

    session_lifecycle = services["session_lifecycle"]
    session_manager = services["session_manager"]

    session_id = get_or_create_session(
        session_lifecycle,
        session_manager,
        corpus_coordinator=services["corpus_coordinator"],
        semantic_cache=services["semantic_cache"],
    )

    # Show confirmation after _end_session() triggers a rerun
    # and the session resolver creates the replacement session.
    session_notice = st.session_state.pop(
        "session_notice",
        None,
    )

    cleanup_job = st.session_state.pop(
        "session_cleanup_job",
        None,
    )

    if session_notice:
        st.success(session_notice)

    if cleanup_job:
        st.caption(
            f"Previous session cleanup job: {cleanup_job}"
        )

    selected_page = render_sidebar(session_id)

    if selected_page == "Chat":
        render_chat(
            session_id=session_id,
            ingestion=services["ingestion"],
            rag_graph=services["rag_graph"],
            chat_dependencies=ChatDependencies(
                session_lifecycle=session_lifecycle,
                semantic_cache=services["semantic_cache"],
                vector_store=services["vector_store"],
            ),
        )

    elif selected_page == "Evaluation":
        render_evaluation_dashboard(
            evaluator=services["evaluator"],
            vector_store=services["vector_store"],
            keyword_store=services["keyword_store"],
            session_id=session_id,
            corpus_coordinator=services["corpus_coordinator"],
        )

    elif selected_page == "Monitoring":
        render_monitoring(
            session_id=session_id,
            session_manager=session_manager,
        )


def main():
    """Streamlit application entry point."""

    render_application()


if __name__ == "__main__":
    main()
