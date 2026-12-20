# 🚀 RAGNEXUS AI
### An End-to-End Intelligent Retrieval-Augmented Generation (RAG) Platform

<p align="center">
  <strong>Hybrid Search · Self-RAG · Redis Semantic Caching · Dynamic Knowledge Graph · Automated Evaluation</strong>
</p>

<p align="center">
  <a href="https://ragnexus-ai-maheshmsgowda58.streamlit.app/">
    <img src="https://img.shields.io/badge/🚀_Live_Demo-Visit_App-FF4B4B?style=for-the-badge" alt="Live Demo"/>
  </a>
  <a href="https://github.com/maheshmsgowda58/RAGNEXUS-AI">
    <img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github" alt="GitHub"/>
  </a>
  <a href="https://hub.docker.com/r/maheshmsgowda58/ragnexus-ai">
    <img src="https://img.shields.io/badge/Docker_Hub-Image-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker Hub"/>
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?style=flat&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/LangGraph-Agent_Workflow-1C3C3C?style=flat" alt="LangGraph"/>
  <img src="https://img.shields.io/badge/LangChain-Framework-1C3C3C?style=flat&logo=langchain" alt="LangChain"/>
  <img src="https://img.shields.io/badge/Groq-LLM-F55036?style=flat" alt="Groq"/>
  <img src="https://img.shields.io/badge/FAISS-Vector_Search-00599C?style=flat" alt="FAISS"/>
  <img src="https://img.shields.io/badge/SQLite-FTS5-003B57?style=flat&logo=sqlite" alt="SQLite"/>
  <img src="https://img.shields.io/badge/Redis-Semantic_Cache-DC382D?style=flat&logo=redis&logoColor=white" alt="Redis"/>
  <img src="https://img.shields.io/badge/Neo4j-Knowledge_Graph-008CC1?style=flat&logo=neo4j&logoColor=white" alt="Neo4j"/>
  <img src="https://img.shields.io/badge/Docker-Containerization-2496ED?style=flat&logo=docker&logoColor=white" alt="Docker"/>
  <img src="https://img.shields.io/badge/uv-Dependency_Management-DE5FE9?style=flat" alt="uv"/>
  <img src="https://img.shields.io/badge/pytest-Testing-0A9EDC?style=flat&logo=pytest" alt="pytest"/>
</p>

---

## 🌐 Live Application

**Try RAGNEXUS AI:**  
👉 https://ragnexus-ai-maheshmsgowda58.streamlit.app/

**GitHub Repository:**  
👉 https://github.com/maheshmsgowda58/RAGNEXUS-AI

**Docker Hub:**  
👉 https://hub.docker.com/r/maheshmsgowda58/ragnexus-ai

---


## 📌 Project Overview

**RAGNEXUS AI** is an end-to-end intelligent Retrieval-Augmented Generation (RAG) platform designed to deliver accurate, context-aware, and evidence-grounded answers from user-provided documents.

It integrates **Self-RAG, Hybrid Retrieval, Redis Semantic Caching, Dynamic Knowledge Graphs, and Automated Evaluation** into a unified application, providing a comprehensive approach to document-based question answering.

Unlike conventional RAG systems that directly retrieve relevant content and generate responses, RAGNEXUS AI incorporates multiple stages of retrieval assessment, context validation, answer generation, evidence-grounded knowledge graph extraction, and automated quality evaluation. It also uses semantic caching and session lifecycle management to improve response efficiency and maintain session isolation.

The platform leverages **LangGraph** to orchestrate the RAG workflow, **FAISS** for vector similarity search, **SQLite FTS5** for keyword-based retrieval, and **Reciprocal Rank Fusion (RRF)** to combine retrieval results. **Redis** powers semantic caching and session management, while **Neo4j** stores dynamically extracted knowledge graphs.

For intelligent processing, RAGNEXUS AI uses **Groq-powered LLMs** across dedicated configurations for retrieval control, answer generation, graph extraction, answer-quality evaluation, and parallel chunk-relevance evaluation.

The platform also provides dedicated **Chat, Evaluation, and Monitoring** interfaces, enabling users to interact with documents, assess retrieval and answer quality, explore knowledge graph relationships, and monitor application activity.


### 🎯 What makes RAGNEXUS AI different?

- Combines semantic vector search and keyword-based search.
- Uses Reciprocal Rank Fusion (RRF) to combine retrieval results.
- Implements Self-RAG-style relevance grading and answer validation.
- Uses Redis semantic caching to reduce repeated LLM processing.
- Dynamically extracts and validates knowledge graph entities and relationships.
- Maintains evidence provenance for graph information.
- Supports isolated anonymous user sessions.
- Includes automated answer-quality and retrieval evaluation.
- Provides monitoring dashboards for application activity and performance.

---

## ❗ Problem Statement

Traditional document question-answering systems often face several challenges:

1. **Limited retrieval capability:** Vector-only retrieval may fail to identify exact keywords, technical terms, identifiers and specific phrases.

2. **Irrelevant context:** Retrieved documents may contain information that is not useful for answering the user's question.

3. **Hallucinated answers:** LLMs can generate answers that are not sufficiently supported by the available documents.

4. **Repeated processing:** Similar or repeated questions may trigger unnecessary retrieval and LLM calls.

5. **Lack of connected knowledge:** Traditional RAG systems primarily work with document chunks and do not naturally expose relationships between extracted concepts.

6. **Limited quality assessment:** Many simple RAG applications do not provide systematic evaluation of retrieval quality and generated answers.

7. **Session data isolation:** Multiple anonymous users require isolated document collections, chat histories, retrieval indexes and cache data.

### 💡 Proposed Solution

RAGNEXUS AI addresses these challenges through an integrated architecture:

| Challenge | RAGNEXUS AI Solution |
|---|---|
| Weak retrieval coverage | FAISS vector search + SQLite FTS5 keyword search |
| Inconsistent retrieval ranking | Reciprocal Rank Fusion |
| Irrelevant retrieved context | Retrieval relevance grading and query rewriting |
| Unsupported answers | Answer validation against retrieved context |
| Repeated LLM processing | Redis semantic caching |
| Missing entity relationships | Dynamic Neo4j knowledge graph |
| Unsupported graph information | Evidence and provenance validation |
| Lack of quality measurement | Automated RAG evaluation |
| Shared user data | Session isolation and lifecycle management |
| Limited observability | Monitoring and evaluation dashboards |

---

## 🖥️ Application Preview

### Main Chat Interface

Upload documents, ask questions and receive context-aware answers with the RAG pipeline.

![RAGNEXUS AI Chat Interface](assets/chat_page.png)

### Overall Application Architecture

The architecture illustrates how the Streamlit frontend communicates with the backend services, LangGraph workflow, hybrid retrieval, Redis caching, answer validation, Neo4j and evaluation components.

![RAGNEXUS AI Main Architecture](assets/Main_application_workflow_frontend_to_backend.png)

---


## ✨ Key Features

### 1. 📄 Document Ingestion

- Supports PDF, TXT, and Markdown (`.md`) document formats.
- Extracts and processes document content.
- Splits documents using recursive character-based text splitting.
- Generates dense vector embeddings using Sentence Transformers.
- Stores vector representations in FAISS using `IndexIDMap2`.
- Maintains keyword-based indexes using SQLite FTS5.
- Assigns stable chunk identifiers using document hashes and chunk positions.
- Tracks document and corpus generations for version-aware retrieval.
- Supports document replacement and index updates.
- Preserves the existing knowledge base when ingestion fails or produces no valid chunks.
- Performs document ingestion without triggering LLM calls or knowledge graph extraction.

### 2. 🔍 Hybrid Search

Combines semantic vector retrieval and keyword-based retrieval to improve document discovery and relevance.

**Semantic Vector Search**
- Uses FAISS for vector similarity search.
- Generates embeddings using `sentence-transformers/paraphrase-MiniLM-L3-v2`.
- Retrieves semantically related document chunks.
- Identifies relevant passages even when their wording differs from the user's query.

**Keyword Search**
- Uses SQLite FTS5 for full-text keyword retrieval.
- Identifies exact terms, phrases, and technical keywords.
- Complements semantic retrieval by capturing lexical matches.

**Reciprocal Rank Fusion (RRF)**

Combines ranked results from vector and keyword retrieval into a unified ranking.

The implementation uses:

`RRF score(d) = Σ 1 / (k + rank(d))`

where `k = 60` is the configured RRF constant.

This hybrid approach combines semantic understanding with exact keyword matching.

### 3. 🧠 Self-RAG Workflow

Uses LangGraph to orchestrate an adaptive Retrieval-Augmented Generation workflow.

- Retrieves relevant document chunks using hybrid retrieval.
- Evaluates retrieved document relevance.
- Rewrites queries when retrieved context is insufficient.
- Generates answers grounded in retrieved document evidence.
- Evaluates generated answers for relevance and faithfulness.
- Uses retrieval and generation assessment to guide the workflow.
- Maintains corpus-generation consistency throughout query processing.
- Preserves validated answers when optional knowledge graph extraction fails.

### 4. ⚡ Redis Semantic Caching

Uses Redis to reduce repeated LLM processing through semantic similarity-based caching.

- Stores reusable query-answer results.
- Performs semantic similarity-based cache lookup.
- Uses configurable similarity thresholds for cache matching.
- Tracks cache `HIT`, `MISS`, `DISABLED`, and `ERROR` states.
- Stores answers, sources, citations, context, and associated graph data.
- Supports session-aware cache isolation.
- Uses corpus-version-aware cache keys to prevent stale results.
- Reduces unnecessary repeated LLM calls for semantically similar queries.

### 5. 🕸️ Dynamic Knowledge Graph

Integrates Neo4j to dynamically extract and maintain evidence-grounded knowledge graphs.

- Extracts entities and relationships from retrieved question-answer evidence.
- Uses retrieved document content to support graph extraction.
- Validates extracted entities and relationships before database writes.
- Supports multiple relationship types and many-to-many relationships.
- Preserves relevant entity and relationship properties.
- Generates normalized entity identifiers.
- Maintains document provenance and evidence associations.
- Uses Neo4j constraints to maintain graph consistency.
- Retrieves relevant graph substructures for visualization.
- Displays knowledge graph relationships alongside generated answers.

**Important Design Decision:**

Knowledge graph extraction is not triggered during document upload. It runs at question-answering time using retrieved evidence, keeping ingestion independent of LLM-based graph processing.

### 6. 🔐 Anonymous Session Isolation

Provides session-based data isolation without requiring mandatory user authentication.

- No mandatory user login.
- Maintains separate session-level document and retrieval data.
- Isolates vector and keyword retrieval indexes.
- Supports session-aware semantic caching.
- Preserves chat history and associated answer graphs during corpus replacement.
- Uses session lifecycle management to track active sessions.
- Supports inactivity-based session cleanup.
- Uses a cleanup queue and background cleanup worker.
- Provides TTL-based cleanup as a fallback mechanism.

### 7. 📊 Automated RAG Evaluation

Provides automated evaluation of both generated answer quality and retrieval relevance.

**Answer Quality Evaluation — API4**

Uses a shared answer-evaluation configuration for both Chat and Evaluation Dashboard workflows.

Evaluates:
- Answer Relevance
- Faithfulness
- Context Relevance

**Chunk-Relevance Evaluation — API5 and API6**

Uses two dedicated LLM configurations to evaluate document chunk relevance in parallel.

- API5 handles chunk-relevance evaluation worker 1.
- API6 handles chunk-relevance evaluation worker 2.
- Both workers support Chat and Evaluation Dashboard workflows.
- Uses token-aware batching to manage LLM token consumption.
- Implements evaluation caching to avoid unnecessary repeated evaluations.
- Applies rate limiting to manage provider token-per-minute constraints.

**Retrieval Quality Metrics**

Evaluates retrieval performance using:

- Precision@K
- Recall@K
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (NDCG@K)

**Retrieval Comparison**

- Compares vector retrieval and hybrid retrieval.
- Evaluates retrieved chunks against relevant document candidates.
- Calculates Recall when the complete candidate document set is available.
- Provides retrieval and answer-quality results through the Evaluation Dashboard.

### 8. 📈 Monitoring Dashboard

Provides visibility into application activity, session lifecycle, retrieval performance, and evaluation results.

**Session Overview**
- Active session information.
- Session activity and lifecycle statistics.

**Document Ingestion**
- Document ingestion status.
- Ingested document information.
- Corpus and document generation tracking.

**Query Performance**
- Query execution time.
- Retrieval performance.
- Semantic cache HIT/MISS activity.

**Recent Query Activity**
- Recent query records.
- Answer-quality evaluation results.
- Retrieval-quality metrics.
- Knowledge graph activity and statistics.

### 9. 🖥️ Interactive Application Interface

Provides three dedicated interfaces through Streamlit.

**Chat**
- Upload PDF, TXT, and Markdown documents.
- Ask questions about uploaded documents.
- View evidence-grounded answers.
- Inspect sources and citations.
- View response execution time and semantic cache status.
- Explore associated knowledge graphs.

**Evaluation**
- Evaluate answer quality and retrieval relevance.
- Compare vector and hybrid retrieval.
- Review answer-quality and retrieval-quality metrics.
- Inspect evaluation results.

**Monitoring**
- Monitor session activity.
- Track document ingestion.
- Review query performance.
- Inspect recent query activity and evaluation statistics.



---


## 🔄 Application Workflows

RAGNEXUS AI consists of interconnected workflows for document ingestion, question answering, dynamic knowledge graph generation, automated evaluation, and application monitoring.

---

## 1. 📄 Document Ingestion Workflow

Documents are processed and indexed before they become available for question answering.

![Document Ingestion Workflow](assets/Document-ingestion-workflow.png)

**Processing Steps:**

1. User uploads a PDF, TXT, or Markdown document.
2. The ingestion module validates the uploaded file.
3. Document content is extracted and cleaned.
4. The extracted content is divided into overlapping chunks using recursive character-based text splitting.
5. Sentence Transformer embeddings are generated for each chunk.
6. Vector representations are stored in the FAISS index.
7. Document text and associated metadata are indexed in SQLite FTS5.
8. Document identifiers and corpus generation information are maintained.
9. The updated corpus becomes available for subsequent retrieval operations.

**Chunking Configuration**

| Parameter | Value |
|---|---:|
| Chunking Strategy | RecursiveCharacterTextSplitter |
| Chunk Size | 800 characters |
| Chunk Overlap | 150 characters |
| Retrieval Top K | 5 |
| Embedding Model | paraphrase-MiniLM-L3-v2 |
| Embedding Dimensions | 384 |

The chunking strategy is character-based rather than word-based. Overlapping chunks help preserve contextual continuity between adjacent document segments.

**Storage Architecture**

- **FAISS:** Stores dense vector representations for semantic similarity search.
- **SQLite FTS5:** Maintains searchable document text and metadata.
- **Corpus Coordinator:** Manages corpus generations and maintains consistency between retrieval indexes.

**Important Design Decisions:**

- Document ingestion does not invoke LLM-based processing.
- Neo4j knowledge graph extraction is not performed during document upload.
- Failed ingestion or ingestion producing zero valid chunks does not replace the existing knowledge base.
- Corpus replacement preserves the active session, chat history, and previously generated answer graphs.

---

## 2. 🔍 Question Answering Workflow

The question-answering workflow processes user queries, retrieves relevant document evidence, evaluates context, and generates grounded responses.

![Question Answering Workflow](assets/Question-answering-workflow.png)

**Processing Steps:**

1. User submits a question through the Streamlit Chat interface.
2. The application checks Redis for a semantically similar cached response.
3. If a cache HIT occurs, the reusable cached response and associated metadata are returned.
4. On a cache MISS, the question enters the LangGraph Self-RAG workflow.
5. FAISS vector search and SQLite FTS5 keyword search retrieve relevant document chunks concurrently.
6. Reciprocal Rank Fusion (RRF) combines the ranked retrieval results.
7. Retrieved document chunks undergo relevance evaluation.
8. If the retrieved context is insufficient, the query can be rewritten and retrieval repeated.
9. Relevant context is passed to the answer-generation LLM.
10. The generated answer undergoes grounding and hallucination validation.
11. The validated answer is returned to the user.
12. Eligible response data, including sources, citations, context, and associated metadata, is stored in Redis for semantic reuse.
13. Optional knowledge graph extraction can process the original question, generated answer, and supporting retrieved evidence.

**Self-RAG Capabilities:**

- Retrieval relevance assessment.
- Adaptive query rewriting.
- Evidence-grounded answer generation.
- Answer grounding and hallucination validation.
- Version-aware retrieval using the active corpus generation.

**Important Design Decision:**

Answer generation and validation take priority over optional knowledge graph extraction. A failure in optional graph processing should not invalidate an otherwise validated answer.

---

## 3. 🕸️ Dynamic Knowledge Graph Workflow

RAGNEXUS AI dynamically builds evidence-grounded knowledge graphs from question-answer interactions using Neo4j.

![Dynamic Knowledge Graph Workflow](assets/Dynamic-Knowledge-Graph-workflow.png)

**Processing Steps:**

1. Capture the original user question.
2. Obtain the generated and validated answer.
3. Collect supporting evidence from the retrieved document chunks.
4. Prepare the question-answer evidence for graph extraction.
5. Extract entities and relationships using the graph extraction LLM.
6. Normalize entity names, types, and identifiers.
7. Validate extracted entities against retrieved document evidence.
8. Validate relationships and their supporting evidence.
9. Reject unsupported entities and relationships.
10. Store validated entities and relationships in Neo4j.
11. Retrieve relevant graph substructures for visualization.

### Graph Validation and Provenance

The graph pipeline incorporates multiple validation and consistency mechanisms:

- Evidence matching against retrieved document chunks.
- Normalized entity identifiers.
- Entity and relationship validation.
- Document-level provenance.
- Limits on extracted entities and relationships.
- Support for multiple relationship types.
- Many-to-many entity relationships.
- Preservation of relevant entity and relationship properties.
- Neo4j uniqueness constraints.
- Controlled graph database writes.

These mechanisms help prevent unsupported information from being stored as established graph facts.


### Example Knowledge Graph

The Dynamic Knowledge Graph represents information as **entities (nodes)** and **relationships (edges)**, making connections between different pieces of information explicit and easier to explore.

- **Entities:** Represent identified objects, people, concepts, or other meaningful information extracted from retrieved document context.  *Examples include* MCP, LangChain, LangGraph, Python, FAISS, and Groq API.
- **Relationships:** Represent meaningful connections between entities and are stored as directed, typed relationships. *In this example*, the `USES_TECHNOLOGY` relationship connects applications and components to the technologies they use.
- **Multiple Connections:** A single entity can have relationships with multiple other entities, allowing the graph to represent complex interconnected information. *For example*, an application can connect to several technologies, while a technology can also be connected to multiple applications.
- **Multiple Relationship Types:** Two entities can have different types of relationships, with each relationship preserving its own meaning and properties.
- **Evidence-Grounded Extraction:** Entities and relationships are extracted from retrieved question-answer evidence and validated against the supporting context before being stored in Neo4j.

This structure supports interconnected, many-to-many relationships rather than limiting each entity to a single connection.

![Relevant Knowledge Graph](assets/relevant-knowledge-graph.png)


---

## 4. 📊 Automated Evaluation Workflow

RAGNEXUS AI provides automated evaluation of generated-answer quality and document retrieval relevance through dedicated evaluation components.

The evaluation architecture uses three Groq API configurations:

- **API4:** Shared answer-quality evaluation.
- **API5:** Chunk-relevance evaluation worker 1.
- **API6:** Chunk-relevance evaluation worker 2.

### Answer Quality Evaluation — API4

API4 is shared between the Chat interface and Evaluation Dashboard.

It evaluates generated answers using the following dimensions:

| Metric | Description |
|---|---|
| Answer Relevance | Measures how well the generated answer addresses the user's question. |
| Faithfulness | Evaluates whether the answer is supported by the retrieved context. |
| Context Relevance | Assesses the relevance of retrieved context to the question. |

### Parallel Chunk-Relevance Evaluation — API5 and API6

API5 and API6 work as parallel evaluation workers for both Chat and Evaluation Dashboard.

**API5 — Worker 1**
- Evaluates assigned document chunks for relevance.
- Processes token-aware evaluation batches.
- Uses shared evaluation caching.

**API6 — Worker 2**
- Evaluates additional document chunks in parallel.
- Uses token-aware batching and rate limiting.
- Shares the evaluation cache to avoid unnecessary repeated processing.

**Evaluation Optimizations:**

- Parallel chunk-relevance evaluation.
- Token-aware batch construction.
- Evaluation-result caching.
- Rolling rate limiting.
- Shared evaluation infrastructure across Chat and Dashboard.

### Retrieval Quality Evaluation

Retrieval performance is assessed using the following metrics:

| Metric | Description |
|---|---|
| Precision@K | Measures the proportion of retrieved chunks that are relevant. |
| Recall@K | Measures the proportion of relevant candidates retrieved. |
| MRR | Measures the ranking position of the first relevant result. |
| NDCG@K | Measures the quality of the ranked retrieval results. |

Recall is calculated when the complete candidate document set is available for evaluation.


### Evaluation Dashboard – Retrieval Comparison

The Evaluation Dashboard allows users to compare **Vector Retrieval** and **Hybrid Retrieval** performance using evaluation data from an existing chat conversation or manually entered information.

After providing the evaluation data, users can run the comparison to assess both retrieval strategies.

The dashboard displays the following retrieval information:

- **Retrieved Chunks:** Shows the number of document chunks retrieved by each retrieval strategy.
- **Latency:** Displays the time taken by each retrieval strategy to retrieve relevant chunks.
- **Side-by-Side Comparison:** Presents Vector Retrieval and Hybrid Retrieval results together, making their performance differences easier to analyze.

This comparison helps evaluate retrieval efficiency and understand how combining vector similarity search with keyword-based search affects retrieval performance.

![Evaluation Dashboard 1](assets/Evaluation_Dashboard_1.png)



### Evaluation Dashboard – Quality Metrics

The Quality Metrics dashboard provides a detailed assessment of **retrieval performance** and **generated answer quality**. It combines retrieval evaluation metrics with LLM-based answer assessment to help identify how effectively the system retrieves relevant information and generates accurate, context-aware responses.

**Retrieval Evaluation**

The dashboard compares Vector and Hybrid Retrieval using the following metrics:

- **Precision@K:** Measures the proportion of retrieved chunks that are relevant to the query.
- **Recall@K:** Measures the proportion of relevant chunks successfully retrieved from the complete candidate corpus.
- **Mean Reciprocal Rank (MRR):** Evaluates the ranking position of the first relevant retrieved chunk.
- **Normalized Discounted Cumulative Gain (NDCG@K):** Evaluates retrieval ranking quality by considering the relevance and position of retrieved chunks.
- **Top-K:** Indicates the number of chunks retrieved by each retrieval strategy.

The dashboard also displays the number of relevant chunks identified by the LLM out of the total available chunks. These relevance labels are estimates and are not human-verified ground truth.

**Answer Quality Evaluation**

The generated answer is evaluated using three LLM-based quality metrics:

- **Answer Relevance:** Measures how well the generated answer addresses the user's question.
- **Faithfulness:** Evaluates whether the factual statements in the answer are supported by the provided context, without unsupported or contradictory claims.
- **Context Relevance:** Measures how relevant the retrieved context is to the user's question.

Each metric includes a numerical score and an explanation describing the evaluation result.

Together, these metrics provide insights into retrieval effectiveness, answer accuracy, contextual relevance, and the overall quality of the RAG pipeline.

![Evaluation Dashboard 2](assets/Evaluation_Dashboard_2.png)



### Evaluation Dashboard – Evaluation History

The Evaluation History section allows users to review previously completed evaluations and inspect their results for individual questions.

Each evaluation record provides:

- **Evaluation Record:** Displays the evaluation name and timestamp, making it easier to identify and review previous evaluations.
- **Question:** Shows the original question used during the evaluation.
- **Generated Answer:** Displays the answer produced by RAGNEXUS AI, including formatted content such as tables where applicable.
- **Source Attribution:** Shows the supporting document and source information used to generate the answer, providing traceability to the original evidence.
- **Expected Answer:** Displays the expected or reference answer supplied for comparison.
- **Retrieval Comparison:** Provides access to the corresponding Vector Retrieval and Hybrid Retrieval performance results.

This evaluation history makes it easier to revisit previous assessments, inspect generated responses, verify their supporting sources, and review retrieval performance over time.

![Evaluation Dashboard 3](assets/Evaluation_Dashboard_3.png)


---

## 5. 📈 Monitoring Workflow

The monitoring interface provides visibility into application activity, session lifecycle, document ingestion, query performance, semantic caching, and evaluation results.


### Monitoring – Session and Document Information

The Application Monitoring dashboard provides an overview of the current anonymous session and document ingestion activity. It helps users track session status, query activity, and the documents indexed in the knowledge base.

**Session Overview**

Displays key information about the active session:

- **Session ID:** Unique identifier assigned to the anonymous user session.
- **Session Status:** Indicates whether the session is currently active.
- **Total Queries:** Displays the number of queries submitted during the session.
- **Created:** Shows when the session was created.
- **Last Activity:** Displays the timestamp of the most recent session activity.

**Document Ingestion**

Provides a summary of the document ingestion process:

- **Documents Ingested:** Displays the total number of documents successfully ingested into the knowledge base.
- **Total Chunks:** Shows the total number of document chunks generated and indexed for retrieval.

**Ingested Documents**

Displays information about individual documents added to the knowledge base, including:

- **Document Name:** Shows the uploaded document's filename.
- **Indexed Chunks:** Displays the number of chunks generated and indexed for that document.
- **Ingestion Timestamp:** Shows when the document was successfully ingested.

This monitoring view provides visibility into session activity and document indexing, helping users understand the current state of their RAG application.

![Monitoring Page 1](assets/Monitoring_page_1.png)



### Monitoring – Performance Overview

The Performance Overview section provides insights into query execution efficiency, semantic caching performance, and the quality of generated answers and retrieved results throughout the current session.

**Query Performance Metrics**

Displays key performance indicators for the session:

- **Total Queries:** Shows the total number of queries processed during the session.
- **Average Latency:** Displays the average time taken to process queries.
- **Cache Hits:** Shows the number of queries successfully served from the semantic cache.
- **Cache Hit Rate:** Represents the percentage of queries served through semantic cache hits.

**Answer Quality – Session Average**

Displays the average scores from completed Chat evaluations:

- **Answer Relevance:** Measures how effectively generated answers address user questions.
- **Faithfulness:** Evaluates whether generated answers are supported by the retrieved context.
- **Context Relevance:** Measures the relevance of retrieved context to the user's questions.

Each metric includes its average score and the number of completed evaluations used in the calculation.

**Retrieval Quality – Session Average**

Displays the average retrieval evaluation scores:

- **Precision@K:** Measures the proportion of retrieved chunks that are relevant.
- **Recall@K:** Measures the proportion of relevant chunks successfully retrieved from the complete candidate corpus.
- **MRR:** Evaluates the ranking position of the first relevant retrieved chunk.
- **NDCG@K:** Measures the quality of retrieved result rankings based on relevance and position.

The dashboard also displays the number of completed retrieval evaluations contributing to these averages.

**Recent Query Activity**

Provides a chronological history of recent queries processed during the session.

Each query entry displays:
- **Query:** The question submitted by the user.
- **Cache Status:** Indicates whether the query resulted in a semantic cache HIT or MISS.
- **Latency:** Shows the time taken to process the query.
- **Execution Status:** Indicates whether query processing completed successfully.

Users can expand individual query records to inspect detailed performance metrics and answer and retrieval evaluation explanations.

This monitoring section helps analyze application performance, understand semantic cache effectiveness, track answer and retrieval quality, and investigate individual query execution results.

![Monitoring Page 2](assets/Monitoring_page_2.png)


### Monitoring – Query-Level Details

The Query-Level Details section provides an in-depth view of individual query execution, allowing users to inspect retrieval performance, semantic caching results, knowledge graph statistics, and answer quality.

Each expanded query record displays the following information:

**Query Execution and Cache Information**

- **Cache Status:** Indicates whether the response was served from the Redis semantic cache (`HIT` or `MISS`).
- **Latency:** Displays the total time taken to process the query.
- **Graph Entities:** Shows the number of entities extracted for the knowledge graph.
- **Graph Relationships:** Displays the number of relationships identified between extracted entities.

**Retrieval Details**

- **Retrieved Chunks:** Displays the number of document chunks retrieved for the query.
- **Top-K:** Indicates the configured number of top-ranked chunks used during retrieval.

**Answer Quality Evaluation**

Displays individual answer-quality scores:

- **Answer Relevance:** Measures how effectively the generated answer addresses the user's question.
- **Faithfulness:** Evaluates whether the generated answer is supported by the retrieved context.
- **Context Relevance:** Measures the relevance of retrieved information to the question.
- **Overall Quality:** Provides an aggregate assessment of the evaluated answer quality.

**Retrieval Quality Evaluation**

Displays retrieval performance metrics for the individual query:

- **Precision@K:** Measures the proportion of retrieved chunks that are relevant.
- **Recall@K:** Measures the proportion of relevant chunks successfully retrieved from the complete candidate corpus.
- **MRR:** Evaluates the ranking position of the first relevant chunk.
- **NDCG@K:** Measures the quality of retrieved results based on relevance and ranking position.

Individual evaluation metrics also include detailed scores and explanations, helping users understand why a particular answer or retrieval result received its evaluation score.

This query-level monitoring provides transparency into the RAG pipeline and helps investigate response latency, cache effectiveness, retrieval quality, answer accuracy, and knowledge graph generation.

![Monitoring Page 3](assets/Monitoring_page_3.png)


### Session Lifecycle and Cleanup

The monitoring and session management components work together to maintain session-level isolation and manage application resources.

- Tracks active session information.
- Maintains session-aware document and retrieval data.
- Supports inactivity-based session expiration.
- Uses Redis-backed cleanup coordination.
- Processes pending cleanup tasks through a background worker.
- Supports TTL-based cleanup as a fallback mechanism.

This provides operational visibility into the application while supporting controlled session lifecycle management.


---


# 🏗️ System Architecture

RAGNEXUS AI follows a modular architecture integrating frontend interaction, backend orchestration, hybrid retrieval, LLM-based processing, persistent storage, semantic caching, dynamic knowledge graph generation, and automated evaluation.

The application is organized into presentation, workflow orchestration, AI services, retrieval, storage, evaluation, corpus management, and session management components.

### Architecture Components

| Layer | Responsibilities | Technologies |
|---|---|---|
| Presentation | Chat interface, document uploads, evaluation, and monitoring | Streamlit |
| Workflow Orchestration | RAG state management and workflow execution | LangGraph |
| LLM Services | Retrieval control, answer generation, graph extraction, and evaluation | Groq, LangChain |
| Embedding | Document and query vector generation | Sentence Transformers |
| Vector Retrieval | Semantic similarity search and vector persistence | FAISS |
| Keyword Retrieval | Full-text keyword indexing and search | SQLite FTS5 |
| Retrieval Fusion | Combining and ranking vector and keyword results | Reciprocal Rank Fusion (RRF) |
| Semantic Caching | Semantic query matching and cached response storage | Redis |
| Knowledge Graph | Entity extraction, relationship validation, and graph storage | Neo4j |
| Answer Evaluation | Answer relevance, faithfulness, and context relevance | Groq API4 |
| Chunk-Relevance Evaluation | Parallel document chunk-relevance assessment | Groq API5 and API6 |
| Retrieval Evaluation | Precision@K, Recall@K, MRR, and NDCG@K | Custom Evaluation Pipeline |
| Session Management | Session isolation, lifecycle tracking, and cleanup | Redis, SQLite, Application Services |
| Corpus Management | Corpus generation tracking and version-aware retrieval | Corpus Coordinator |

### High-Level Architecture

The following diagram illustrates document ingestion, question answering, hybrid retrieval, semantic caching, knowledge graph generation, automated evaluation, and monitoring.

```mermaid
flowchart TD
    A[User] --> B[Streamlit Frontend]

    %% Document Ingestion
    B --> C[Document Ingestion]
    C --> D[Text Extraction and Cleaning]
    D --> E[Recursive Character Text Splitting]

    E --> F[Sentence Transformer Embeddings]
    E --> G[SQLite FTS5 Keyword Index]

    F --> H[FAISS Vector Index]
    G --> I[Keyword Index]

    H --> J[Corpus Coordinator]
    I --> J

    %% Question Answering
    B --> K[User Question]
    K --> L[Redis Semantic Cache]

    L -->|Cache HIT| M[Cached Response]
    L -->|Cache MISS| N[LangGraph Self-RAG Workflow]

    %% Hybrid Retrieval
    N --> O[Hybrid Retrieval]
    J --> O

    O --> P[Reciprocal Rank Fusion]
    P --> Q[Document Relevance Grading]

    Q -->|Insufficient Context| R[Query Rewriting]
    R --> O

    Q -->|Relevant Context| S[Groq Answer Generation]
    S --> T[Answer Validation]
    T --> U[Final Answer]

    %% Optional Knowledge Graph Processing
    T -.-> V[Knowledge Graph Extraction]
    V --> W[Evidence Validation]
    W --> X[Neo4j Knowledge Graph]

    %% Cache Storage
    U --> Y[Store Response and Associated Metadata]
    X -.-> Y
    Y --> L

    %% Automated Evaluation
    B --> Z[Evaluation Dashboard]
    Z --> AA[API4 Answer Quality Evaluation]
    Z --> AB[API5 Chunk Evaluation Worker 1]
    Z --> AC[API6 Chunk Evaluation Worker 2]

    AA --> AD[Evaluation Results]
    AB --> AD
    AC --> AD

    %% Monitoring
    M --> AE[Monitoring Dashboard]
    U --> AE
    L --> AE
    X --> AE
    AD --> AE
```

### Core Processing Workflows

**1. Document Ingestion**

- Accepts PDF, TXT, and Markdown documents.
- Extracts and cleans document content.
- Splits content into overlapping chunks using recursive character-based text splitting.
- Generates embeddings using Sentence Transformers.
- Stores vector representations in FAISS.
- Indexes document text using SQLite FTS5.
- Uses corpus generation management to maintain consistent retrieval indexes.
- Supports document replacement and index updates.
- Does not invoke LLM-based knowledge graph extraction during ingestion.

**2. Question Answering**

- Receives a user question through the Streamlit Chat interface.
- Checks Redis for a semantically similar cached response.
- Returns a reusable cached response on a cache HIT.
- Executes the LangGraph Self-RAG workflow on a cache MISS.
- Retrieves relevant chunks using FAISS and SQLite FTS5.
- Combines ranked results using Reciprocal Rank Fusion.
- Evaluates retrieved document relevance.
- Rewrites the query when retrieved context is insufficient.
- Generates an answer using retrieved document evidence.
- Validates the generated answer.
- Stores reusable response information and associated metadata in Redis.

**3. Dynamic Knowledge Graph Generation**

- Runs during question-answering rather than document ingestion.
- Uses retrieved question-answer evidence for graph extraction.
- Extracts entities and their relationships.
- Validates extracted entities and relationships against supporting evidence.
- Stores validated graph information in Neo4j.
- Maintains document provenance and relationship properties.
- Supports relevant graph retrieval and visualization.

**4. Automated Evaluation**

RAGNEXUS AI uses three dedicated Groq API configurations for answer-quality and chunk-relevance evaluation.

**API4 — Answer Quality Evaluation**

- Shared by Chat and Evaluation Dashboard.
- Evaluates Answer Relevance.
- Evaluates Faithfulness.
- Evaluates Context Relevance.

**API5 and API6 — Parallel Chunk-Relevance Evaluation**

- API5 handles chunk-evaluation worker 1.
- API6 handles chunk-evaluation worker 2.
- Both workers are shared by Chat and Evaluation Dashboard.
- Uses token-aware batching to manage token consumption.
- Uses evaluation caching to avoid unnecessary repeated processing.
- Applies rate limiting to manage provider token-per-minute constraints.

**Retrieval Quality Evaluation**

Measures retrieval performance using:

- Precision@K
- Recall@K
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (NDCG@K)

Supports comparison between vector retrieval and hybrid retrieval. Recall is calculated when the complete candidate document set is available.

**5. Session and Monitoring Management**

- Maintains session-level data isolation.
- Tracks session lifecycle and corpus generations.
- Uses Redis-backed session management and cleanup coordination.
- Supports inactivity-based session cleanup.
- Uses a background cleanup worker and TTL fallback.
- Monitors document ingestion and query activity.
- Tracks query execution time and semantic cache activity.
- Presents evaluation and application statistics through dedicated dashboards.

```

---

# 🧰 Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Streamlit | Interactive web application |
| LangChain | LLM and retrieval integrations |
| LangGraph | Stateful AI workflow orchestration |
| Groq | LLM inference |
| Sentence Transformers | Text embedding generation |
| FAISS | Vector similarity search |
| SQLite FTS5 | Full-text keyword search |
| Redis | Semantic caching and session-related state |
| Neo4j | Knowledge graph database |
| Reciprocal Rank Fusion | Hybrid retrieval ranking |
| pytest | Automated testing |
| Pylint | Static code analysis |
| uv | Python dependency and environment management |
| Docker | Containerization and deployment |

---

# 📁 Project Structure

```text

RAGNEXUS-AI/
│
├── .github/
│   └── workflows/
│       └── ci.yml
├── .streamlit/
│   └── config.toml
├── assets/
│   ├── chat_page.png
│   ├── Document-ingestion-workflow.png
│   ├── Dynamic-Knowledge-Graph-workflow.png
│   ├── Evaluation_Dashboard_1.png
│   ├── Evaluation_Dashboard_2.png
│   ├── Evaluation_Dashboard_3.png
│   ├── Main_application_workflow_frontend_to_backend.png
│   ├── Monitoring_page_1.png
│   ├── Monitoring_page_2.png
│   ├── Monitoring_page_3.png
│   ├── Question-answering-workflow.png
│   └── relevant-knowledge-graph.png
├── backend/
│   ├── __init__.py
│   ├── chat_eval_calc.py
│   ├── cleanup.py
│   ├── cleanup_queue.py
│   ├── cleanup_worker.py
│   ├── config.py
│   ├── corpus_coordinator.py
│   ├── errors.py
│   ├── evaluation.py
│   ├── evaluation_helpers.py
│   ├── graph.py
│   ├── graph_extraction.py
│   ├── graph_helpers.py
│   ├── graph_validation.py
│   ├── ingestion.py
│   ├── keyword_store.py
│   ├── llm_utils.py
│   ├── neo4j.py
│   ├── nodes.py
│   ├── prompts.py
│   ├── redis_client.py
│   ├── retrieval_fusion.py
│   ├── retriever.py
│   ├── semantic_cache.py
│   ├── session_cache.py
│   ├── session_lifecycle.py
│   ├── session_manager.py
│   ├── state.py
│   └── vector_persistence.py
├── frontend/
│   ├── __init__.py
│   ├── chat.py
│   ├── chat_evaluation.py
│   ├── evaluation_dashboard.py
│   ├── evaluation_dashboard_helpers.py
│   ├── graph_visualization.py
│   ├── monitoring.py
│   └── monitoring_evaluation.py
├── tests/
│   ├── __init__.py
│   ├── benchmark_embeddings.py
│   ├── fakes.py
│   ├── test_app.py
│   ├── test_chat.py
│   ├── test_chat_evaluation.py
│   ├── test_cleanup.py
│   ├── test_cleanup_queue.py
│   ├── test_cleanup_worker.py
│   ├── test_config.py
│   ├── test_corpus_coordinator.py
│   ├── test_evaluation.py
│   ├── test_evaluation_dashboard_helpers.py
│   ├── test_evaluation_helpers.py
│   ├── test_graph.py
│   ├── test_graph_relationship_directions.py
│   ├── test_graph_validation.py
│   ├── test_graph_visualization.py
│   ├── test_ingestion.py
│   ├── test_keyword_store_generations.py
│   ├── test_llm_utils.py
│   ├── test_neo4j.py
│   ├── test_neo4j_properties.py
│   ├── test_nodes.py
│   ├── test_nodes_graph_extraction.py
│   ├── test_prompts.py
│   ├── test_redis.py
│   ├── test_retriever.py
│   ├── test_retriever_generations.py
│   ├── test_semantic_cache.py
│   ├── test_session_cache.py
│   ├── test_session_lifecycle.py
│   └── test_session_manager.py
├── .coverage
├── .dockerignore
├── .env
├── .env.example
├── .gitignore
├── .python-version
├── app.py
├── docker-compose.yml
├── Dockerfile
├── main.py
├── pyproject.toml
├── README.md
├── requirements.txt
└── uv.lock

```

**Runtime data:** The `.data/` directory is generated by the application and is intentionally excluded from source control. It may contain session files, indexes, SQLite databases, logs and backups.

---


# ⚙️ Installation and Setup

Follow these steps to set up and run **RAGNEXUS AI** locally.

## 1. Prerequisites

Ensure the following tools and services are available:

| Requirement | Purpose |
|---|---|
| Python 3.12 | Application runtime |
| Git | Repository cloning and version control |
| uv | Python environment and dependency management |
| Docker Desktop | Optional containerized execution |
| Groq API Key | LLM inference for RAG workflows |
| Neo4j Database | Dynamic knowledge graph storage |
| Redis-Compatible Service | Semantic caching and session management |

**External Services:**
- **Groq:** Obtain an API key from [Groq Console](https://console.groq.com/).
- **Neo4j:** Create a database using [Neo4j AuraDB](https://neo4j.com/cloud/aura/) or configure a compatible Neo4j deployment.
- **Redis:** Configure a Redis-compatible service, such as [Upstash Redis](https://upstash.com/).

### Install uv

Install uv using pip:

```powershell
pip install uv
```

Verify the installations:

```powershell
uv --version
python --version
```

## 2. Clone the Repository

Clone the RAGNEXUS AI repository and navigate to the project directory:

```powershell
git clone https://github.com/maheshmsgowda58/RAGNEXUS-AI.git

cd RAGNEXUS-AI
```

## 3. Create and Activate the Virtual Environment

Create a virtual environment using Python 3.12:

```powershell
uv venv --python 3.12
```

Activate the virtual environment in PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

## 4. Install Dependencies

Install the project dependencies using uv:

```powershell
uv sync --frozen
```

The project uses:

- **`pyproject.toml`** – Defines project metadata, Python requirements, dependencies, and configuration.
- **`uv.lock`** – Locks dependency versions to ensure reproducible installations.

`uv sync --frozen` installs dependencies using the existing lockfile without modifying it.

**Note:** There is no need to install `requirements.txt` separately when using uv.



## 5. Environment Configuration

RAGNEXUS AI requires environment variables to configure Groq LLMs, Neo4j AuraDB, Redis, semantic caching, session management, embedding models, and document retrieval.

### Create the Environment File

Create a `.env` file in the project root directory using the provided example:

```powershell
Copy-Item .env.example .env
```

Open `.env` and replace the placeholder values with your actual API keys, database credentials, and service connection details.

### 5.1 Groq API Configuration

RAGNEXUS AI uses six dedicated Groq API configurations to distribute LLM workloads across the RAG pipeline and evaluation processes.

All six configurations use the `openai/gpt-oss-120b` model.

| API | Configuration | Responsibility |
|---|---|---|
| API 1 | RAG Control | Document relevance grading, query rewriting, and hallucination grading |
| API 2 | Answer Generation | Generates the final RAG response |
| API 3 | Knowledge Graph Extraction | Entity and relationship extraction |
| API 4 | Shared Answer Evaluation | Evaluates answer relevance, faithfulness, and context relevance for Chat and Evaluation Dashboard |
| API 5 | Chunk Evaluation – Worker 1 | Evaluates a portion of corpus chunks for retrieval relevance |
| API 6 | Chunk Evaluation – Worker 2 | Evaluates the remaining corpus chunks in parallel with API 5 |

**Parallel Chunk Evaluation**

API 5 and API 6 operate as parallel workers for both Chat evaluation and the Evaluation Dashboard. Their relevance judgments are combined to calculate retrieval evaluation metrics:

- Precision@K
- Recall@K
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (NDCG@K)

API 4 is shared between Chat and Dashboard answer-quality evaluation, avoiding separate API allocations for the two interfaces.

### 5.2 Neo4j AuraDB Configuration

Neo4j is used as the graph database for storing dynamically extracted entities and relationships.

Configure the following variables:

| Variable | Description |
|---|---|
| `NEO4J_URI` | Neo4j database connection URI |
| `NEO4J_USERNAME` | Neo4j database username |
| `NEO4J_PASSWORD` | Neo4j database password |
| `NEO4J_DATABASE` | Target Neo4j database name |
| `AURA_INSTANCEID` | Neo4j Aura instance identifier |
| `AURA_INSTANCENAME` | Neo4j Aura instance name |

RAGNEXUS AI uses the extracted knowledge graph to represent interconnected entities, typed relationships, and their associated properties.

### 5.3 Redis – Upstash Configuration

Redis provides the infrastructure for semantic caching and anonymous session management.

| Variable | Description |
|---|---|
| `REDIS_URL` | Upstash Redis connection URL |
| `REDIS_KEY_PREFIX` | Prefix used for Redis keys |
| `REDIS_SOCKET_TIMEOUT` | Redis socket operation timeout |
| `REDIS_CONNECT_TIMEOUT` | Redis connection timeout |

### 5.4 Semantic Cache Configuration

Semantic caching helps avoid repeated LLM processing for sufficiently similar queries.

| Variable | Description |
|---|---|
| `SEMANTIC_CACHE_ENABLED` | Enables or disables semantic caching |
| `SEMANTIC_CACHE_TTL_SECONDS` | Cache entry time-to-live in seconds |
| `SEMANTIC_CACHE_SIMILARITY_THRESHOLD` | Similarity threshold used to identify cache matches |

Default example configuration:

| Parameter | Value |
|---|---:|
| Semantic Cache | Enabled |
| Cache TTL | 3600 seconds |
| Similarity Threshold | 0.85 |

### 5.5 Session Registry Retention

| Variable | Description |
|---|---|
| `SESSION_REGISTRY_RETENTION_SECONDS` | Retention period for session registry records, in seconds |

The example configuration uses `86400` seconds (24 hours).

### 5.6 Hugging Face Embedding Configuration

RAGNEXUS AI uses Sentence Transformers to convert document chunks and user queries into vector embeddings.

| Variable | Description |
|---|---|
| `EMBEDDING_MODEL` | Hugging Face embedding model identifier |

Configured model:

`sentence-transformers/paraphrase-MiniLM-L3-v2`

The model generates 384-dimensional embeddings used for FAISS vector similarity search.

### 5.7 Retrieval and Chunking Configuration

These variables control document splitting and the number of chunks retrieved during question answering.

| Variable | Description |
|---|---|
| `RETRIEVAL_TOP_K` | Number of top-ranked chunks retrieved |
| `CHUNK_SIZE` | Maximum document chunk size in characters |
| `CHUNK_OVERLAP` | Overlapping characters between consecutive chunks |

Default configuration:

| Parameter | Value |
|---|---:|
| Retrieval Top-K | 5 |
| Chunk Size | 800 |
| Chunk Overlap | 150 |

### 5.8 Example Configuration Format

The following example illustrates the main environment variable names and their configuration format:

```dotenv
# =====================================
# Groq API Configuration
# =====================================

# API 1 - RAG Control
GROQ_CONTROL_API_KEY=your_groq_control_api_key
GROQ_CONTROL_MODEL=openai/gpt-oss-120b

# API 2 - Answer Generation
GROQ_ANSWER_API_KEY=your_groq_answer_api_key
GROQ_ANSWER_MODEL=openai/gpt-oss-120b

# API 3 - Knowledge Graph Extraction
GROQ_GRAPH_API_KEY=your_groq_graph_api_key
GROQ_GRAPH_MODEL=openai/gpt-oss-120b

# API 4 - Shared Answer Evaluation
GROQ_EVALUATION_API_KEY=your_groq_evaluation_api_key
GROQ_EVALUATION_MODEL=openai/gpt-oss-120b

# API 5 - Chunk Evaluation Worker 1
GROQ_CHUNK_EVALUATION_API_KEY=your_groq_chunk_evaluation_api_key
GROQ_CHUNK_EVALUATION_MODEL=openai/gpt-oss-120b

# API 6 - Chunk Evaluation Worker 2
GROQ_CHUNK_EVALUATION_API_KEY_2=your_groq_chunk_evaluation_api_key_2
GROQ_CHUNK_EVALUATION_MODEL_2=openai/gpt-oss-120b


# =====================================
# Neo4j AuraDB
# =====================================
NEO4J_URI=neo4j+s://your-instance.databases.neo4j.io
NEO4J_USERNAME=your_neo4j_username
NEO4J_PASSWORD=your_neo4j_password
NEO4J_DATABASE=neo4j

AURA_INSTANCEID=your_aura_instance_id
AURA_INSTANCENAME=self-rag


# =====================================
# Redis - Upstash
# =====================================
REDIS_URL=rediss://default:your_upstash_password@your_upstash_host:6379

REDIS_KEY_PREFIX=selfrag
REDIS_SOCKET_TIMEOUT=5
REDIS_CONNECT_TIMEOUT=5


# =====================================
# Semantic Cache
# =====================================
SEMANTIC_CACHE_ENABLED=true
SEMANTIC_CACHE_TTL_SECONDS=3600
SEMANTIC_CACHE_SIMILARITY_THRESHOLD=0.85


# =====================================
# Session Registry Retention
# =====================================
SESSION_REGISTRY_RETENTION_SECONDS=86400


# =====================================
# Hugging Face Embeddings
# =====================================
EMBEDDING_MODEL=sentence-transformers/paraphrase-MiniLM-L3-v2


# =====================================
# Retrieval and Chunking
# =====================================
RETRIEVAL_TOP_K=5
CHUNK_SIZE=800
CHUNK_OVERLAP=150
```

The exact environment variable names, model settings, and default values are defined in `.env.example` and `backend/config.py`. Always refer to these files as the source of truth when configuring the application.

### Important Security Notes

- Never commit your `.env` file or expose API keys, database passwords, or Redis credentials.
- Keep `.env.example` updated with variable names and placeholder values only.
- Ensure `.env` is excluded through `.gitignore`.
- Configure all six Groq API keys according to your API allocation.
- Provide valid Neo4j AuraDB and Redis connection credentials.
- Use your deployment platform's secrets management when deploying the application.

## 6. Run the Application

After configuring your environment variables and installing the dependencies, start the Streamlit application:

```powershell
uv run streamlit run app.py
```

Once the application starts successfully, open the following URL in your browser:

```text
http://localhost:8501
```

You can now access the RAGNEXUS AI interface and explore its three main sections:

- **Chat:** Interact with uploaded documents using the Self-RAG pipeline.
- **Evaluation:** Compare retrieval performance and evaluate generated answer quality.
- **Monitoring:** Track session activity, document ingestion, query performance, semantic caching, and evaluation metrics.


---

# 🐳 Docker Setup and Deployment

RAGNEXUS AI supports containerized deployment using Docker.

Docker packages the application and its dependencies into a reproducible environment.

## 1. Prerequisites

- Install Docker Desktop.
- Start Docker Desktop.
- Verify the installation.

```powershell
docker --version
docker compose version
```

## 2. Configure Environment Variables

Create your `.env` file using `.env.example`.

Configure your Groq, Redis and Neo4j credentials.

Do not place real credentials inside the Dockerfile or commit them to GitHub.

## 3. Build the Docker Image

From the root directory of the repository:

```powershell
docker build -t maheshmsgowda58/ragnexus-ai:latest .
```

## 4. Run the Docker Container

```powershell
docker run --env-file .env -p 8501:8501 maheshmsgowda58/ragnexus-ai:latest
```

Open:

```text
http://localhost:8501
```

The Redis and Neo4j services must be reachable from the container using their configured connection URLs.

## 5. Run Using Docker Compose

If using the provided `docker-compose.yml`:

```powershell
docker compose up --build
```

To run in the background:

```powershell
docker compose up --build -d
```

To stop:

```powershell
docker compose down
```

Check running containers:

```powershell
docker ps
```

## 6. Publish to Docker Hub

Docker Hub repository:

https://hub.docker.com/r/maheshmsgowda58/ragnexus-ai

Login:

```powershell
docker login
```

Build the release image:

```powershell
docker build -t maheshmsgowda58/ragnexus-ai:v1.0.0 .
```

Tag the latest version:

```powershell
docker tag maheshmsgowda58/ragnexus-ai:v1.0.0 maheshmsgowda58/ragnexus-ai:latest
```

Push both tags:

```powershell
docker push maheshmsgowda58/ragnexus-ai:v1.0.0

docker push maheshmsgowda58/ragnexus-ai:latest
```

## 7. Pull and Run the Published Image

Pull:

```powershell
docker pull maheshmsgowda58/ragnexus-ai:latest
```

Run:

```powershell
docker run --env-file .env -p 8501:8501 maheshmsgowda58/ragnexus-ai:latest
```

**Note:** Docker image tags and published versions should be updated after validating the corresponding source code and deployment configuration.

---

# 🧪 Testing and Code Quality

RAGNEXUS AI includes automated tests covering the main application components.

Run the full test suite:

```powershell
uv run pytest -v
```

Check dependency compatibility:

```powershell
uv pip check
```

Run Pylint on the backend:

```powershell
uv run pylint backend/
```

The test suite covers:

- Application and chat functionality.
- Document ingestion.
- Vector and keyword retrieval.
- Hybrid retrieval.
- RAG workflow nodes.
- Answer evaluation.
- Graph extraction and validation.
- Neo4j operations.
- Redis caching.
- Session isolation and cleanup.

---

# 🔒 Security and Data Management

Security and session isolation are important parts of the architecture.

- API credentials are managed through environment variables.
- `.env` is excluded from Git.
- `.env.example` provides configuration placeholders.
- Anonymous user sessions are isolated.
- Document and session data are managed separately.
- Cache invalidation accounts for corpus updates.
- Graph writes are performed only after evidence validation.
- Runtime data is not intended to be committed to the repository.

Do not publish credentials, private documents, session data or database backups.

---

# 🚀 Deployment

The application has a live Streamlit deployment.

**Live Demo:**  
https://ragnexus-ai-maheshmsgowda58.streamlit.app/

**Source Code:**  
https://github.com/maheshmsgowda58/RAGNEXUS-AI

**Docker Hub:**  
https://hub.docker.com/r/maheshmsgowda58/ragnexus-ai

The application requires its external service credentials and database connectivity to be configured in the deployment environment.

---

# 🛣️ Future Improvements

Potential future enhancements include:

- Advanced retrieval and reranking strategies.
- More comprehensive evaluation benchmarks.
- Expanded knowledge graph exploration.
- Improved observability and performance analytics.
- Additional document formats.
- Further deployment and scalability improvements.
- Enhanced CI/CD and container publishing automation.

---

# 🤝 Contributing

Contributions are welcome!

RAGNEXUS AI is an evolving project, and improvements to retrieval, evaluation, caching, graph validation, performance, testing and documentation are appreciated.

If you would like to contribute:

1. Fork the repository.
2. Clone your fork.
3. Create a feature branch.

   ```bash
   git checkout -b feature/your-feature
   ```

4. Make your changes and add appropriate tests.
5. Commit your changes.

   ```bash
   git commit -m "Add your feature"
   ```

6. Push your branch.

   ```bash
   git push origin feature/your-feature
   ```

7. Open a Pull Request against the main repository.

Before submitting a Pull Request, please ensure that:

- Existing tests pass.
- New functionality includes suitable tests.
- No credentials or sensitive information are committed.
- Documentation is updated where necessary.

### ⭐ Support the Project

If you find RAGNEXUS AI useful:

- ⭐ Star this repository.
- 🍴 Fork the project.
- 🛠️ Contribute improvements.
- 📢 Share it with the developer community.

Your support helps improve and maintain the project!

---

# 📜 License

This project is intended to be released under the **MIT License**.

See the [LICENSE](LICENSE) file for more information.

---

# 🙏 Acknowledgements

Special thanks to the open-source tools, developers and communities that make projects like RAGNEXUS AI possible.

Key technologies and communities:

- [Python](https://www.python.org/)
- [Streamlit](https://streamlit.io/)
- [LangChain](https://www.langchain.com/)
- [LangGraph](https://www.langchain.com/langgraph)
- [Groq](https://groq.com/)
- [Sentence Transformers](https://www.sbert.net/)
- [FAISS](https://github.com/facebookresearch/faiss)
- [SQLite](https://www.sqlite.org/)
- [Redis](https://redis.io/)
- [Neo4j](https://neo4j.com/)
- [Docker](https://www.docker.com/)
- [uv](https://docs.astral.sh/uv/)
- [pytest](https://pytest.org/)

---

## 🔎 Search Keywords and Related Technologies

RAGNEXUS AI is an end-to-end **Retrieval-Augmented Generation (RAG), Self-RAG, Generative AI and Agentic AI project** built with Python. It demonstrates practical implementation of intelligent document retrieval, context-aware question answering, hybrid search, semantic caching, knowledge graph construction and automated evaluation.

**Project keywords and related search terms:**

- RAGNEXUS AI – Intelligent RAG Platform
- Mahesh M S – AI and Generative AI Projects
- Retrieval-Augmented Generation (RAG) Application
- Self-RAG Architecture and Self-Reflective Retrieval
- Agentic AI and AI Agent Workflows
- LangGraph and LangChain Applications
- Hybrid Search and Hybrid Information Retrieval
- FAISS Vector Database and Vector Similarity Search
- SQLite FTS5 and Full-Text Keyword Search
- Reciprocal Rank Fusion (RRF)
- Redis Semantic Cache and Semantic Caching
- Neo4j Dynamic Knowledge Graph
- Knowledge Graph Extraction and Entity Relationship Validation
- Large Language Models (LLMs) and Groq
- Sentence Transformers and Text Embeddings
- Context-Aware Document Question Answering
- Grounded Generation and Hallucination Validation
- Automated RAG Evaluation and Retrieval Evaluation
- Answer Relevance, Faithfulness and Context Relevance
- Precision@K, Recall@K, MRR and NDCG
- Python, Streamlit and Docker AI Application
- Anonymous Session Isolation and Session Management
- AI, Machine Learning, Deep Learning and Natural Language Processing (NLP)

**Core technology combination:** Python + Streamlit + LangGraph + LangChain + Groq + FAISS + SQLite FTS5 + Redis + Neo4j + Sentence Transformers.

----

# 👨‍💻 About the Author 🛠️

## Mahesh M S 💜✨

**AI | Machine Learning | Deep Learning | NLP | Generative AI | Agentic AI**

I am passionate about building practical AI applications, intelligent systems and end-to-end machine learning solutions.

RAGNEXUS AI represents my exploration of combining modern RAG architectures, agentic workflows, hybrid retrieval, knowledge graphs, semantic caching and automated evaluation into a unified application.

### Connect With Me

<p>
  <a href="https://mahesh-ms.bolt.host/">Portfolio</a> ·
  <a href="https://github.com/maheshmsgowda58">GitHub</a> ·
  <a href="https://www.linkedin.com/in/maheshmsgowda58/">LinkedIn</a>
</p>

---

<p align="center">
  <strong>⭐ If you find RAGNEXUS AI interesting, please consider giving this repository a Star!</strong>
</p>

<p align="center">
  It helps others discover the project and motivates future improvements.
</p>

<p align="center">
  <strong>Made with ❤️ using Python, Streamlit, LangGraph, Groq, FAISS, SQLite, Redis, Neo4j and uv.</strong>
</p>