# Design Document: Agriculture Chatbot RAG System

## Overview

The Agriculture Chatbot RAG System is an intelligent backend application built with FastAPI that helps farmers access accurate information about citrus diseases and government agricultural schemes through natural language queries. The system employs an Agentic RAG (Retrieval Augmented Generation) architecture using LangChain/LangGraph for orchestration, enabling dynamic intent detection, intelligent query routing, and context-aware response generation.

The system processes two PDF knowledge bases (Citrus Plant Pests and Diseases, Government Schemes), creates vector embeddings for semantic search, and uses Google's Gemini LLM to understand farmer intent and generate helpful responses. The architecture supports three query types: Disease Intent (routes to citrus knowledge base), Scheme Intent (routes to government schemes knowledge base), and Hybrid Intent (routes to both knowledge bases).

## Architecture

### High-Level Architecture

```mermaid
graph TB
    Client[Client Application] -->|POST /query| API[FastAPI Backend]
    API --> Agent[LangGraph Agent Orchestrator]
    Agent --> Classifier[Intent Classifier]
    Classifier -->|Disease Intent| Router[Query Router]
    Classifier -->|Scheme Intent| Router
    Classifier -->|Hybrid Intent| Router
    Router -->|Route to Disease KB| DiseaseRetriever[Disease Retriever Chain]
    Router -->|Route to Scheme KB| SchemeRetriever[Scheme Retriever Chain]
    Router -->|Route to Both| BothRetriever[Hybrid Retriever]
    DiseaseRetriever --> DiseaseVS[(Disease Vector Store)]
    SchemeRetriever --> SchemeVS[(Scheme Vector Store)]
    BothRetriever --> DiseaseVS
    BothRetriever --> SchemeVS
    DiseaseRetriever --> Generator[Response Generator]
    SchemeRetriever --> Generator
    BothRetriever --> Generator
    Generator -->|LLM with Context| Gemini[Gemini LLM]
    Gemini --> Response[JSON Response]
    Response --> API
    API --> Client
```

### Component Architecture

The system consists of six major components:

1. **Document Processing Pipeline**: Loads PDFs, chunks text, generates embeddings, and populates vector stores
2. **Intent Classification Agent**: Analyzes queries using LLM to determine intent category
3. **Query Routing System**: Routes queries to appropriate knowledge bases based on intent
4. **Retrieval Chains**: Performs semantic search and retrieves relevant context from vector stores
5. **Response Generation**: Synthesizes retrieved context into farmer-friendly answers using Gemini
6. **FastAPI Backend**: Exposes REST API endpoints and handles request/response lifecycle

## Components and Interfaces

### 1. Document Processing Pipeline

**Purpose**: Transform PDF documents into searchable vector embeddings

**Source Documents**:
- `CitrusPlantPestsAndDiseases.pdf` - Located in repository root
- `GovernmentSchemes.pdf` - Located in repository root

**Components**:
- **PDF Loader**: Uses LangChain's `PyPDFLoader` to extract text from the two PDF files in the repository
- **Text Chunker**: Implements `RecursiveCharacterTextSplitter` with the following configuration:
  - Chunk size: 512 tokens (optimal for agricultural documents based on research)
  - Chunk overlap: 100 tokens (20% overlap to preserve context across boundaries)
  - Separators: Prioritize paragraph breaks, then sentences, then words
- **Embedding Generator**: Uses Google's `text-embedding-004` model via `GoogleGenerativeAIEmbeddings`
  - Dimension: 768
  - Context window: 2048 tokens
- **Vector Store Manager**: Uses FAISS for local vector storage with two separate indexes

**Interface**:
```python
class DocumentProcessor:
    def __init__(self, embedding_model: GoogleGenerativeAIEmbeddings):
        self.embedding_model = embedding_model
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=512,
            chunk_overlap=100,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        # PDF paths in repository
        self.disease_pdf_path = "CitrusPlantPestsAndDiseases.pdf"
        self.scheme_pdf_path = "GovernmentSchemes.pdf"
    
    def process_pdf(self, pdf_path: str, collection_name: str) -> FAISS:
        """Load PDF, chunk text, generate embeddings, create vector store"""
        pass
    
    def create_vector_stores(self) -> tuple[FAISS, FAISS]:
        """
        Create both disease and scheme vector stores from repository PDFs.
        Returns: (disease_vector_store, scheme_vector_store)
        """
        pass
```

**Rationale**: 
- 512-token chunks balance context preservation with retrieval precision
- 100-token overlap prevents information loss at chunk boundaries
- FAISS chosen for simplicity, local deployment, and fast similarity search
- Recursive splitting respects document structure (paragraphs, sentences)

### 2. Intent Classification Agent

**Purpose**: Analyze farmer queries to determine intent category using LLM reasoning

**Implementation**: LangChain agent with structured output

**Components**:
- **LLM**: Google Gemini 1.5 Flash (fast, cost-effective for classification)
- **Prompt Template**: Few-shot examples for intent classification
- **Output Parser**: Structured output with intent category and confidence

**Interface**:
```python
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

class IntentClassification(BaseModel):
    intent: Literal["disease", "scheme", "hybrid"]
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str

class IntentClassifier:
    def __init__(self, llm: ChatGoogleGenerativeAI):
        self.llm = llm
        self.prompt = self._create_prompt()
    
    def classify(self, query: str) -> IntentClassification:
        """Classify query intent using LLM reasoning"""
        pass
    
    def _create_prompt(self) -> ChatPromptTemplate:
        """Create few-shot prompt with examples"""
        pass
```

**Classification Logic**:
- **Disease Intent**: Query mentions symptoms, pests, diseases, treatments, plant health
- **Scheme Intent**: Query mentions subsidies, schemes, financial assistance, eligibility, government programs
- **Hybrid Intent**: Query combines disease/pest topics with scheme/financial topics

**Prompt Strategy**: Few-shot learning with 3-5 examples per category to guide LLM classification

### 3. Query Routing System (LangGraph)

**Purpose**: Orchestrate workflow and route queries to appropriate retrievers based on intent

**Implementation**: LangGraph state machine with conditional edges

**State Definition**:
```python
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END

class AgentState(TypedDict):
    query: str
    intent: Literal["disease", "scheme", "hybrid"]
    disease_context: list[str]
    scheme_context: list[str]
    final_answer: str
```

**Graph Structure**:
```mermaid
graph LR
    Start([Start]) --> Classify[Classify Intent]
    Classify -->|disease| DiseaseRetrieve[Retrieve from Disease KB]
    Classify -->|scheme| SchemeRetrieve[Retrieve from Scheme KB]
    Classify -->|hybrid| HybridRetrieve[Retrieve from Both KBs]
    DiseaseRetrieve --> Generate[Generate Response]
    SchemeRetrieve --> Generate
    HybridRetrieve --> Generate
    Generate --> End([End])
```

**Interface**:
```python
from langgraph.graph import StateGraph

class QueryRouter:
    def __init__(
        self,
        intent_classifier: IntentClassifier,
        disease_retriever: VectorStoreRetriever,
        scheme_retriever: VectorStoreRetriever,
        response_generator: ResponseGenerator
    ):
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build LangGraph workflow"""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("classify", self._classify_node)
        workflow.add_node("retrieve_disease", self._retrieve_disease_node)
        workflow.add_node("retrieve_scheme", self._retrieve_scheme_node)
        workflow.add_node("retrieve_hybrid", self._retrieve_hybrid_node)
        workflow.add_node("generate", self._generate_node)
        
        # Add conditional edges
        workflow.add_conditional_edges(
            "classify",
            self._route_query,
            {
                "disease": "retrieve_disease",
                "scheme": "retrieve_scheme",
                "hybrid": "retrieve_hybrid"
            }
        )
        
        # Add edges to generation
        workflow.add_edge("retrieve_disease", "generate")
        workflow.add_edge("retrieve_scheme", "generate")
        workflow.add_edge("retrieve_hybrid", "generate")
        workflow.add_edge("generate", END)
        
        workflow.set_entry_point("classify")
        return workflow.compile()
    
    def route_query(self, query: str) -> dict:
        """Execute routing workflow"""
        pass
```

**Rationale**: LangGraph provides clear workflow visualization, stateful execution, and conditional routing logic

### 4. Retrieval Chains

**Purpose**: Perform semantic search and retrieve relevant context from vector stores

**Components**:
- **Vector Store Retriever**: FAISS similarity search with configurable k
- **Re-ranker** (optional): Cross-encoder for relevance scoring
- **Context Assembler**: Combines retrieved chunks with metadata

**Interface**:
```python
from langchain.vectorstores import FAISS
from langchain.schema import Document

class VectorStoreRetriever:
    def __init__(self, vector_store: FAISS, k: int = 4):
        self.vector_store = vector_store
        self.k = k
    
    def retrieve(self, query: str) -> list[Document]:
        """Retrieve top-k relevant documents"""
        docs = self.vector_store.similarity_search(query, k=self.k)
        return docs
    
    def retrieve_with_scores(self, query: str) -> list[tuple[Document, float]]:
        """Retrieve documents with similarity scores"""
        docs_with_scores = self.vector_store.similarity_search_with_score(
            query, k=self.k
        )
        return docs_with_scores
```

**Retrieval Strategy**:
- Retrieve top 4 chunks per knowledge base (k=4)
- Use cosine similarity for ranking
- Filter results with similarity threshold > 0.7
- For hybrid queries, retrieve from both stores and merge results

### 5. Response Generation

**Purpose**: Synthesize retrieved context into farmer-friendly answers using Gemini

**Components**:
- **LLM**: Google Gemini 1.5 Pro (better reasoning for complex synthesis)
- **Prompt Template**: Structured prompt with context, query, and formatting instructions
- **Output Formatter**: Ensures consistent JSON response structure

**Interface**:
```python
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate

class ResponseGenerator:
    def __init__(self, llm: ChatGoogleGenerativeAI):
        self.llm = llm
        self.prompt = self._create_prompt()
    
    def generate(
        self,
        query: str,
        intent: str,
        disease_context: list[str] = None,
        scheme_context: list[str] = None
    ) -> str:
        """Generate farmer-friendly response from context"""
        pass
    
    def _create_prompt(self) -> ChatPromptTemplate:
        """Create response generation prompt"""
        template = """You are an agricultural expert helping farmers.
        
        Query: {query}
        Intent: {intent}
        
        Context from Citrus Disease Knowledge Base:
        {disease_context}
        
        Context from Government Schemes Knowledge Base:
        {scheme_context}
        
        Provide a clear, actionable answer in simple language.
        Structure your response with:
        1. Direct answer to the question
        2. Specific recommendations or steps
        3. Important warnings or considerations
        
        Use numbered lists for steps. Avoid jargon.
        """
        return ChatPromptTemplate.from_template(template)
```

**Response Strategy**:
- Use clear, simple language avoiding technical jargon
- Structure responses with numbered steps or bullet points
- Include specific, actionable recommendations
- For hybrid queries, clearly separate disease management and scheme information
- Cite sources when possible (document name, page number)

### 6. FastAPI Backend

**Purpose**: Expose REST API endpoints and handle HTTP request/response lifecycle

**Endpoints**:

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(
    title="Agriculture Chatbot API",
    description="Intelligent chatbot for citrus disease and government scheme information",
    version="1.0.0"
)

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    success: bool
    intent: str
    answer: str

@app.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest) -> QueryResponse:
    """
    Process farmer query and return intelligent response.
    
    - **question**: Natural language query from farmer
    
    Returns:
    - **success**: Whether query was processed successfully
    - **intent**: Detected intent (disease/scheme/hybrid)
    - **answer**: Generated response with recommendations
    """
    pass

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}
```

**Error Handling**:
- 400 Bad Request: Invalid input (empty query, malformed JSON)
- 500 Internal Server Error: LLM API failures, vector store errors
- Graceful degradation: Return partial results if one knowledge base fails

## Data Models

### Vector Store Schema

**Disease Knowledge Base**:
```python
{
    "id": "disease_chunk_001",
    "text": "Citrus Canker is a bacterial disease...",
    "embedding": [0.123, -0.456, ...],  # 768-dimensional vector
    "metadata": {
        "source": "CitrusPlantPestsAndDiseases.pdf",
        "page": 15,
        "chunk_index": 23,
        "collection": "disease"
    }
}
```

**Scheme Knowledge Base**:
```python
{
    "id": "scheme_chunk_042",
    "text": "Pradhan Mantri Krishi Sinchai Yojana provides...",
    "embedding": [0.789, -0.234, ...],  # 768-dimensional vector
    "metadata": {
        "source": "GovernmentSchemes.pdf",
        "page": 8,
        "chunk_index": 15,
        "collection": "scheme"
    }
}
```

### API Request/Response Models

**Query Request**:
```python
{
    "question": "What government schemes can help me manage Citrus Greening disease?"
}
```

**Query Response**:
```python
{
    "success": true,
    "intent": "hybrid",
    "answer": "For managing Citrus Greening (HLB), here's integrated support available:\n\nDISEASE MANAGEMENT:\n1. Remove and destroy infected trees immediately\n2. Control Asian citrus psyllid using systemic insecticides\n3. Use certified disease-free planting material\n\nGOVERNMENT SUPPORT:\n1. National Horticulture Mission - assistance for replanting\n2. RKVY - state schemes for HLB management\n3. PMFBY - crop insurance for yield loss"
}
```

### LangGraph State Model

```python
class AgentState(TypedDict):
    query: str                      # Original farmer query
    intent: Literal["disease", "scheme", "hybrid"]  # Classified intent
    disease_context: list[str]      # Retrieved disease chunks
    scheme_context: list[str]       # Retrieved scheme chunks
    final_answer: str               # Generated response
```

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*


### Property 1: Chunk Size Bounds
*For any* extracted document text, all generated chunks should have token counts between 500 and 1000 tokens inclusive, with overlap between consecutive chunks.
**Validates: Requirements 1.2**

### Property 2: Embedding Generation Completeness
*For any* set of document chunks, every chunk should have a corresponding embedding vector generated.
**Validates: Requirements 1.3**

### Property 3: Metadata Preservation
*For any* stored embedding in the vector store, the metadata should include source document name, page number, and chunk index fields.
**Validates: Requirements 1.5**

### Property 4: Intent Classification Validity
*For any* farmer query submitted to the Intent_Classifier, the returned intent should be exactly one of: "disease", "scheme", or "hybrid".
**Validates: Requirements 2.1, 2.2**

### Property 5: Disease Intent Classification
*For any* query containing disease-related keywords (symptoms, pests, treatments, plant health), the Intent_Classifier should categorize it as "disease" intent.
**Validates: Requirements 2.3**

### Property 6: Scheme Intent Classification
*For any* query containing scheme-related keywords (subsidies, schemes, financial assistance, eligibility), the Intent_Classifier should categorize it as "scheme" intent.
**Validates: Requirements 2.4**

### Property 7: Hybrid Intent Classification
*For any* query containing both disease-related and scheme-related keywords, the Intent_Classifier should categorize it as "hybrid" intent.
**Validates: Requirements 2.5**

### Property 8: Spelling Mistake Robustness
*For any* query with intentional spelling mistakes in agricultural terms, the Intent_Classifier should still correctly identify the intent category.
**Validates: Requirements 2.6**

### Property 9: Disease Intent Routing
*For any* query classified as "disease" intent, the Query_Router should route it to only the Citrus Pests & Diseases Vector_Store.
**Validates: Requirements 3.1**

### Property 10: Scheme Intent Routing
*For any* query classified as "scheme" intent, the Query_Router should route it to only the Government Schemes Vector_Store.
**Validates: Requirements 3.2**

### Property 11: Hybrid Intent Routing
*For any* query classified as "hybrid" intent, the Query_Router should route it to both the Disease Vector_Store and the Scheme Vector_Store.
**Validates: Requirements 3.3**

### Property 12: Retrieval Result Count
*For any* query routed to a Vector_Store, the system should retrieve between 3 and 5 chunks based on similarity scores.
**Validates: Requirements 4.2**

### Property 13: Context Assembly
*For any* set of retrieved chunks, the system should assemble them into a single coherent context string.
**Validates: Requirements 4.3**

### Property 14: Metadata Preservation in Retrieval
*For any* retrieved chunk, the result should include source metadata (document name, page number).
**Validates: Requirements 4.4**

### Property 15: Response Generation from Context
*For any* retrieved context (non-empty), the system should generate a response using the LLM.
**Validates: Requirements 5.1**

### Property 16: Source Citation in Responses
*For any* generated response, the answer should include citations referencing the source documents.
**Validates: Requirements 5.4**

### Property 17: Structured Response Format
*For any* generated response, the answer should contain numbered steps or bullet points for clarity.
**Validates: Requirements 5.5**

### Property 18: API Request Acceptance
*For any* valid JSON request with a "question" field, the /query endpoint should accept and process it.
**Validates: Requirements 6.2**

### Property 19: Response Field Completeness
*For any* processed query, the JSON response should contain "success", "intent", and "answer" fields.
**Validates: Requirements 6.3**

### Property 20: Successful Query Status Code
*For any* successfully processed query, the API should return HTTP 200 status code.
**Validates: Requirements 6.4**

### Property 21: Error Status Codes
*For any* invalid request (malformed JSON, missing fields), the API should return HTTP 400 status code; for any server error, the API should return HTTP 500 status code.
**Validates: Requirements 6.5**

### Property 22: Multi-Topic Information Synthesis
*For any* query mentioning multiple diseases or schemes, the generated response should include information about all mentioned topics.
**Validates: Requirements 8.5**

### Property 23: Environment Variable Validation
*For any* required environment variable that is missing at startup, the system should detect it and fail with an error.
**Validates: Requirements 9.5**

### Property 24: Missing Environment Variable Error Messages
*For any* missing required environment variable, the system should provide a clear error message indicating which variable is missing.
**Validates: Requirements 9.6**

### Property 25: Response Success Field
*For any* query response, the JSON should contain a "success" boolean field.
**Validates: Requirements 10.1**

### Property 26: Response Intent Field
*For any* query response, the JSON should contain an "intent" string field with value "disease", "scheme", or "hybrid".
**Validates: Requirements 10.2**

### Property 27: Response Answer Field
*For any* query response, the JSON should contain an "answer" string field with the generated text.
**Validates: Requirements 10.3**

### Property 28: Failed Query Response Format
*For any* query that fails processing, the response should have "success": false and include an error message.
**Validates: Requirements 10.4**

### Property 29: Valid JSON Response Format
*For any* API response, the returned data should be valid, parseable JSON.
**Validates: Requirements 10.5**

### Property 30: Consistent Field Naming
*For any* API response, all field names should follow consistent naming convention (lowercase with underscores).
**Validates: Requirements 10.6**

### Property 31: Sentence Boundary Preservation
*For any* chunked document, chunks should not split sentences in the middle (should respect sentence boundaries).
**Validates: Requirements 11.3, 11.4**

### Property 32: Consistent Embedding Model Usage
*For any* document indexing and query embedding operation, the same embedding model should be used throughout the system.
**Validates: Requirements 12.2**

### Property 33: Embedding Error Handling
*For any* embedding generation error, the system should handle it gracefully and return a clear error message.
**Validates: Requirements 12.5**

## Error Handling

### Error Categories

**1. Input Validation Errors (HTTP 400)**
- Empty query string
- Malformed JSON request
- Missing required fields
- Query exceeds maximum length (10,000 characters)

**Error Response Format**:
```python
{
    "success": false,
    "error": "Invalid request: question field is required",
    "error_type": "validation_error"
}
```

**2. LLM API Errors (HTTP 500)**
- Gemini API key invalid or expired
- API rate limit exceeded
- API timeout (> 30 seconds)
- Model unavailable

**Error Response Format**:
```python
{
    "success": false,
    "error": "LLM service unavailable. Please try again later.",
    "error_type": "llm_error"
}
```

**3. Vector Store Errors (HTTP 500)**
- Vector store not initialized
- Embedding generation failure
- Similarity search timeout
- No results found (similarity < threshold)

**Error Response Format**:
```python
{
    "success": false,
    "error": "Unable to retrieve relevant information. Please rephrase your query.",
    "error_type": "retrieval_error"
}
```

**4. Environment Configuration Errors (Startup)**
- Missing required environment variables
- Invalid API keys
- Vector store files not found

**Error Behavior**: System fails fast at startup with clear error message to stderr

### Error Handling Strategy

**Graceful Degradation**:
- If one vector store fails in hybrid query, return results from the working store
- If re-ranking fails, use raw similarity scores
- If source citation extraction fails, return response without citations

**Retry Logic**:
- LLM API calls: 3 retries with exponential backoff (1s, 2s, 4s)
- Embedding generation: 2 retries with 1s delay
- Vector store queries: No retries (fail fast)

**Logging**:
- Log all errors with full stack traces to application logs
- Log query processing time for performance monitoring
- Log intent classification decisions for debugging
- Do not log sensitive information (API keys, full query content in production)

## Testing Strategy

### Dual Testing Approach

The system will employ both unit testing and property-based testing to ensure comprehensive coverage:

**Unit Tests**: Verify specific examples, edge cases, and error conditions
- Test specific PDF parsing with known documents
- Test API endpoints with example requests
- Test error handling with invalid inputs
- Test integration between components

**Property-Based Tests**: Verify universal properties across all inputs
- Test chunking strategy with random text of various lengths
- Test intent classification with generated queries
- Test routing logic with all intent types
- Test response format consistency across random queries

Both testing approaches are complementary and necessary for comprehensive coverage. Unit tests catch concrete bugs in specific scenarios, while property tests verify general correctness across the input space.

### Property-Based Testing Configuration

**Framework**: Hypothesis (Python property-based testing library)

**Configuration**:
- Minimum 100 iterations per property test (due to randomization)
- Each property test references its design document property
- Tag format: `# Feature: agriculture-chatbot-rag, Property {number}: {property_text}`

**Example Property Test Structure**:
```python
from hypothesis import given, strategies as st
import pytest

@given(st.text(min_size=10, max_size=5000))
def test_property_4_intent_classification_validity(query):
    """
    Feature: agriculture-chatbot-rag, Property 4: Intent Classification Validity
    For any farmer query, the returned intent should be exactly one of: 
    "disease", "scheme", or "hybrid"
    """
    classifier = IntentClassifier(llm)
    result = classifier.classify(query)
    assert result.intent in ["disease", "scheme", "hybrid"]
```

### Test Coverage Requirements

**Component Tests**:
1. Document Processing Pipeline
   - PDF parsing with sample documents
   - Chunking with various text lengths
   - Embedding generation with sample chunks
   - Vector store creation and indexing

2. Intent Classification
   - Disease intent queries (10+ examples)
   - Scheme intent queries (10+ examples)
   - Hybrid intent queries (10+ examples)
   - Queries with spelling mistakes
   - Ambiguous queries

3. Query Routing
   - Disease intent routing
   - Scheme intent routing
   - Hybrid intent routing
   - Routing with all intent types

4. Retrieval System
   - Similarity search with known queries
   - Top-k retrieval validation
   - Metadata preservation
   - Empty result handling

5. Response Generation
   - Response format validation
   - Source citation presence
   - Structured formatting (numbered lists)
   - Multi-topic synthesis

6. FastAPI Backend
   - Endpoint availability
   - Request validation
   - Response format
   - Error handling (400, 500 codes)
   - Swagger documentation

### Integration Tests

**End-to-End Workflow Tests**:
1. Disease query flow: Query → Classification → Routing → Retrieval → Generation → Response
2. Scheme query flow: Query → Classification → Routing → Retrieval → Generation → Response
3. Hybrid query flow: Query → Classification → Routing → Both Retrievals → Generation → Response

**Error Scenario Tests**:
1. Invalid API key handling
2. Missing environment variables
3. Malformed requests
4. Empty vector stores
5. LLM API failures

### Performance Testing

**Benchmarks**:
- Query processing time: < 5 seconds for 95th percentile
- Intent classification: < 500ms
- Vector similarity search: < 200ms per store
- Response generation: < 3 seconds

**Load Testing**:
- Concurrent requests: Support 10 concurrent queries
- Rate limiting: 100 requests per minute per client

### Test Data

**Synthetic Test Data**:
- Generate queries with Hypothesis strategies
- Create mock PDF documents for testing
- Generate embeddings for test chunks

**Real Test Data**:
- Use provided PDF documents for integration tests
- Curate 50+ example queries covering all intent types
- Include edge cases (spelling errors, ambiguous queries, multi-topic queries)

## Deployment Considerations

### Environment Setup

**Source Documents**:
The application uses two PDF documents located in the repository root:
- `CitrusPlantPestsAndDiseases.pdf` - Comprehensive citrus disease guide
- `GovernmentSchemes.pdf` - Government agricultural schemes and benefits

These documents are processed during application startup to create vector stores.

**Required Environment Variables**:
```bash
# LLM Provider
GEMINI_API_KEY=your_gemini_api_key

# Vector Database (FAISS - local files)
VECTOR_STORE_PATH=./vector_stores

# Application
ENVIRONMENT=production
LOG_LEVEL=INFO
MAX_QUERY_LENGTH=10000
RETRIEVAL_TOP_K=4
SIMILARITY_THRESHOLD=0.7

# Optional: LangChain Tracing
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langchain_key
LANGCHAIN_PROJECT=agriculture-chatbot
```

### Deployment Architecture

**Recommended Platform**: Render (FastAPI-optimized)

**Deployment Steps**:
1. Build vector stores from PDFs during deployment (one-time setup)
2. Store vector store files in persistent storage
3. Load vector stores into memory on application startup
4. Expose FastAPI application on port 8002
5. Enable health check endpoint for monitoring

**Resource Requirements**:
- Memory: 2GB minimum (for vector stores and LLM)
- CPU: 2 cores minimum
- Storage: 500MB (for vector stores and application)

### Monitoring and Observability

**Metrics to Track**:
- Request count by intent type
- Average response time
- Error rate by error type
- LLM API usage and costs
- Vector store query performance

**Logging Strategy**:
- Structured JSON logs
- Log levels: DEBUG (development), INFO (production)
- Log rotation: Daily, keep 7 days
- Sensitive data: Redact API keys, truncate long queries

**Health Checks**:
- `/health` endpoint: Check API availability
- Vector store connectivity check
- LLM API connectivity check

### Scalability Considerations

**Current Architecture Limitations**:
- FAISS vector stores are in-memory (limited by RAM)
- Single-instance deployment (no horizontal scaling)
- Synchronous request processing

**Future Improvements**:
- Migrate to cloud vector database (Pinecone, Qdrant) for scalability
- Implement async request processing with background workers
- Add caching layer for frequent queries (Redis)
- Implement request queuing for load management
- Add CDN for static documentation

### Security Considerations

**API Security**:
- Rate limiting: 100 requests/minute per IP
- Input validation: Sanitize all user inputs
- CORS: Configure allowed origins
- HTTPS: Enforce TLS in production

**Data Security**:
- API keys: Store in environment variables, never in code
- Logs: Redact sensitive information
- Vector stores: No PII in embeddings

**Dependency Security**:
- Regular dependency updates
- Vulnerability scanning with `pip-audit`
- Pin dependency versions in requirements.txt

## Technology Stack Summary

**Core Framework**:
- FastAPI 0.104+ (async web framework)
- Python 3.11+ (language runtime)

**LLM and Orchestration**:
- LangChain 0.1+ (LLM orchestration)
- LangGraph 0.0.20+ (agent workflow)
- langchain-google-genai 1.0+ (Gemini integration)
- Google Gemini 1.5 Flash (intent classification)
- Google Gemini 1.5 Pro (response generation)

**Vector Database**:
- FAISS (Facebook AI Similarity Search)
- langchain-community (FAISS integration)

**Embeddings**:
- Google text-embedding-004 (768 dimensions)

**Document Processing**:
- PyPDF2 or pypdf (PDF parsing)
- tiktoken (token counting)

**Testing**:
- pytest (test framework)
- Hypothesis (property-based testing)
- pytest-asyncio (async test support)

**Development Tools**:
- uvicorn (ASGI server)
- python-dotenv (environment management)
- pydantic (data validation)

## Implementation Notes

### Chunking Strategy Rationale

Based on research, 512-token chunks with 100-token overlap (20%) provides optimal balance:
- Large enough to preserve context and meaning
- Small enough for precise retrieval
- Overlap prevents information loss at boundaries
- Suitable for agricultural documents with structured information

### Vector Store Choice: FAISS

FAISS selected for:
- **Simplicity**: Easy local deployment without external dependencies
- **Performance**: Fast similarity search with optimized algorithms
- **Cost**: Free and open-source
- **Integration**: Excellent LangChain support

Trade-offs:
- In-memory storage (limited by RAM)
- No built-in persistence (must save/load manually)
- Single-instance only (no distributed search)

For production scale, consider migrating to Pinecone or Qdrant.

### LLM Model Selection

**Gemini 1.5 Flash** for intent classification:
- Fast inference (< 500ms)
- Cost-effective for high-volume classification
- Sufficient reasoning for intent detection

**Gemini 1.5 Pro** for response generation:
- Better reasoning for complex synthesis
- Higher quality responses
- Better at following formatting instructions

### LangGraph Workflow Benefits

LangGraph provides:
- **Visual workflow**: Clear graph representation of agent logic
- **State management**: Explicit state passing between nodes
- **Conditional routing**: Dynamic decision-making based on intent
- **Debugging**: LangSmith integration for tracing
- **Maintainability**: Easier to modify and extend workflows

## Future Enhancements

### Phase 2 Features

1. **Multi-turn Conversations**
   - Maintain conversation history
   - Context-aware follow-up questions
   - Session management

2. **Query Refinement**
   - Ask clarifying questions for ambiguous queries
   - Suggest related queries
   - Query expansion for better retrieval

3. **Advanced Retrieval**
   - Hybrid search (keyword + semantic)
   - Re-ranking with cross-encoders
   - Query decomposition for complex questions

4. **Multilingual Support**
   - Support regional Indian languages
   - Translate queries and responses
   - Language-specific embeddings

5. **Feedback Loop**
   - Collect user feedback on responses
   - Use feedback to improve retrieval
   - Fine-tune classification model

### Scalability Improvements

1. **Cloud Vector Database**
   - Migrate to Pinecone or Qdrant
   - Enable horizontal scaling
   - Reduce memory requirements

2. **Caching Layer**
   - Cache frequent queries with Redis
   - Cache embeddings for common queries
   - Reduce LLM API costs

3. **Async Processing**
   - Background job queue for long-running queries
   - Webhook callbacks for results
   - Streaming responses

4. **Monitoring and Analytics**
   - Query analytics dashboard
   - User behavior tracking
   - A/B testing for improvements
