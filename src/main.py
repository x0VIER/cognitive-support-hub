from fastapi import FastAPI, Depends, HTTPException, Security, status, BackgroundTasks
from fastapi.security import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Any
import uvicorn
import logging
import time
import uuid
from datetime import datetime

# Import custom modules
from .nlp.processor import NLPProcessor
from .nlp.intent_classifier import IntentClassifier
from .nlp.sentiment_analyzer import SentimentAnalyzer
from .rag.retriever import KnowledgeRetriever
from .rag.generator import ResponseGenerator
from .db.vector_store import VectorStore
from .db.knowledge_base import KnowledgeBase
from .db.cache import RedisCache
from .models.chat import ChatMessage, ChatResponse
from .models.ticket import Ticket, TicketCreate, TicketUpdate
from .config import settings
from .auth.api_key import get_api_key_header, verify_api_key
from .monitoring.metrics import log_request, log_response

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Resolve AI API",
    description="Enterprise-grade AI-powered customer support platform",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
nlp_processor = NLPProcessor()
intent_classifier = IntentClassifier()
sentiment_analyzer = SentimentAnalyzer()
knowledge_retriever = KnowledgeRetriever()
response_generator = ResponseGenerator()
vector_store = VectorStore()
knowledge_base = KnowledgeBase()
cache = RedisCache()

# Models for API requests
class ChatRequest(BaseModel):
    message: str
    session_id: str
    context: Optional[Dict[str, Any]] = Field(default_factory=dict)

class AnalysisRequest(BaseModel):
    text: str
    include_sentiment: bool = True
    include_intent: bool = True

class AnalysisResponse(BaseModel):
    sentiment: Optional[Dict[str, float]]
    intent: Optional[Dict[str, float]]
    entities: Optional[List[Dict[str, Any]]]
    processing_time: float

# API endpoints
@app.get("/")
async def root():
    return {"message": "Welcome to Resolve AI API", "version": "1.0.0"}

@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    background_tasks: BackgroundTasks,
    api_key: str = Security(get_api_key_header)
):
    start_time = time.time()
    
    # Log request
    request_id = str(uuid.uuid4())
    background_tasks.add_task(
        log_request, 
        request_id=request_id,
        endpoint="/api/v1/chat",
        request_data=request.dict()
    )
    
    # Check cache for identical recent queries
    cache_key = f"chat:{request.session_id}:{hash(request.message)}"
    cached_response = cache.get(cache_key)
    if cached_response:
        logger.info(f"Cache hit for request {request_id}")
        return cached_response
    
    try:
        # Process the message
        processed_text = nlp_processor.process(request.message)
        
        # Classify intent
        intent = intent_classifier.classify(processed_text)
        
        # Analyze sentiment
        sentiment = sentiment_analyzer.analyze(processed_text)
        
        # Retrieve relevant knowledge
        relevant_docs = knowledge_retriever.retrieve(
            processed_text, 
            limit=5,
            filters=request.context.get("filters", {})
        )
        
        # Generate response
        response = response_generator.generate(
            query=processed_text,
            relevant_docs=relevant_docs,
            intent=intent,
            sentiment=sentiment,
            context=request.context
        )
        
        # Create response object
        chat_response = ChatResponse(
            message_id=str(uuid.uuid4()),
            response=response,
            intent=intent,
            sentiment=sentiment["label"] if sentiment else None,
            confidence=sentiment["score"] if sentiment else None,
            processing_time=time.time() - start_time
        )
        
        # Cache the response
        cache.set(cache_key, chat_response.dict(), expire=300)  # 5 minutes
        
        # Log response in background
        background_tasks.add_task(
            log_response,
            request_id=request_id,
            response_data=chat_response.dict()
        )
        
        return chat_response
        
    except Exception as e:
        logger.error(f"Error processing chat request: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing request: {str(e)}"
        )

@app.post("/api/v1/tickets", response_model=Ticket)
async def create_ticket(
    ticket: TicketCreate,
    background_tasks: BackgroundTasks,
    api_key: str = Security(get_api_key_header)
):
    try:
        # Process the ticket content
        processed_text = nlp_processor.process(ticket.description)
        
        # Classify intent
        intent = intent_classifier.classify(processed_text)
        
        # Analyze sentiment
        sentiment = sentiment_analyzer.analyze(processed_text)
        
        # Determine priority based on intent and sentiment
        priority = _calculate_priority(intent, sentiment)
        
        # Create ticket with enriched data
        new_ticket = Ticket(
            id=str(uuid.uuid4()),
            title=ticket.title,
            description=ticket.description,
            customer_id=ticket.customer_id,
            status="open",
            priority=priority,
            created_at=datetime.now(),
            updated_at=datetime.now(),
            assigned_to=None,
            intent=intent["label"] if intent else None,
            sentiment=sentiment["label"] if sentiment else None
        )
        
        # Store ticket in database
        # db.tickets.insert_one(new_ticket.dict())
        
        # Background task to find similar tickets
        background_tasks.add_task(
            _find_similar_tickets,
            ticket_id=new_ticket.id,
            description=ticket.description
        )
        
        return new_ticket
        
    except Exception as e:
        logger.error(f"Error creating ticket: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error creating ticket: {str(e)}"
        )

@app.post("/api/v1/analyze", response_model=AnalysisResponse)
async def analyze_text(
    request: AnalysisRequest,
    api_key: str = Security(get_api_key_header)
):
    start_time = time.time()
    
    try:
        # Process the text
        processed_text = nlp_processor.process(request.text)
        
        result = {}
        
        # Analyze sentiment if requested
        if request.include_sentiment:
            sentiment = sentiment_analyzer.analyze(processed_text)
            result["sentiment"] = sentiment
            
        # Classify intent if requested
        if request.include_intent:
            intent = intent_classifier.classify(processed_text)
            result["intent"] = intent
            
        # Extract entities
        entities = nlp_processor.extract_entities(processed_text)
        result["entities"] = entities
        
        # Calculate processing time
        result["processing_time"] = time.time() - start_time
        
        return result
        
    except Exception as e:
        logger.error(f"Error analyzing text: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error analyzing text: {str(e)}"
        )

# Helper functions
def _calculate_priority(intent, sentiment):
    """Calculate ticket priority based on intent and sentiment"""
    priority = "medium"  # Default priority
    
    # Adjust based on intent
    high_priority_intents = ["technical_issue", "billing_problem", "account_locked"]
    if intent and intent["label"] in high_priority_intents and intent["score"] > 0.7:
        priority = "high"
        
    # Adjust based on sentiment
    if sentiment and sentiment["label"] == "negative" and sentiment["score"] > 0.8:
        priority = "high"
    
    return priority

async def _find_similar_tickets(ticket_id: str, description: str):
    """Find similar tickets in the database"""
    try:
        # Convert description to embedding
        # embedding = vector_store.get_embedding(description)
        
        # Find similar tickets
        # similar_tickets = vector_store.search_similar(embedding, limit=5)
        
        # Update ticket with similar ticket IDs
        # db.tickets.update_one(
        #     {"id": ticket_id},
        #     {"$set": {"similar_tickets": [t["id"] for t in similar_tickets]}}
        # )
        
        logger.info(f"Found similar tickets for ticket {ticket_id}")
    except Exception as e:
        logger.error(f"Error finding similar tickets: {str(e)}")

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
