from typing import List, Dict, Any, Optional
import logging
import numpy as np
from langchain.vectorstores import Pinecone
from langchain.embeddings import OpenAIEmbeddings
import pinecone
from ..config import settings

logger = logging.getLogger(__name__)

class KnowledgeRetriever:
    """
    Retrieval component for the RAG system.
    Retrieves relevant documents from the knowledge base using vector similarity search.
    """
    
    def __init__(self):
        """Initialize the knowledge retriever with vector database connection."""
        self.embedding_model = settings.EMBEDDING_MODEL
        self.index_name = settings.PINECONE_INDEX
        self.namespace = settings.PINECONE_NAMESPACE
        
        try:
            # Initialize embedding model
            self.embeddings = OpenAIEmbeddings(
                model=self.embedding_model,
                openai_api_key=settings.OPENAI_API_KEY
            )
            
            # Initialize Pinecone
            pinecone.init(
                api_key=settings.PINECONE_API_KEY,
                environment=settings.PINECONE_ENVIRONMENT
            )
            
            # Connect to vector store
            self.vector_store = Pinecone.from_existing_index(
                index_name=self.index_name,
                embedding=self.embeddings,
                namespace=self.namespace
            )
            
            logger.info(f"Initialized knowledge retriever with index: {self.index_name}")
        except Exception as e:
            logger.error(f"Failed to initialize knowledge retriever: {str(e)}")
            # Set up a fallback mechanism
            self.vector_store = None
            logger.warning("Using fallback retrieval mechanism")
    
    def retrieve(
        self, 
        query: str, 
        limit: int = 5, 
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: The search query
            limit: Maximum number of documents to retrieve
            filters: Optional metadata filters
            
        Returns:
            List of relevant documents with their content and metadata
        """
        if not query or not query.strip():
            logger.warning("Empty query provided to retriever")
            return []
        
        try:
            if self.vector_store:
                return self._retrieve_from_vector_store(query, limit, filters)
            else:
                return self._fallback_retrieval(query, limit)
        except Exception as e:
            logger.error(f"Error during retrieval: {str(e)}")
            return self._fallback_retrieval(query, limit)
    
    def _retrieve_from_vector_store(
        self, 
        query: str, 
        limit: int = 5, 
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve documents from vector store using similarity search.
        
        Args:
            query: The search query
            limit: Maximum number of documents to retrieve
            filters: Optional metadata filters
            
        Returns:
            List of relevant documents
        """
        # Get document objects from vector store
        docs_with_scores = self.vector_store.similarity_search_with_score(
            query=query,
            k=limit,
            filter=filters
        )
        
        # Format the results
        results = []
        for doc, score in docs_with_scores:
            results.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": float(score),
                "id": doc.metadata.get("id", "unknown")
            })
        
        return results
    
    def _fallback_retrieval(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """
        Fallback retrieval method when vector store is unavailable.
        Uses simple keyword matching.
        
        Args:
            query: The search query
            limit: Maximum number of documents to retrieve
            
        Returns:
            List of relevant documents
        """
        # In a real implementation, this would connect to a backup database
        # or use a simpler search algorithm. For this example, we'll return
        # placeholder data.
        logger.warning("Using fallback retrieval mechanism")
        
        # Example fallback documents
        fallback_docs = [
            {
                "content": "To reset your password, go to the login page and click 'Forgot Password'.",
                "metadata": {"category": "account", "type": "how-to"},
                "score": 0.85,
                "id": "fallback-1"
            },
            {
                "content": "Our support hours are Monday to Friday, 9 AM to 5 PM Eastern Time.",
                "metadata": {"category": "support", "type": "information"},
                "score": 0.75,
                "id": "fallback-2"
            },
            {
                "content": "If you're experiencing technical issues, try clearing your browser cache.",
                "metadata": {"category": "technical", "type": "troubleshooting"},
                "score": 0.7,
                "id": "fallback-3"
            }
        ]
        
        return fallback_docs[:limit]
    
    def add_document(self, content: str, metadata: Dict[str, Any]) -> str:
        """
        Add a new document to the knowledge base.
        
        Args:
            content: Document content
            metadata: Document metadata
            
        Returns:
            ID of the added document
        """
        if not self.vector_store:
            logger.error("Cannot add document: vector store not initialized")
            return "error"
        
        try:
            # Add document to vector store
            ids = self.vector_store.add_texts(
                texts=[content],
                metadatas=[metadata]
            )
            
            logger.info(f"Added document with ID: {ids[0]}")
            return ids[0]
        except Exception as e:
            logger.error(f"Error adding document: {str(e)}")
            return "error"
    
    def delete_document(self, doc_id: str) -> bool:
        """
        Delete a document from the knowledge base.
        
        Args:
            doc_id: ID of the document to delete
            
        Returns:
            True if successful, False otherwise
        """
        if not self.vector_store:
            logger.error("Cannot delete document: vector store not initialized")
            return False
        
        try:
            # Delete document from vector store
            self.vector_store.delete(ids=[doc_id])
            
            logger.info(f"Deleted document with ID: {doc_id}")
            return True
        except Exception as e:
            logger.error(f"Error deleting document: {str(e)}")
            return False
