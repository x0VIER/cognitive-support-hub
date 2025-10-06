from typing import List, Dict, Any, Optional
import logging
from langchain.llms import OpenAI
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain.chat_models import ChatOpenAI
from ..config import settings

logger = logging.getLogger(__name__)

class ResponseGenerator:
    """
    Generation component for the RAG system.
    Generates responses based on retrieved documents and query context.
    """
    
    def __init__(self):
        """Initialize the response generator with language model."""
        self.model_name = settings.LLM_MODEL
        self.temperature = settings.LLM_TEMPERATURE
        
        try:
            # Initialize language model
            self.chat_model = ChatOpenAI(
                model_name=self.model_name,
                temperature=self.temperature,
                openai_api_key=settings.OPENAI_API_KEY
            )
            
            # Create prompt templates
            self._create_prompt_templates()
            
            logger.info(f"Initialized response generator with model: {self.model_name}")
        except Exception as e:
            logger.error(f"Failed to initialize response generator: {str(e)}")
            self.chat_model = None
            logger.warning("Using fallback response generation")
    
    def _create_prompt_templates(self):
        """Create prompt templates for different scenarios."""
        # Standard RAG prompt
        self.standard_prompt = PromptTemplate(
            input_variables=["query", "context", "tone"],
            template="""
            You are a helpful customer support assistant. Answer the question based on the context provided.
            If you don't know the answer, just say that you don't know, don't try to make up an answer.
            
            Context:
            {context}
            
            Question: {query}
            
            Please respond in a {tone} tone.
            """
        )
        
        # Prompt for technical issues
        self.technical_prompt = PromptTemplate(
            input_variables=["query", "context", "product_info"],
            template="""
            You are a technical support specialist. Answer the question based on the context provided.
            Provide step-by-step instructions when applicable.
            
            Product Information:
            {product_info}
            
            Context:
            {context}
            
            Technical Issue: {query}
            
            Please provide a clear solution with steps the user can follow.
            """
        )
        
        # Prompt for billing questions
        self.billing_prompt = PromptTemplate(
            input_variables=["query", "context", "account_info"],
            template="""
            You are a billing support specialist. Answer the question based on the context provided.
            Be precise about billing policies and procedures.
            
            Account Information:
            {account_info}
            
            Context:
            {context}
            
            Billing Question: {query}
            
            Please provide accurate information about billing policies and procedures.
            """
        )
    
    def generate(
        self,
        query: str,
        relevant_docs: List[Dict[str, Any]],
        intent: Optional[Dict[str, Any]] = None,
        sentiment: Optional[Dict[str, Any]] = None,
        context: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Generate a response based on the query and retrieved documents.
        
        Args:
            query: User query
            relevant_docs: Retrieved relevant documents
            intent: Classified intent
            sentiment: Sentiment analysis results
            context: Additional context information
            
        Returns:
            Generated response text
        """
        if not query or not query.strip():
            logger.warning("Empty query provided to generator")
            return "I'm sorry, I couldn't understand your question. Could you please rephrase it?"
        
        try:
            if self.chat_model:
                return self._generate_with_llm(query, relevant_docs, intent, sentiment, context)
            else:
                return self._fallback_generation(query, relevant_docs, intent)
        except Exception as e:
            logger.error(f"Error during response generation: {str(e)}")
            return self._fallback_generation(query, relevant_docs, intent)
    
    def _generate_with_llm(
        self,
        query: str,
        relevant_docs: List[Dict[str, Any]],
        intent: Optional[Dict[str, Any]] = None,
        sentiment: Optional[Dict[str, Any]] = None,
        context: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Generate response using the language model.
        
        Args:
            query: User query
            relevant_docs: Retrieved relevant documents
            intent: Classified intent
            sentiment: Sentiment analysis results
            context: Additional context information
            
        Returns:
            Generated response text
        """
        # Prepare context from relevant documents
        context_text = "\n\n".join([doc["content"] for doc in relevant_docs])
        
        # Determine appropriate prompt based on intent
        prompt_template = self.standard_prompt
        prompt_inputs = {
            "query": query,
            "context": context_text,
            "tone": "professional"
        }
        
        # Adjust tone based on sentiment
        if sentiment and "label" in sentiment:
            if sentiment["label"] == "negative" and sentiment.get("score", 0) > 0.7:
                prompt_inputs["tone"] = "empathetic and helpful"
        
        # Use specialized prompts based on intent
        if intent and "label" in intent:
            if intent["label"] == "technical_support":
                prompt_template = self.technical_prompt
                prompt_inputs = {
                    "query": query,
                    "context": context_text,
                    "product_info": context.get("product_info", "No product information available.")
                }
            elif intent["label"] == "billing_question":
                prompt_template = self.billing_prompt
                prompt_inputs = {
                    "query": query,
                    "context": context_text,
                    "account_info": context.get("account_info", "No account information available.")
                }
        
        # Create and run the chain
        chain = LLMChain(llm=self.chat_model, prompt=prompt_template)
        response = chain.run(**prompt_inputs)
        
        return response.strip()
    
    def _fallback_generation(
        self,
        query: str,
        relevant_docs: List[Dict[str, Any]],
        intent: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Fallback response generation when LLM is unavailable.
        
        Args:
            query: User query
            relevant_docs: Retrieved relevant documents
            intent: Classified intent
            
        Returns:
            Generated response text
        """
        logger.warning("Using fallback response generation")
        
        # If we have relevant documents, use the first one
        if relevant_docs:
            return f"Based on our information: {relevant_docs[0]['content']}"
        
        # Generic responses based on intent
        intent_responses = {
            "account_issue": "I understand you're having an account issue. Please contact our support team at support@example.com for assistance.",
            "billing_question": "For billing questions, please check your latest invoice or contact our billing department at billing@example.com.",
            "technical_support": "For technical issues, please try restarting the application. If the problem persists, contact technical support.",
            "product_inquiry": "Thank you for your interest in our product. You can find detailed information on our website or contact sales@example.com.",
            "general_question": "Thank you for your question. Our support team will be happy to assist you at support@example.com."
        }
        
        # Return response based on intent if available
        if intent and "label" in intent and intent["label"] in intent_responses:
            return intent_responses[intent["label"]]
        
        # Default response
        return "I'm here to help. Could you provide more details about your question so I can assist you better?"
