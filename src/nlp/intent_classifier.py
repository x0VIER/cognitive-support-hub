import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np
from typing import Dict, List, Any, Union, Optional
import logging
import os
from ..config import settings

logger = logging.getLogger(__name__)

class IntentClassifier:
    """
    Intent classification module using transformer-based models.
    Identifies the purpose or intent behind customer messages.
    """
    
    def __init__(self):
        """Initialize the intent classifier with pre-trained model."""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = settings.INTENT_MODEL
        self.labels = self._load_intent_labels()
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            logger.info(f"Loaded intent classifier model: {self.model_name}")
        except Exception as e:
            logger.error(f"Failed to load intent classifier model: {str(e)}")
            # Fallback to rule-based classification if model loading fails
            self.tokenizer = None
            self.model = None
            logger.warning("Using fallback rule-based intent classification")
    
    def _load_intent_labels(self) -> List[str]:
        """Load intent labels from configuration."""
        return [
            "account_issue",
            "billing_question",
            "technical_support",
            "product_inquiry",
            "feature_request",
            "general_question",
            "complaint",
            "cancellation",
            "refund_request",
            "password_reset"
        ]
    
    def classify(self, text: Union[str, Any]) -> Dict[str, Any]:
        """
        Classify the intent of the given text.
        
        Args:
            text: Input text or spaCy Doc object
            
        Returns:
            Dictionary with intent label and confidence score
        """
        # Convert spaCy Doc to string if needed
        if hasattr(text, "text"):
            text = text.text
        elif not isinstance(text, str):
            text = str(text)
        
        # Use transformer model if available
        if self.model and self.tokenizer:
            return self._classify_with_transformer(text)
        else:
            # Fallback to rule-based classification
            return self._classify_with_rules(text)
    
    def _classify_with_transformer(self, text: str) -> Dict[str, Any]:
        """
        Classify intent using the transformer model.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with intent label and confidence score
        """
        try:
            # Tokenize and prepare input
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding="max_length"
            ).to(self.device)
            
            # Get model prediction
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probabilities = torch.nn.functional.softmax(logits, dim=1)
            
            # Convert to numpy for processing
            probs = probabilities.cpu().numpy()[0]
            
            # Get top prediction
            top_idx = np.argmax(probs)
            top_label = self.labels[top_idx]
            top_score = float(probs[top_idx])
            
            # Get top 3 predictions for additional context
            top_3_idx = np.argsort(probs)[-3:][::-1]
            top_3 = [
                {"label": self.labels[idx], "score": float(probs[idx])}
                for idx in top_3_idx
            ]
            
            return {
                "label": top_label,
                "score": top_score,
                "top_3": top_3
            }
            
        except Exception as e:
            logger.error(f"Error in transformer intent classification: {str(e)}")
            # Fall back to rule-based if transformer fails
            return self._classify_with_rules(text)
    
    def _classify_with_rules(self, text: str) -> Dict[str, Any]:
        """
        Classify intent using rule-based approach (fallback method).
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with intent label and confidence score
        """
        text = text.lower()
        
        # Define keyword patterns for each intent
        patterns = {
            "account_issue": ["account", "login", "sign in", "access", "profile"],
            "billing_question": ["bill", "charge", "payment", "invoice", "subscription"],
            "technical_support": ["error", "bug", "doesn't work", "broken", "issue", "problem"],
            "product_inquiry": ["how does", "feature", "can it", "does it", "available"],
            "feature_request": ["add", "would like", "should have", "missing", "need"],
            "general_question": ["question", "wondering", "curious", "how to", "what is"],
            "complaint": ["disappointed", "unhappy", "frustrated", "bad", "terrible"],
            "cancellation": ["cancel", "end subscription", "stop service", "terminate"],
            "refund_request": ["refund", "money back", "return", "reimburse"],
            "password_reset": ["password", "forgot", "reset", "can't login", "locked"]
        }
        
        # Count matches for each intent
        scores = {intent: 0 for intent in patterns}
        for intent, keywords in patterns.items():
            for keyword in keywords:
                if keyword in text:
                    scores[intent] += 1
        
        # Normalize scores
        max_possible = max(len(keywords) for keywords in patterns.values())
        normalized_scores = {
            intent: min(count / max_possible + 0.2, 1.0) 
            for intent, count in scores.items()
        }
        
        # Get top intent
        top_intent = max(normalized_scores, key=normalized_scores.get)
        top_score = normalized_scores[top_intent]
        
        # Get top 3 intents
        top_3 = sorted(
            [{"label": intent, "score": score} 
             for intent, score in normalized_scores.items()],
            key=lambda x: x["score"],
            reverse=True
        )[:3]
        
        return {
            "label": top_intent,
            "score": top_score,
            "top_3": top_3
        }
    
    def batch_classify(self, texts: List[str]) -> List[Dict[str, Any]]:
        """
        Classify intents for a batch of texts.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of intent classifications
        """
        results = []
        for text in texts:
            results.append(self.classify(text))
        return results
