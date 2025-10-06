import spacy
import re
from typing import List, Dict, Any, Optional
import logging
from ..config import settings

logger = logging.getLogger(__name__)

class NLPProcessor:
    """
    Natural Language Processing module for text preprocessing and entity extraction.
    Uses spaCy for core NLP tasks.
    """
    
    def __init__(self):
        """Initialize the NLP processor with the specified language model."""
        try:
            self.nlp = spacy.load(settings.SPACY_MODEL)
            logger.info(f"Loaded spaCy model: {settings.SPACY_MODEL}")
        except Exception as e:
            logger.error(f"Failed to load spaCy model: {str(e)}")
            # Fallback to a smaller model if the main one fails
            try:
                self.nlp = spacy.load("en_core_web_sm")
                logger.info("Loaded fallback spaCy model: en_core_web_sm")
            except Exception as e:
                logger.critical(f"Failed to load fallback spaCy model: {str(e)}")
                raise RuntimeError("Could not initialize NLP processor")
    
    def process(self, text: str) -> spacy.tokens.Doc:
        """
        Process text through the NLP pipeline.
        
        Args:
            text: Input text to process
            
        Returns:
            Processed spaCy Doc object
        """
        if not text or not text.strip():
            logger.warning("Empty text provided to NLP processor")
            return self.nlp("")
        
        # Clean text
        cleaned_text = self._clean_text(text)
        
        # Process with spaCy
        doc = self.nlp(cleaned_text)
        
        return doc
    
    def _clean_text(self, text: str) -> str:
        """
        Clean and normalize text before processing.
        
        Args:
            text: Input text to clean
            
        Returns:
            Cleaned text
        """
        # Convert to lowercase if configured
        if settings.LOWERCASE_TEXT:
            text = text.lower()
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove special characters if configured
        if settings.REMOVE_SPECIAL_CHARS:
            text = re.sub(r'[^\w\s]', '', text)
        
        # Remove URLs
        text = re.sub(r'https?://\S+|www\.\S+', '[URL]', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '[EMAIL]', text)
        
        return text
    
    def extract_entities(self, doc) -> List[Dict[str, Any]]:
        """
        Extract named entities from processed text.
        
        Args:
            doc: Processed spaCy Doc object
            
        Returns:
            List of extracted entities with their types and positions
        """
        if isinstance(doc, str):
            doc = self.process(doc)
            
        entities = []
        for ent in doc.ents:
            entities.append({
                "text": ent.text,
                "label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char,
                "description": spacy.explain(ent.label_)
            })
        
        return entities
    
    def extract_keywords(self, doc, top_n: int = 5) -> List[Dict[str, Any]]:
        """
        Extract important keywords from text.
        
        Args:
            doc: Processed spaCy Doc object
            top_n: Number of top keywords to return
            
        Returns:
            List of keywords with their importance scores
        """
        if isinstance(doc, str):
            doc = self.process(doc)
            
        # Extract nouns, proper nouns, and adjectives as potential keywords
        keywords = []
        for token in doc:
            if token.pos_ in ["NOUN", "PROPN", "ADJ"] and not token.is_stop:
                keywords.append({
                    "text": token.text,
                    "lemma": token.lemma_,
                    "pos": token.pos_,
                    "score": token.prob  # Log probability of the word
                })
        
        # Sort by score and take top_n
        keywords.sort(key=lambda x: x["score"], reverse=True)
        return keywords[:top_n]
    
    def segment_text(self, text: str, max_length: int = 512) -> List[str]:
        """
        Segment long text into smaller chunks for processing.
        
        Args:
            text: Input text to segment
            max_length: Maximum length of each segment
            
        Returns:
            List of text segments
        """
        doc = self.nlp(text)
        segments = []
        current_segment = []
        current_length = 0
        
        for sent in doc.sents:
            # If adding this sentence would exceed max_length, store the current segment
            if current_length + len(sent) > max_length and current_segment:
                segments.append(" ".join([s.text for s in current_segment]))
                current_segment = []
                current_length = 0
            
            current_segment.append(sent)
            current_length += len(sent)
        
        # Add the last segment if it exists
        if current_segment:
            segments.append(" ".join([s.text for s in current_segment]))
        
        return segments
    
    def get_language(self, text: str) -> Optional[str]:
        """
        Detect the language of the text.
        
        Args:
            text: Input text
            
        Returns:
            ISO language code or None if detection failed
        """
        try:
            from langdetect import detect
            return detect(text)
        except Exception as e:
            logger.warning(f"Language detection failed: {str(e)}")
            return None
