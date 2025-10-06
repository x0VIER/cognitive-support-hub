from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Any
from datetime import datetime
import uuid

class ChatMessage(BaseModel):
    """Model for chat messages sent by users."""
    
    message_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str
    user_id: Optional[str] = None
    content: str
    timestamp: datetime = Field(default_factory=datetime.now)
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict)
    
    class Config:
        schema_extra = {
            "example": {
                "message_id": "550e8400-e29b-41d4-a716-446655440000",
                "session_id": "session_123456",
                "user_id": "user_789",
                "content": "How do I reset my password?",
                "timestamp": "2023-04-01T12:00:00",
                "metadata": {
                    "source": "web",
                    "browser": "Chrome",
                    "device": "desktop"
                }
            }
        }

class ChatResponse(BaseModel):
    """Model for responses from the AI assistant."""
    
    message_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    response: str
    intent: Optional[Dict[str, Any]] = None
    sentiment: Optional[str] = None
    confidence: Optional[float] = None
    processing_time: float
    suggested_actions: Optional[List[Dict[str, Any]]] = None
    references: Optional[List[Dict[str, Any]]] = None
    timestamp: datetime = Field(default_factory=datetime.now)
    
    class Config:
        schema_extra = {
            "example": {
                "message_id": "550e8400-e29b-41d4-a716-446655440001",
                "response": "To reset your password, click on the 'Forgot Password' link on the login page and follow the instructions sent to your email.",
                "intent": {
                    "label": "password_reset",
                    "score": 0.92,
                    "top_3": [
                        {"label": "password_reset", "score": 0.92},
                        {"label": "account_issue", "score": 0.05},
                        {"label": "general_question", "score": 0.02}
                    ]
                },
                "sentiment": "neutral",
                "confidence": 0.85,
                "processing_time": 0.234,
                "suggested_actions": [
                    {
                        "type": "link",
                        "text": "Go to Password Reset Page",
                        "url": "https://example.com/reset-password"
                    }
                ],
                "references": [
                    {
                        "id": "kb-123",
                        "title": "Password Reset Guide",
                        "url": "https://example.com/help/password-reset"
                    }
                ],
                "timestamp": "2023-04-01T12:00:01"
            }
        }

class ChatSession(BaseModel):
    """Model for chat sessions."""
    
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: Optional[str] = None
    start_time: datetime = Field(default_factory=datetime.now)
    last_activity: datetime = Field(default_factory=datetime.now)
    messages: List[str] = Field(default_factory=list)  # List of message IDs
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict)
    
    class Config:
        schema_extra = {
            "example": {
                "session_id": "session_123456",
                "user_id": "user_789",
                "start_time": "2023-04-01T12:00:00",
                "last_activity": "2023-04-01T12:05:30",
                "messages": [
                    "550e8400-e29b-41d4-a716-446655440000",
                    "550e8400-e29b-41d4-a716-446655440001"
                ],
                "metadata": {
                    "source": "web",
                    "browser": "Chrome",
                    "device": "desktop",
                    "user_name": "John Doe"
                }
            }
        }

class ChatFeedback(BaseModel):
    """Model for user feedback on chat responses."""
    
    feedback_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    message_id: str  # ID of the message being rated
    session_id: str
    user_id: Optional[str] = None
    rating: int = Field(..., ge=1, le=5)  # 1-5 star rating
    comment: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.now)
    
    class Config:
        schema_extra = {
            "example": {
                "feedback_id": "550e8400-e29b-41d4-a716-446655440002",
                "message_id": "550e8400-e29b-41d4-a716-446655440001",
                "session_id": "session_123456",
                "user_id": "user_789",
                "rating": 5,
                "comment": "This was very helpful, thank you!",
                "timestamp": "2023-04-01T12:01:30"
            }
        }
