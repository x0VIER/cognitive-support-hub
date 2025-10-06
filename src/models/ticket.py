from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Any
from datetime import datetime
import uuid
from enum import Enum

class TicketStatus(str, Enum):
    """Enum for ticket status values."""
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    WAITING = "waiting"
    RESOLVED = "resolved"
    CLOSED = "closed"

class TicketPriority(str, Enum):
    """Enum for ticket priority values."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"

class TicketCreate(BaseModel):
    """Model for creating a new support ticket."""
    
    title: str
    description: str
    customer_id: str
    priority: Optional[TicketPriority] = TicketPriority.MEDIUM
    category: Optional[str] = None
    attachments: Optional[List[str]] = None
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict)
    
    class Config:
        schema_extra = {
            "example": {
                "title": "Cannot access my account",
                "description": "I've been trying to log in for the past hour but keep getting an 'invalid credentials' error even though I'm sure my password is correct.",
                "customer_id": "cust_12345",
                "priority": "high",
                "category": "account_access",
                "attachments": ["screenshot1.png"],
                "metadata": {
                    "browser": "Chrome 98.0.4758.102",
                    "os": "Windows 10"
                }
            }
        }

class TicketUpdate(BaseModel):
    """Model for updating an existing ticket."""
    
    title: Optional[str] = None
    description: Optional[str] = None
    status: Optional[TicketStatus] = None
    priority: Optional[TicketPriority] = None
    category: Optional[str] = None
    assigned_to: Optional[str] = None
    resolution: Optional[str] = None
    
    class Config:
        schema_extra = {
            "example": {
                "status": "in_progress",
                "assigned_to": "agent_789",
                "priority": "high"
            }
        }

class Ticket(BaseModel):
    """Model for a complete support ticket."""
    
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str
    description: str
    customer_id: str
    status: TicketStatus = TicketStatus.OPEN
    priority: TicketPriority = TicketPriority.MEDIUM
    category: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    assigned_to: Optional[str] = None
    resolution: Optional[str] = None
    resolved_at: Optional[datetime] = None
    attachments: Optional[List[str]] = None
    tags: Optional[List[str]] = None
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict)
    
    # AI-generated fields
    intent: Optional[str] = None
    sentiment: Optional[str] = None
    similar_tickets: Optional[List[str]] = None
    
    class Config:
        schema_extra = {
            "example": {
                "id": "ticket_12345",
                "title": "Cannot access my account",
                "description": "I've been trying to log in for the past hour but keep getting an 'invalid credentials' error even though I'm sure my password is correct.",
                "customer_id": "cust_12345",
                "status": "open",
                "priority": "high",
                "category": "account_access",
                "created_at": "2023-04-01T10:30:00",
                "updated_at": "2023-04-01T10:30:00",
                "assigned_to": None,
                "resolution": None,
                "resolved_at": None,
                "attachments": ["screenshot1.png"],
                "tags": ["login", "account_access"],
                "metadata": {
                    "browser": "Chrome 98.0.4758.102",
                    "os": "Windows 10"
                },
                "intent": "account_issue",
                "sentiment": "frustrated",
                "similar_tickets": ["ticket_12300", "ticket_12200"]
            }
        }

class TicketComment(BaseModel):
    """Model for comments on a ticket."""
    
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    ticket_id: str
    author_id: str
    author_type: str  # "customer", "agent", "system"
    content: str
    created_at: datetime = Field(default_factory=datetime.now)
    attachments: Optional[List[str]] = None
    is_internal: bool = False  # Whether the comment is visible to customers
    
    class Config:
        schema_extra = {
            "example": {
                "id": "comment_6789",
                "ticket_id": "ticket_12345",
                "author_id": "agent_789",
                "author_type": "agent",
                "content": "I've reset your account. Please try logging in again with your email address as the username.",
                "created_at": "2023-04-01T11:15:00",
                "attachments": None,
                "is_internal": False
            }
        }

class TicketEvent(BaseModel):
    """Model for tracking ticket events and history."""
    
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    ticket_id: str
    event_type: str  # "created", "updated", "commented", "assigned", "resolved", etc.
    actor_id: Optional[str] = None
    actor_type: Optional[str] = None  # "customer", "agent", "system"
    timestamp: datetime = Field(default_factory=datetime.now)
    details: Dict[str, Any] = Field(default_factory=dict)
    
    class Config:
        schema_extra = {
            "example": {
                "id": "event_5678",
                "ticket_id": "ticket_12345",
                "event_type": "assigned",
                "actor_id": "supervisor_456",
                "actor_type": "agent",
                "timestamp": "2023-04-01T10:45:00",
                "details": {
                    "assigned_to": "agent_789",
                    "previous_assignee": None,
                    "reason": "Agent specializes in account issues"
                }
            }
        }
