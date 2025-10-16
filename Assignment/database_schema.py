"""
Database Schema and ORM Models for Contextual Personal Assistant
SQLAlchemy models with SQLite DDL generation
"""

from datetime import datetime
from sqlalchemy import (
    create_engine, Column, Integer, String, Text, Float,
    DateTime, ForeignKey, Index, JSON, Boolean
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship, sessionmaker
from typing import Optional

Base = declarative_base()


class RawNote(Base):
    __tablename__ = 'raw_notes'

    id = Column(Integer, primary_key=True)
    text = Column(Text, nullable=False)
    source = Column(String(50), default='cli')  # cli, api, web, etc.
    received_at = Column(DateTime, default=datetime.utcnow)
    processed_at = Column(DateTime, nullable=True)
    status = Column(String(20), default='pending')  # pending, processed, failed

    # Relationship
    cards = relationship('Card', back_populates='raw_note')


class Envelope(Base):
    __tablename__ = 'envelopes'

    id = Column(Integer, primary_key=True)
    name = Column(String(200), unique=True, nullable=False, index=True)
    kind = Column(String(50), nullable=False)  # project, company, person, theme, other
    description = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    cards = relationship('Card', back_populates='envelope')
    entity_links = relationship('EntityLink', back_populates='envelope')


class Card(Base):
    __tablename__ = 'cards'

    id = Column(Integer, primary_key=True)
    type = Column(String(50), nullable=False, index=True)  # Task, Reminder, Idea/Note
    description = Column(Text, nullable=False, index=True)
    date = Column(String(50), nullable=True)  # ISO format or null
    assignee = Column(String(200), nullable=True)
    context_keywords = Column(JSON, nullable=True)  # List of keywords
    envelope_id = Column(Integer, ForeignKey('envelopes.id'), nullable=True, index=True)
    raw_note_id = Column(Integer, ForeignKey('raw_notes.id'), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    envelope = relationship('Envelope', back_populates='cards')
    raw_note = relationship('RawNote', back_populates='cards')


class UserContextProject(Base):
    __tablename__ = 'user_context_projects'

    id = Column(Integer, primary_key=True)
    name = Column(String(200), unique=True, nullable=False, index=True)
    confidence = Column(Float, default=0.5)  # 0.0 - 1.0
    last_seen_at = Column(DateTime, default=datetime.utcnow)
    frequency = Column(Integer, default=1)  # Count of mentions
    created_at = Column(DateTime, default=datetime.utcnow)


class UserContextCompany(Base):
    __tablename__ = 'user_context_companies'

    id = Column(Integer, primary_key=True)
    name = Column(String(200), unique=True, nullable=False, index=True)
    confidence = Column(Float, default=0.5)
    last_seen_at = Column(DateTime, default=datetime.utcnow)
    frequency = Column(Integer, default=1)
    created_at = Column(DateTime, default=datetime.utcnow)


class UserContextPerson(Base):
    __tablename__ = 'user_context_people'

    id = Column(Integer, primary_key=True)
    name = Column(String(200), unique=True, nullable=False, index=True)
    confidence = Column(Float, default=0.5)
    last_seen_at = Column(DateTime, default=datetime.utcnow)
    frequency = Column(Integer, default=1)
    created_at = Column(DateTime, default=datetime.utcnow)


class UserContextTheme(Base):
    __tablename__ = 'user_context_themes'

    id = Column(Integer, primary_key=True)
    name = Column(String(200), unique=True, nullable=False, index=True)
    confidence = Column(Float, default=0.5)
    last_seen_at = Column(DateTime, default=datetime.utcnow)
    frequency = Column(Integer, default=1)
    created_at = Column(DateTime, default=datetime.utcnow)


class EntityLink(Base):
    __tablename__ = 'entity_links'

    id = Column(Integer, primary_key=True)
    entity_type = Column(String(50), nullable=False)  # project, company, person, theme
    entity_id = Column(Integer, nullable=False)
    envelope_id = Column(Integer, ForeignKey('envelopes.id'), nullable=False)
    strength = Column(Float, default=0.5)  # 0.0 - 1.0 link strength
    last_seen_at = Column(DateTime, default=datetime.utcnow)

    # Relationship
    envelope = relationship('Envelope', back_populates='entity_links')

    # Composite index for efficient lookups
    __table_args__ = (
        Index('idx_entity_link', 'entity_type', 'entity_id', 'envelope_id'),
    )


class Prompt(Base):
    __tablename__ = 'prompts'

    id = Column(Integer, primary_key=True)
    name = Column(String(100), unique=True, nullable=False, index=True)
    purpose = Column(Text, nullable=False)
    template = Column(Text, nullable=False)
    variables_json = Column(JSON, nullable=True)  # Expected variables
    version = Column(String(20), default='1.0.0')
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    is_active = Column(Boolean, default=True)

    # Relationship
    model_runs = relationship('ModelRun', back_populates='prompt')


class ModelRun(Base):
    __tablename__ = 'model_runs'

    id = Column(Integer, primary_key=True)
    prompt_id = Column(Integer, ForeignKey('prompts.id'), nullable=False)
    inputs_json = Column(JSON, nullable=False)
    outputs_json = Column(JSON, nullable=True)
    tokens_input = Column(Integer, nullable=True)
    tokens_output = Column(Integer, nullable=True)
    cost_estimate = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationship
    prompt = relationship('Prompt', back_populates='model_runs')


# Database initialization utilities
def init_db(db_url: str = 'sqlite:///contextual_assistant.db'):
    """Initialize database and create all tables"""
    engine = create_engine(db_url, echo=False)
    Base.metadata.create_all(engine)
    return engine


def get_session(engine):
    """Create a new database session"""
    Session = sessionmaker(bind=engine)
    return Session()


# Generate SQLite DDL for reference
def generate_ddl():
    """Generate SQLite DDL statements"""
    from sqlalchemy.schema import CreateTable

    engine = create_engine('sqlite://', echo=False)

    ddl_statements = []
    for table in Base.metadata.sorted_tables:
        ddl_statements.append(str(CreateTable(table).compile(engine)))

    return '\n\n'.join(ddl_statements)


if __name__ == '__main__':
    # Print DDL
    print("=== SQLite DDL Schema ===\n")
    print(generate_ddl())

    # Initialize database
    print("\n\n=== Initializing Database ===")
    engine = init_db()
    print(f"Database created successfully at: contextual_assistant.db")