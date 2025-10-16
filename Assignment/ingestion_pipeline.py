"""
LangChain-based Ingestion Pipeline for Contextual Personal Assistant
Implements card extraction, envelope classification, and context refinement
"""

import re
import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dateutil import parser as date_parser
from dateutil.relativedelta import relativedelta
import jellyfish
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from langchain_core.prompts import ChatPromptTemplate
from langchain.output_parsers import PydanticOutputParser
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from database_schema import (
    Card, Envelope, RawNote, UserContextProject, UserContextCompany,
    UserContextPerson, UserContextTheme, EntityLink, ModelRun
)
from prompts_templates import get_prompt_template


# Pydantic schemas for validation
class CardExtraction(BaseModel):
    card_type: str = Field(description="Task, Reminder, or Idea/Note")
    description: str = Field(description="Core card description")
    date: Optional[str] = Field(default=None, description="ISO date or null")
    assignee: Optional[str] = Field(default=None, description="Person/team name")
    context_keywords: List[str] = Field(description="List of keywords")
    envelope_suggestion: Optional[str] = Field(default=None)
    envelope_kind: str = Field(description="project, company, person, theme, other")
    confidence: float = Field(ge=0.0, le=1.0)


class EnvelopeMatch(BaseModel):
    action: str = Field(description="match or create")
    envelope_id: Optional[int] = Field(default=None)
    envelope_name: str
    envelope_kind: str
    confidence: float
    rationale: str


class ContextRefinement(BaseModel):
    add_projects: List[str] = Field(default_factory=list)
    add_companies: List[str] = Field(default_factory=list)
    add_people: List[str] = Field(default_factory=list)
    add_themes: List[str] = Field(default_factory=list)
    merge_suggestions: List[Dict] = Field(default_factory=list)
    update_confidence: List[Dict] = Field(default_factory=list)


class IngestionPipeline:
    """Main ingestion pipeline orchestrator"""

    def __init__(self, session, api_key: str, model_name: str = "deepseek-chat"):
        self.session = session
        self.llm = ChatOpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com",
            model=model_name,
            temperature=0.1
        )
        self.tfidf_vectorizer = TfidfVectorizer(max_features=100)
        self.envelope_similarity_threshold = 0.70  # Increased to be more selective for matches

    def process_note(self, note_text: str, source: str = 'cli') -> Dict:
        """Main pipeline entry point"""

        # Step 1: Create raw note record
        raw_note = RawNote(text=note_text, source=source, status='processing')
        self.session.add(raw_note)
        self.session.commit()

        try:
            # Step 2: Clean and preprocess
            cleaned_text = self._clean_text(note_text)

            # Step 3: Parse dates heuristically
            heuristic_date = self._parse_date_heuristic(cleaned_text)

            # Step 4: Extract card with LLM
            card_data = self._extract_card_llm(cleaned_text)

            # Use heuristic date if LLM failed to extract
            if not card_data.get('date') and heuristic_date:
                card_data['date'] = heuristic_date

            # Step 5: Classify envelope
            envelope = self._classify_envelope(card_data)

            # Step 6: Create and persist card
            card = Card(
                type=card_data['card_type'],
                description=card_data['description'],
                date=card_data.get('date'),
                assignee=card_data.get('assignee'),
                context_keywords=card_data['context_keywords'],
                envelope_id=envelope.id if envelope else None,
                raw_note_id=raw_note.id
            )
            self.session.add(card)
            self.session.commit()

            # Step 7: Refine context
            self._refine_context(card, envelope, card_data)

            # Update raw note status
            raw_note.status = 'processed'
            raw_note.processed_at = datetime.utcnow()
            self.session.commit()

            return {
                'card_id': card.id,
                'card': self._card_to_dict(card),
                'envelope': self._envelope_to_dict(envelope) if envelope else None,
                'status': 'success'
            }

        except Exception as e:
            raw_note.status = 'failed'
            self.session.commit()
            raise e

    def _clean_text(self, text: str) -> str:
        """Basic text cleanup"""
        text = text.strip()
        text = re.sub(r'\s+', ' ', text)  # Normalize whitespace
        return text

    def _parse_date_heuristic(self, text: str) -> Optional[str]:
        """Parse dates using heuristics before LLM"""
        now = datetime.now()

        # Relative date patterns
        relative_patterns = {
            r'\btomorrow\b': timedelta(days=1),
            r'\btoday\b': timedelta(days=0),
            r'\bnext week\b': timedelta(weeks=1),
            r'\bnext month\b': relativedelta(months=1),
            r'\bin (\d+) days?\b': lambda m: timedelta(days=int(m.group(1))),
            r'\bin (\d+) weeks?\b': lambda m: timedelta(weeks=int(m.group(1))),
        }

        text_lower = text.lower()
        for pattern, delta in relative_patterns.items():
            match = re.search(pattern, text_lower)
            if match:
                if callable(delta):
                    delta = delta(match)
                target_date = now + delta
                return target_date.strftime('%Y-%m-%d')

        # Day of week patterns (next Monday, etc.)
        days = ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday']
        for day_name in days:
            pattern = rf'\bnext {day_name}\b'
            if re.search(pattern, text_lower):
                target_day = days.index(day_name)
                days_ahead = target_day - now.weekday()
                if days_ahead <= 0:
                    days_ahead += 7
                target_date = now + timedelta(days=days_ahead)

                # Check for time
                time_match = re.search(r'(\d{1,2})(?::(\d{2}))?\s*(am|pm)?', text_lower)
                if time_match:
                    hour = int(time_match.group(1))
                    minute = int(time_match.group(2)) if time_match.group(2) else 0
                    period = time_match.group(3)

                    if period == 'pm' and hour < 12:
                        hour += 12
                    elif period == 'am' and hour == 12:
                        hour = 0

                    target_date = target_date.replace(hour=hour, minute=minute)
                    return target_date.strftime('%Y-%m-%dT%H:%M:%S')

                return target_date.strftime('%Y-%m-%d')

        # Try dateutil parser for explicit dates
        try:
            parsed_date = date_parser.parse(text, fuzzy=True, default=now)
            if parsed_date != now:  # Only if actually found a date
                return parsed_date.strftime('%Y-%m-%d')
        except:
            pass

        return None

    def _extract_card_llm(self, text: str) -> Dict:
        """Extract card data using LLM"""
        template, prompt_id = get_prompt_template(self.session, 'card_extraction')

        prompt = ChatPromptTemplate.from_template(template)
        parser = PydanticOutputParser(pydantic_object=CardExtraction)

        chain = prompt | self.llm | parser

        now_iso = datetime.now().isoformat()
        inputs = {'note_text': text, 'now_iso': now_iso}

        # Execute chain
        result = chain.invoke(inputs)

        # Convert Pydantic object to dict
        result_dict = result.dict() if hasattr(result, 'dict') else result.model_dump()

        # Log model run
        self._log_model_run(prompt_id, inputs, result_dict)

        return result_dict

    def _classify_envelope(self, card_data: Dict) -> Optional[Envelope]:
        """Classify card into envelope using heuristic + LLM fallback"""

        # Get all existing envelopes
        envelopes = self.session.query(Envelope).all()

        if not envelopes:
            # No envelopes exist, create suggested one
            if card_data.get('envelope_suggestion'):
                return self._create_envelope(
                    card_data['envelope_suggestion'],
                    card_data['envelope_kind']
                )
            return None

        # Heuristic similarity check
        best_match, best_score = self._compute_envelope_similarity(card_data, envelopes)

        if best_score >= self.envelope_similarity_threshold:
            return best_match

        # Fallback to LLM for envelope matching
        envelope_match = self._match_envelope_llm(card_data, envelopes)

        if envelope_match['action'] == 'match' and envelope_match['envelope_id']:
            return self.session.query(Envelope).get(envelope_match['envelope_id'])
        elif envelope_match['action'] == 'create':
            # Lowered threshold from 0.6 to 0.3 to be more permissive
            if envelope_match['confidence'] > 0.3:
                return self._create_envelope(
                    envelope_match['envelope_name'],
                    envelope_match['envelope_kind']
                )
            # If LLM is uncertain but card extraction suggested an envelope, use that
            elif card_data.get('envelope_suggestion') and card_data.get('confidence', 0) > 0.5:
                return self._create_envelope(
                    card_data['envelope_suggestion'],
                    card_data['envelope_kind']
                )

        return None

    def _compute_envelope_similarity(self, card_data: Dict, envelopes: List[Envelope]) -> Tuple[
        Optional[Envelope], float]:
        """Compute TF-IDF cosine similarity between card and envelopes"""
        if not envelopes:
            return None, 0.0

        # Build corpus
        card_text = f"{card_data['description']} {' '.join(card_data['context_keywords'])}"
        envelope_texts = [
            f"{env.name} {env.description or ''}" for env in envelopes
        ]

        corpus = [card_text] + envelope_texts

        try:
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(corpus)
            similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

            best_idx = similarities.argmax()
            best_score = similarities[best_idx]

            return envelopes[best_idx], float(best_score)
        except:
            return None, 0.0

    def _match_envelope_llm(self, card_data: Dict, envelopes: List[Envelope]) -> Dict:
        """Use LLM to match card to envelope"""
        template, prompt_id = get_prompt_template(self.session, 'envelope_matching')

        # Build envelope context
        envelope_context = "\n".join([
            f"- ID: {env.id}, Name: '{env.name}', Kind: {env.kind}, Description: {env.description or 'N/A'}"
            for env in envelopes[:20]  # Limit to top 20 to save tokens
        ])

        prompt = ChatPromptTemplate.from_template(template)
        parser = PydanticOutputParser(pydantic_object=EnvelopeMatch)

        chain = prompt | self.llm | parser

        inputs = {
            'envelopes_context': envelope_context,
            'card_type': card_data['card_type'],
            'card_description': card_data['description'],
            'card_keywords': ', '.join(card_data['context_keywords']),
            'card_date': card_data.get('date', 'None'),
            'card_assignee': card_data.get('assignee', 'None')
        }

        result = chain.invoke(inputs)

        # Convert Pydantic object to dict
        result_dict = result.dict() if hasattr(result, 'dict') else result.model_dump()

        self._log_model_run(prompt_id, inputs, result_dict)

        return result_dict

    def _create_envelope(self, name: str, kind: str) -> Envelope:
        """Create new envelope"""
        envelope = Envelope(name=name, kind=kind)
        self.session.add(envelope)
        self.session.commit()
        return envelope

    def _refine_context(self, card: Card, envelope: Optional[Envelope], card_data: Dict):
        """Update user context based on new card"""

        # Extract entities heuristically
        assignee = card_data.get('assignee')
        keywords = card_data['context_keywords']

        # Update person if assignee exists
        if assignee:
            self._upsert_context_entity(UserContextPerson, assignee)

        # Update envelope-based entities
        if envelope:
            if envelope.kind == 'project':
                self._upsert_context_entity(UserContextProject, envelope.name)
            elif envelope.kind == 'company':
                self._upsert_context_entity(UserContextCompany, envelope.name)
            elif envelope.kind == 'person':
                self._upsert_context_entity(UserContextPerson, envelope.name)
            elif envelope.kind == 'theme':
                self._upsert_context_entity(UserContextTheme, envelope.name)

        # Extract themes from keywords (simple heuristic: keywords appearing 3+ times)
        for keyword in keywords:
            theme_count = self.session.query(Card).filter(
                Card.context_keywords.contains([keyword])
            ).count()

            if theme_count >= 3:
                self._upsert_context_entity(UserContextTheme, keyword)

        # Optional: Run LLM-based context refinement for complex cases
        # Uncomment if you want deeper context analysis
        # self._refine_context_llm(card, envelope, card_data)

    def _upsert_context_entity(self, model_class, name: str):
        """Insert or update context entity"""
        entity = self.session.query(model_class).filter_by(name=name).first()

        if entity:
            entity.frequency += 1
            entity.last_seen_at = datetime.utcnow()
            # Update confidence based on frequency (capped at 1.0)
            entity.confidence = min(0.5 + (entity.frequency * 0.1), 1.0)
        else:
            entity = model_class(
                name=name,
                confidence=0.5,
                frequency=1,
                last_seen_at=datetime.utcnow()
            )
            self.session.add(entity)

        self.session.commit()

    def _refine_context_llm(self, card: Card, envelope: Optional[Envelope], card_data: Dict):
        """Use LLM for advanced context refinement"""
        template, prompt_id = get_prompt_template(self.session, 'context_refinement')

        # Get current context
        projects = self.session.query(UserContextProject).all()
        companies = self.session.query(UserContextCompany).all()
        people = self.session.query(UserContextPerson).all()
        themes = self.session.query(UserContextTheme).all()

        prompt = ChatPromptTemplate.from_template(template)
        parser = PydanticOutputParser(pydantic_object=ContextRefinement)

        chain = prompt | self.llm | parser

        inputs = {
            'projects_list': ', '.join([p.name for p in projects[:20]]),
            'companies_list': ', '.join([c.name for c in companies[:20]]),
            'people_list': ', '.join([p.name for p in people[:20]]),
            'themes_list': ', '.join([t.name for t in themes[:20]]),
            'card_type': card.type,
            'card_description': card.description,
            'card_keywords': ', '.join(card.context_keywords or []),
            'card_assignee': card.assignee or 'None',
            'envelope_name': envelope.name if envelope else 'None'
        }

        result = chain.invoke(inputs)
        self._log_model_run(prompt_id, inputs, result)

        # Apply refinements
        for project in result['add_projects']:
            self._upsert_context_entity(UserContextProject, project)
        for company in result['add_companies']:
            self._upsert_context_entity(UserContextCompany, company)
        for person in result['add_people']:
            self._upsert_context_entity(UserContextPerson, person)
        for theme in result['add_themes']:
            self._upsert_context_entity(UserContextTheme, theme)

    def _log_model_run(self, prompt_id: int, inputs: Dict, outputs: Dict):
        """Log LLM call to model_runs table"""
        model_run = ModelRun(
            prompt_id=prompt_id,
            inputs_json=inputs,
            outputs_json=outputs,
            tokens_input=self._estimate_tokens(str(inputs)),
            tokens_output=self._estimate_tokens(str(outputs)),
            cost_estimate=0.0  # Calculate based on DeepSeek pricing if needed
        )
        self.session.add(model_run)
        self.session.commit()

    def _estimate_tokens(self, text: str) -> int:
        """Rough token estimation"""
        return len(text.split()) * 1.3  # Approximate

    def _card_to_dict(self, card: Card) -> Dict:
        """Convert card to dictionary"""
        return {
            'id': card.id,
            'type': card.type,
            'description': card.description,
            'date': card.date,
            'assignee': card.assignee,
            'context_keywords': card.context_keywords,
            'envelope_id': card.envelope_id,
            'created_at': card.created_at.isoformat()
        }

    def _envelope_to_dict(self, envelope: Envelope) -> Dict:
        """Convert envelope to dictionary"""
        return {
            'id': envelope.id,
            'name': envelope.name,
            'kind': envelope.kind,
            'description': envelope.description,
            'created_at': envelope.created_at.isoformat()
        }


# Utility functions for entity resolution
def compute_jaro_winkler_similarity(str1: str, str2: str) -> float:
    """Compute Jaro-Winkler similarity between two strings"""
    return jellyfish.jaro_winkler_similarity(str1.lower(), str2.lower())


def find_similar_entities(session, model_class, name: str, threshold: float = 0.90) -> List:
    """Find similar entities in context tables using Jaro-Winkler"""
    entities = session.query(model_class).all()
    similar = []

    for entity in entities:
        similarity = compute_jaro_winkler_similarity(name, entity.name)
        if similarity >= threshold and name.lower() != entity.name.lower():
            similar.append((entity, similarity))

    return sorted(similar, key=lambda x: x[1], reverse=True)
