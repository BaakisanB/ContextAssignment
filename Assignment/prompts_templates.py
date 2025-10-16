"""
Prompt Templates for Contextual Personal Assistant
All prompts are stored in DB and versioned
"""

CARD_EXTRACTION_PROMPT = """You are a precise note analysis assistant. Transform a single free-text note into structured data.

**Current DateTime**: {now_iso}

**Input Note**: {note_text}

**Task**: Extract the following information and return ONLY a valid JSON object (no markdown, no code blocks):

1. **card_type**: Must be exactly one of: "Task", "Reminder", "Idea/Note"
   - Task: Requires action (e.g., "Call someone", "Send email", "Complete report")
   - Reminder: Time-based alert (e.g., "Pick up milk", "Meeting at 3pm")
   - Idea/Note: General information/concept (e.g., "Logo should be blue", "Project idea")

2. **description**: 
   - For Task: Use imperative form ("Call Sarah about Q3 budget")
   - For Reminder: Keep neutral ("Pick up milk on way home")
   - For Idea/Note: Keep as stated ("New logo should be blue and green")
   - Max 200 characters, preserve key details

3. **date**: 
   - Extract any date/time mention
   - Convert relative dates ("tomorrow", "next Monday", "in 2 days") to absolute ISO format (YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS)
   - Use {now_iso} as reference point
   - Return null if no date mentioned

4. **assignee**: 
   - Extract person or team name if mentioned
   - Return null if not mentioned
   - Examples: "Sarah", "Marketing team", "John Smith"

5. **context_keywords**: 
   - Extract 3-8 most relevant keywords
   - Use lowercase, stemmed forms
   - Include: topics, actions, entities, themes
   - Example: ["budget", "q3", "finance", "sarah", "call"]

6. **envelope_suggestion**: 
   - Suggest a logical envelope name that groups related items
   - Examples: "Q3 Budget Project", "Personal Errands", "Design Ideas", "Marketing Initiative"
   - Return null if unclear

7. **envelope_kind**: Must be exactly one of: "project", "company", "person", "theme", "other"

8. **confidence**: Your confidence in envelope suggestion (0.0 to 1.0)

**Output Format** (strict JSON, no additional text):
{{
  "card_type": "Task|Reminder|Idea/Note",
  "description": "concise description here",
  "date": "YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS or null",
  "assignee": "name or null",
  "context_keywords": ["keyword1", "keyword2", ...],
  "envelope_suggestion": "Envelope Name or null",
  "envelope_kind": "project|company|person|theme|other",
  "confidence": 0.85
}}

CRITICAL: Return ONLY the JSON object. Do NOT include markdown code blocks, explanations, or any other text."""

ENVELOPE_MATCHING_PROMPT = """You are an envelope classification expert. Match a new card to the most relevant existing envelope OR suggest creating a new one.

**Existing Envelopes**:
{envelopes_context}

**New Card**:
- Type: {card_type}
- Description: {card_description}
- Keywords: {card_keywords}
- Date: {card_date}
- Assignee: {card_assignee}

**Task**: Determine the best envelope for this card.

**Rules**:
1. If there's a strong semantic match with an existing envelope (>70% related), choose action="match"
2. Consider: topic overlap, keyword similarity, assignee overlap, temporal proximity
3. If no good match exists OR the card represents a clearly different topic/project, choose action="create"
4. **Confidence score meaning**:
   - For action="match": How confident are you this envelope is correct? (0.7-1.0 = strong match, 0.5-0.7 = weak match)
   - For action="create": How confident are you this needs a NEW envelope? (>0.5 = should create new)

**Output Format** (strict JSON only, no markdown):
{{
  "action": "match|create",
  "envelope_id": 123 (if action=match) or null,
  "envelope_name": "Existing Name" (if match) or "New Envelope Name" (if create),
  "envelope_kind": "project|company|person|theme|other",
  "confidence": 0.85,
  "rationale": "Brief 1-sentence explanation"
}}

CRITICAL: Return ONLY the JSON object."""

CONTEXT_REFINEMENT_PROMPT = """You are a context management expert. Analyze a new card and existing user context to suggest updates.

**Current Context**:
- Projects: {projects_list}
- Companies: {companies_list}
- People: {people_list}
- Themes: {themes_list}

**New Card**:
- Type: {card_type}
- Description: {card_description}
- Keywords: {card_keywords}
- Assignee: {card_assignee}
- Envelope: {envelope_name}

**Task**: Identify entities to add/update in user context.

**Rules**:
1. Extract any new projects, companies, people, or themes mentioned
2. Suggest merging similar entities (e.g., "Sarah" and "Sarah Johnson")
3. Increase confidence for entities mentioned multiple times
4. Classify themes from recurring keyword patterns

**Output Format** (strict JSON only):
{{
  "add_projects": ["project name", ...],
  "add_companies": ["company name", ...],
  "add_people": ["person name", ...],
  "add_themes": ["theme name", ...],
  "merge_suggestions": [
    {{"entity_type": "person", "merge_from": "Sarah", "merge_to": "Sarah Johnson", "confidence": 0.9}}
  ],
  "update_confidence": [
    {{"entity_type": "project", "entity_name": "Q3 Budget", "new_confidence": 0.95}}
  ]
}}

CRITICAL: Return ONLY the JSON object."""

# Prompt registry for database seeding
PROMPT_REGISTRY = [
    {
        'name': 'card_extraction',
        'purpose': 'Extract structured card data from raw note text with entity recognition',
        'template': CARD_EXTRACTION_PROMPT,
        'variables_json': ['note_text', 'now_iso'],
        'version': '1.0.0',
        'is_active': True
    },
    {
        'name': 'envelope_matching',
        'purpose': 'Match card to existing envelope or suggest creating new one',
        'template': ENVELOPE_MATCHING_PROMPT,
        'variables_json': ['envelopes_context', 'card_type', 'card_description',
                           'card_keywords', 'card_date', 'card_assignee'],
        'version': '1.0.0',
        'is_active': True
    },
    {
        'name': 'context_refinement',
        'purpose': 'Update user context based on new card information',
        'template': CONTEXT_REFINEMENT_PROMPT,
        'variables_json': ['projects_list', 'companies_list', 'people_list',
                           'themes_list', 'card_type', 'card_description',
                           'card_keywords', 'card_assignee', 'envelope_name'],
        'version': '1.0.0',
        'is_active': True
    }
]


def seed_prompts(session):
    """Seed prompt templates into database"""
    from database_schema import Prompt
    import json

    for prompt_data in PROMPT_REGISTRY:
        existing = session.query(Prompt).filter_by(name=prompt_data['name']).first()
        if not existing:
            prompt = Prompt(
                name=prompt_data['name'],
                purpose=prompt_data['purpose'],
                template=prompt_data['template'],
                variables_json=json.dumps(prompt_data['variables_json']),
                version=prompt_data['version'],
                is_active=prompt_data['is_active']
            )
            session.add(prompt)

    session.commit()
    print(f"Seeded {len(PROMPT_REGISTRY)} prompts into database")


def get_prompt_template(session, name: str) -> str:
    """Retrieve active prompt template from database"""
    from database_schema import Prompt

    prompt = session.query(Prompt).filter_by(name=name, is_active=True).first()
    if not prompt:
        raise ValueError(f"Prompt '{name}' not found or inactive")

    return prompt.template, prompt.id