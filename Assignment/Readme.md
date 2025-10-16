# Contextual Personal Assistant

A sophisticated system that transforms unstructured user notes into structured, actionable knowledge using LangChain and DeepSeek LLM.

## System Architecture

### Overview
```
Raw Note → Ingestion Pipeline → Structured Card → Envelope Classification → Context Update
```

### Core Components

1. **Ingestion & Organization Agent**
   - Cleans and preprocesses raw text
   - Heuristic date parsing (regex + dateutil) before LLM
   - LLM-based card type classification (Task/Reminder/Idea)
   - Entity extraction (description, date, assignee, keywords)
   - Envelope classification using TF-IDF similarity (threshold: 0.62) with LLM fallback
   - Automatic envelope creation when needed

2. **Context Management**
   - Dynamic tracking of projects, companies, people, and themes
   - Confidence scoring based on frequency (0.0-1.0)
   - Entity resolution using Jaro-Winkler similarity (threshold: 0.90)
   - Automatic context refinement after each ingestion

3. **Thinking Agent** (Design Only)
   - **Architecture**: Scheduled hourly job
   - **Data Sources**: All Cards, Envelopes, User Context
   - **Analysis Logic**:
     - Scan completed tasks in each envelope → suggest next steps
     - Cluster unrelated cards by keyword similarity → recommend new envelopes
     - Detect deadline conflicts (same date + same assignee)
     - Identify dormant projects (no activity >7 days)
     - Analyze high-frequency themes → focus recommendations
   - **Output**: Generate "Suggestion" cards with priority scores
   - **Implementation**: Could use LangChain's scheduled agents with ReAct pattern

## Database Design

### Schema
- **cards**: Structured note units (id, type, description, date, assignee, keywords, envelope_id)
- **envelopes**: Organization units (id, name, kind, description)
- **user_context_projects**: Project tracking with confidence scores
- **user_context_companies**: Company tracking
- **user_context_people**: Person tracking
- **user_context_themes**: Theme extraction from keywords
- **entity_links**: Links between context entities and envelopes
- **raw_notes**: Original note text with processing status
- **prompts**: Versioned prompt templates
- **model_runs**: LLM call logging for cost tracking

### Key Design Decisions

**Why SQLite?**
- Local-first architecture (no network dependency)
- Zero configuration
- ACID compliance for data integrity
- Sufficient for single-user workload
- Easy backup (single file)

**Why LangChain?**
- Native support for prompt chaining and composition
- Built-in JSON output parsing with Pydantic validation
- Easy integration with multiple LLM providers
- Tool/agent abstraction for future extensibility
- Active community and extensive documentation

**Why DeepSeek API?**
- Cost-effective for high-volume operations
- Strong JSON output compliance
- Good performance on structured extraction tasks
- Competitive with GPT-3.5/4 for classification

## Installation

### Prerequisites
- Python 3.11 or higher
- DeepSeek API key (get from https://platform.deepseek.com)

### Setup Steps

1. **Clone repository**
```bash
git clone <repository-url>
cd contextual-personal-assistant
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Configure environment**
```bash
cp .env.example .env
# Edit .env and add your DEEPSEEK_API_KEY
```

5. **Initialize database**
```bash
python cli.py init
```

## Usage

### Basic Commands

**Ingest a note:**
```bash
python cli.py ingest "Call Sarah about the Q3 budget next Monday"
```

**List all cards:**
```bash
python cli.py list-cards
```

**Filter cards by type:**
```bash
python cli.py list-cards --card-type Task
```

**View envelopes:**
```bash
python cli.py list-envelopes
```

**Show envelope details:**
```bash
python cli.py show-envelope 1
```

**Display user context:**
```bash
python cli.py show-context
```

### Example Session

```bash
# Initialize
python cli.py init

# Ingest various notes
python cli.py ingest "Call Sarah about the Q3 budget next Monday at 3pm"
python cli.py ingest "Idea: new logo should be blue and green"
python cli.py ingest "Remember to pick up milk on the way home"
python cli.py ingest "Schedule marketing meeting with John next week"
python cli.py ingest "Follow up on Acme Corp contract by Friday"

# View results
python cli.py list-cards
python cli.py list-envelopes
python cli.py show-context
```

## Pipeline Flow

### 1. Text Preprocessing
- Normalize whitespace
- Basic cleanup

### 2. Heuristic Date Parsing
- Regex patterns for "tomorrow", "next Monday", "in 3 days"
- Day-of-week calculation
- Time extraction (3pm, 14:00)
- Falls back to dateutil parser

### 3. LLM Card Extraction
- **Prompt**: `card_extraction`
- **Input**: Cleaned text + current datetime
- **Output**: JSON with card type, description, date, assignee, keywords, envelope suggestion
- **Validation**: Pydantic schema ensures strict JSON structure

### 4. Envelope Classification

**Heuristic Path** (fast):
- Compute TF-IDF vectors for card text and all envelope names/descriptions
- Calculate cosine similarity
- If best match ≥ 0.62 threshold → use that envelope

**LLM Fallback** (when heuristic fails):
- **Prompt**: `envelope_matching`
- **Input**: Candidate envelopes + card details
- **Output**: Match existing or create new envelope
- Only creates new envelope if confidence > 0.6

### 5. Context Refinement
- Extract assignee → update `user_context_people`
- Link envelope to context entities via `entity_links`
- Track keyword frequency → promote to themes (≥3 mentions)
- Update confidence scores: `min(0.5 + frequency * 0.1, 1.0)`
- Merge similar entities using Jaro-Winkler similarity

### 6. Logging
- Every LLM call logged to `model_runs` table
- Token usage and cost estimation tracked
- Prompt versioning maintained in `prompts` table

## Prompt Engineering

### Card Extraction Prompt
**Purpose**: Transform raw note into structured JSON

**Key Instructions**:
- Strict JSON output (no markdown)
- Imperative form for Tasks ("Call Sarah")
- Neutral form for Reminders/Ideas
- Convert relative dates to ISO format
- Extract 3-8 stemmed keywords
- Suggest envelope with confidence score

**Variables**: `note_text`, `now_iso`

### Envelope Matching Prompt
**Purpose**: Match card to best existing envelope or suggest new one

**Key Instructions**:
- Consider semantic overlap >70% for match
- Account for topic, keywords, assignee, temporal proximity
- Create new only if confidence <60%
- Provide rationale for decision

**Variables**: `envelopes_context`, `card_type`, `card_description`, `card_keywords`, `card_date`, `card_assignee`

### Context Refinement Prompt
**Purpose**: Update user context based on new information

**Key Instructions**:
- Extract new entities (projects, companies, people, themes)
- Suggest entity merges (e.g., "Sarah" → "Sarah Johnson")
- Adjust confidence scores
- Identify recurring keyword patterns

**Variables**: `projects_list`, `companies_list`, `people_list`, `themes_list`, `card_*` fields

## Performance Optimizations

1. **Minimize LLM Calls**:
   - Heuristic date parsing before LLM
   - TF-IDF similarity before envelope matching
   - Entity resolution using string similarity first
   - Context refinement only when confidence is low

2. **Token Efficiency**:
   - Concise prompts with clear structure
   - Limit context lists to top 20 items
   - JSON-only outputs (no verbose explanations)

3. **Caching Strategy**:
   - SQLite indexes on frequently queried columns
   - Reuse TF-IDF vectorizer when possible
   - Prompt templates stored in DB (loaded once)


## Troubleshooting

### Issue: "DEEPSEEK_API_KEY not found"
**Solution**: Ensure `.env` file exists with valid API key

### Issue: Card extraction returns invalid JSON
**Solution**: 
- Check DeepSeek API status
- Review `model_runs` table for error patterns
- Ensure prompt templates are properly seeded

### Issue: No envelope assigned
**Solution**: 
- First few notes won't have envelopes (normal)
- Lower `ENVELOPE_SIMILARITY_THRESHOLD` if too conservative
- Check envelope creation confidence threshold

### Issue: Duplicate entities in context
**Solution**:
- Adjust Jaro-Winkler threshold (currently 0.90)
- Manually merge via database:
  ```sql
  UPDATE cards SET assignee = 'Sarah Johnson' WHERE assignee = 'Sarah';
  DELETE FROM user_context_people WHERE name = 'Sarah';
  ```


## Architecture Diagram

```
┌─────────────────────────────────────────────────────────┐
│                     CLI Interface                        │
│                    (Typer + Rich)                        │
└───────────────────────┬─────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────┐
│              Ingestion Pipeline (LangChain)              │
│                                                           │
│  ┌──────────────┐      ┌──────────────┐                 │
│  │ Text Cleanup │──────▶│ Date Parser  │                 │
│  └──────────────┘      └──────┬───────┘                 │
│                                │                          │
│                                ▼                          │
│                    ┌──────────────────┐                  │
│                    │  Card Extractor  │                  │
│                    │  (DeepSeek LLM)  │                  │
│                    └────────┬─────────┘                  │
│                             │                             │
│                             ▼                             │
│              ┌──────────────────────────┐                │
│              │ Envelope Classifier      │                │
│              │ (TF-IDF → LLM fallback)  │                │
│              └──────────┬───────────────┘                │
│                         │                                 │
│                         ▼                                 │
│              ┌──────────────────┐                        │
│              │ Context Refiner  │                        │
│              └──────────┬───────┘                        │
└──────────────────────────┼─────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────┐
│                  SQLite Database                         │
│                                                           │
│  Cards  │  Envelopes  │  Context Tables  │  Prompts     │
│  Model Runs  │  Entity Links  │  Raw Notes              │
└─────────────────────────────────────────────────────────┘
```

## Thinking Agent (Design Idea)

Here are diagrams of the **Thinking Agent**.

---

## 1) Component / Container view (C4-ish)

![](/Users/baaki/Documents/Project/AI/Assignment/Component.png)

**What it shows (at a glance):**

* A scheduled trigger runs the agent hourly.
* The agent has four cohesive parts: **Collector → Analyzer → Reasoner → Writer**.
* Reads from the existing data (cards, envelopes, context); writes to **suggestions** and **analytics_runs**; logs LLM calls in **model_runs** using DB-stored **prompts**.

---

## 2) Dataflow / Pipeline DAG


**Why this helps:**

* Makes the transformation explicit: DB snapshot → cheap heuristics → **small JSON** to LLM → ranked suggestions → persisted artifacts.
* Ensures the LLM sees **only what matters** (top-K), keeping costs low and outputs stable.

---

## 3) Sequence (per run)

**Key behaviors:**

* Every run is **auditable**: start/end times and summary in `analytics_runs`, prompt/version + raw I/O in `model_runs`.
* Suggestions are **first-class records** I can show, accept, or ignore later.

---

## 4) Logical Data Model (ER / Class diagram)


classDiagram
  class envelopes {
    int id
    string name
    string kind  // project|company|person|theme|other
    string description
    datetime created_at
    datetime updated_at
  }

  class cards {
    int id
    string type        // Task|Reminder|Idea
    string description
    string date        // ISO or null
    string assignee
    string context_keywords
    int envelope_id
    int raw_note_id
    datetime created_at
  }

  class suggestions {
    int id
    int envelope_id
    int card_id
    string kind        // NEXT_STEP|CONFLICT|DORMANT_NUDGE|THEME_FOCUS|ORGANIZATION
    string title
    string details
    float priority     // 0.0–1.0
    string proposed_action_json
    string rationale
    datetime created_at
    datetime resolved_at
  }

  class analytics_runs {
    int id
    datetime started_at
    datetime finished_at
    string status      // success|failed
    string summary
  }

  class prompts {
    int id
    string name
    string purpose
    string template
    string variables_json
    int version
    bool is_active
  }

  class model_runs {
    int id
    int prompt_id
    string inputs_json
    string outputs_json
    int tokens_input
    int tokens_output
    float cost_estimate
    datetime created_at
  }

  envelopes <|-- cards : 1..* contains
  envelopes <|-- suggestions : 0..* scoped_to
  cards <|-- suggestions : 0..* related_to
  prompts <|-- model_runs : 1..* uses
  analytics_runs --> suggestions : 1..* summarizes
  analytics_runs --> model_runs : 1..* summarizes


**Takeaways:**

* New tables are minimal and **non-intrusive**: they reference existing `envelopes`/`cards` but don’t change them.
* We can build UI directly on `suggestions` (filter by `kind`, `priority`, `envelope_id`) and track acceptance via `resolved_at`.

---


## How to read these together

* **Diagram 1** (components) tells you **what** runs.
* **Diagram 2** (DAG) shows **how data flows** through a run.
* **Diagram 3** (sequence) shows **who talks to whom** and in what order.
* **Diagram 4** (ER) shows **where results live** and how they relate to the rest of your DB.



## Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

## License

MIT License - See LICENSE file for details

## Support

For issues and questions:
- GitHub Issues: [repository-url]/issues
- Documentation: [repository-url]/wiki

## Acknowledgments

- LangChain for agent framework
- DeepSeek for affordable LLM API
- SQLAlchemy for robust ORM
- Rich/Typer for excellent CLI experience

