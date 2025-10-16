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

**H