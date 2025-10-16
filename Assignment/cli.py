"""
CLI Application for Contextual Personal Assistant
Simple command-line interface using Typer
"""

import os
import json
from typing import Optional
import typer
from rich import print as rprint
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from dotenv import load_dotenv

from database_schema import (
    init_db, get_session, Card, Envelope,
    UserContextProject, UserContextCompany,
    UserContextPerson, UserContextTheme
)
from prompts_templates import seed_prompts
from ingestion_pipeline import IngestionPipeline

# Load environment variables
load_dotenv()

app = typer.Typer(help="Contextual Personal Assistant CLI")
console = Console()


def get_pipeline():
    """Initialize database and pipeline"""
    api_key = os.getenv('DEEPSEEK_API_KEY')
    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY not found in environment variables")

    model_name = os.getenv('MODEL_NAME', 'deepseek-chat')

    engine = init_db()
    session = get_session(engine)

    # Seed prompts on first run
    seed_prompts(session)

    pipeline = IngestionPipeline(session, api_key, model_name)
    return pipeline, session


@app.command()
def ingest(note: str = typer.Argument(..., help="The note text to process")):
    """
    Ingest a new note and convert it to a structured Card

    Example:
        python cli.py ingest "Call Sarah about Q3 budget next Monday"
    """
    try:
        pipeline, session = get_pipeline()

        console.print("\n[bold blue]Processing note...[/bold blue]")
        result = pipeline.process_note(note)

        # Display card
        card_panel = Panel(
            f"[bold]Type:[/bold] {result['card']['type']}\n"
            f"[bold]Description:[/bold] {result['card']['description']}\n"
            f"[bold]Date:[/bold] {result['card']['date'] or 'None'}\n"
            f"[bold]Assignee:[/bold] {result['card']['assignee'] or 'None'}\n"
            f"[bold]Keywords:[/bold] {', '.join(result['card']['context_keywords'])}\n"
            f"[bold]Card ID:[/bold] {result['card']['id']}",
            title="[bold green]✓ Card Created[/bold green]",
            border_style="green"
        )
        console.print(card_panel)

        # Display envelope
        if result['envelope']:
            envelope_panel = Panel(
                f"[bold]Name:[/bold] {result['envelope']['name']}\n"
                f"[bold]Kind:[/bold] {result['envelope']['kind']}\n"
                f"[bold]Envelope ID:[/bold] {result['envelope']['id']}",
                title="[bold cyan]📁 Envelope Assignment[/bold cyan]",
                border_style="cyan"
            )
            console.print(envelope_panel)
        else:
            console.print("[yellow]No envelope assigned[/yellow]\n")

        session.close()

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {str(e)}")
        raise typer.Exit(code=1)


@app.command()
def list_cards(
        limit: int = typer.Option(10, help="Number of cards to display"),
        card_type: Optional[str] = typer.Option(None, help="Filter by type (Task, Reminder, Idea/Note)")
):
    """
    List all cards in the system
    """
    try:
        _, session = get_pipeline()

        query = session.query(Card)
        if card_type:
            query = query.filter(Card.type == card_type)

        cards = query.order_by(Card.created_at.desc()).limit(limit).all()

        if not cards:
            console.print("[yellow]No cards found[/yellow]")
            return

        table = Table(title=f"Cards ({len(cards)} shown)")
        table.add_column("ID", style="cyan", width=5)
        table.add_column("Type", style="magenta", width=12)
        table.add_column("Description", style="white", width=40)
        table.add_column("Date", style="green", width=12)
        table.add_column("Assignee", style="yellow", width=15)
        table.add_column("Envelope", style="blue", width=20)

        for card in cards:
            envelope_name = card.envelope.name if card.envelope else "-"
            table.add_row(
                str(card.id),
                card.type,
                card.description[:37] + "..." if len(card.description) > 40 else card.description,
                card.date or "-",
                card.assignee or "-",
                envelope_name
            )

        console.print(table)
        session.close()

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {str(e)}")
        raise typer.Exit(code=1)


@app.command()
def list_envelopes():
    """
    List all envelopes and their card counts
    """
    try:
        _, session = get_pipeline()

        envelopes = session.query(Envelope).order_by(Envelope.created_at.desc()).all()

        if not envelopes:
            console.print("[yellow]No envelopes found[/yellow]")
            return

        table = Table(title=f"Envelopes ({len(envelopes)} total)")
        table.add_column("ID", style="cyan", width=5)
        table.add_column("Name", style="bold", width=30)
        table.add_column("Kind", style="magenta", width=12)
        table.add_column("Cards", style="green", width=8)
        table.add_column("Created", style="dim", width=12)

        for envelope in envelopes:
            card_count = len(envelope.cards)
            table.add_row(
                str(envelope.id),
                envelope.name,
                envelope.kind,
                str(card_count),
                envelope.created_at.strftime('%Y-%m-%d')
            )

        console.print(table)
        session.close()

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {str(e)}")
        raise typer.Exit(code=1)


@app.command()
def show_envelope(envelope_id: int = typer.Argument(..., help="Envelope ID to display")):
    """
    Show detailed information about an envelope and its cards
    """
    try:
        _, session = get_pipeline()

        envelope = session.query(Envelope).get(envelope_id)
        if not envelope:
            console.print(f"[bold red]Envelope {envelope_id} not found[/bold red]")
            return

        # Envelope info
        info_panel = Panel(
            f"[bold]Name:[/bold] {envelope.name}\n"
            f"[bold]Kind:[/bold] {envelope.kind}\n"
            f"[bold]Description:[/bold] {envelope.description or 'N/A'}\n"
            f"[bold]Created:[/bold] {envelope.created_at.strftime('%Y-%m-%d %H:%M')}\n"
            f"[bold]Total Cards:[/bold] {len(envelope.cards)}",
            title=f"[bold]📁 Envelope #{envelope_id}[/bold]",
            border_style="blue"
        )
        console.print(info_panel)

        # Cards in envelope
        if envelope.cards:
            table = Table(title="Cards in this Envelope")
            table.add_column("ID", style="cyan", width=5)
            table.add_column("Type", style="magenta", width=12)
            table.add_column("Description", style="white", width=50)
            table.add_column("Date", style="green", width=12)

            for card in envelope.cards:
                table.add_row(
                    str(card.id),
                    card.type,
                    card.description[:47] + "..." if len(card.description) > 50 else card.description,
                    card.date or "-"
                )

            console.print(table)
        else:
            console.print("[yellow]No cards in this envelope yet[/yellow]")

        session.close()

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {str(e)}")
        raise typer.Exit(code=1)


@app.command()
def show_context():
    """
    Display current user context (projects, companies, people, themes)
    """
    try:
        _, session = get_pipeline()

        # Projects
        projects = session.query(UserContextProject).order_by(
            UserContextProject.confidence.desc()
        ).limit(10).all()

        if projects:
            table = Table(title="📊 Projects")
            table.add_column("Name", style="bold")
            table.add_column("Confidence", style="green")
            table.add_column("Frequency", style="cyan")
            table.add_column("Last Seen", style="dim")

            for p in projects:
                table.add_row(
                    p.name,
                    f"{p.confidence:.2f}",
                    str(p.frequency),
                    p.last_seen_at.strftime('%Y-%m-%d')
                )
            console.print(table)

        # Companies
        companies = session.query(UserContextCompany).order_by(
            UserContextCompany.confidence.desc()
        ).limit(10).all()

        if companies:
            table = Table(title="🏢 Companies")
            table.add_column("Name", style="bold")
            table.add_column("Confidence", style="green")
            table.add_column("Frequency", style="cyan")
            table.add_column("Last Seen", style="dim")

            for c in companies:
                table.add_row(
                    c.name,
                    f"{c.confidence:.2f}",
                    str(c.frequency),
                    c.last_seen_at.strftime('%Y-%m-%d')
                )
            console.print(table)

        # People
        people = session.query(UserContextPerson).order_by(
            UserContextPerson.confidence.desc()
        ).limit(10).all()

        if people:
            table = Table(title="👥 People")
            table.add_column("Name", style="bold")
            table.add_column("Confidence", style="green")
            table.add_column("Frequency", style="cyan")
            table.add_column("Last Seen", style="dim")

            for person in people:
                table.add_row(
                    person.name,
                    f"{person.confidence:.2f}",
                    str(person.frequency),
                    person.last_seen_at.strftime('%Y-%m-%d')
                )
            console.print(table)

        # Themes
        themes = session.query(UserContextTheme).order_by(
            UserContextTheme.confidence.desc()
        ).limit(10).all()

        if themes:
            table = Table(title="🎯 Themes")
            table.add_column("Name", style="bold")
            table.add_column("Confidence", style="green")
            table.add_column("Frequency", style="cyan")
            table.add_column("Last Seen", style="dim")

            for theme in themes:
                table.add_row(
                    theme.name,
                    f"{theme.confidence:.2f}",
                    str(theme.frequency),
                    theme.last_seen_at.strftime('%Y-%m-%d')
                )
            console.print(table)

        if not (projects or companies or people or themes):
            console.print("[yellow]No context data yet. Ingest some notes first![/yellow]")

        session.close()

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {str(e)}")
        raise typer.Exit(code=1)


@app.command()
def init():
    """
    Initialize the database and seed prompts
    """
    try:
        console.print("[bold blue]Initializing database...[/bold blue]")
        engine = init_db()
        session = get_session(engine)

        seed_prompts(session)

        console.print("[bold green]✓ Database initialized successfully![/bold green]")
        console.print(f"[dim]Database file: contextual_assistant.db[/dim]")

        session.close()

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {str(e)}")
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()