import click
from agent import ask

PREDEFINED_QUESTIONS = [
    ("What is Python?", "source: chroma"),
    ("Tell me about the course duration.", "source: mcp_meta"),
    ("Explain neural networks.", "source: chroma")
]

@click.group()
def cli():
    pass

@cli.command()
def run():
    """Run predefined questions."""
    for q, expected_source in PREDEFINED_QUESTIONS:
        click.echo(f"\nQuestion: {q}")
        result = ask(q)
        click.echo(f"Answer:\n{result['response']}")

@cli.command()
@click.option("--interactive", is_flag=True, help="Enter interactive mode.")
def test(interactive):
    """Run tests or interactive mode."""
    if interactive:
        click.echo("Entering interactive mode. Type 'exit' to quit.")
        while True:
            q = input("Ask a question: ")
            if q.lower() in ("exit", "quit"):
                break
            result = ask(q)
            click.echo(f"Answer:\n{result['response']}")
    else:
        click.echo("Running predefined tests.")
        for q, expected_source in PREDEFINED_QUESTIONS:
            click.echo(f"\nQuestion: {q}")
            result = ask(q)
            click.echo(f"Answer:\n{result['response']}")

if __name__ == "__main__":
    cli()
