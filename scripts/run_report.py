import typer

from heliocast.handlers.report import lambda_handler


def main():
    lambda_handler({"year": 2026, "locally": True}, {})


if __name__ == "__main__":
    typer.run(main)
