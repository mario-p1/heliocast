import typer

from heliocast.handlers.report import lambda_handler


def main():
    lambda_handler({}, {})


if __name__ == "__main__":
    typer.run(main)
