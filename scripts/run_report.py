import typer

from heliocast.handlers.report import lambda_handler


def main(
    report_date: str | None = typer.Option(None, help="YYYY-MM-DD"),
):
    lambda_handler({"report_date": report_date, "locally": True}, {})


if __name__ == "__main__":
    typer.run(main)
