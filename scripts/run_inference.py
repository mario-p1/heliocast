import typer

from heliocast.handlers.inference import lambda_handler


def main(
    inference_date: str | None = typer.Option(None, help="YYYY-MM-DD"),
):
    event = {"inference_date": inference_date}
    res = lambda_handler(event, {})
    print(res)


if __name__ == "__main__":
    typer.run(main)
