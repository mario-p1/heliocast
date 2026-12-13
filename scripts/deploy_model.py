import typer

from heliocast.handlers.deploy_model import lambda_handler


def main(
    model_uri: str = typer.Argument(
        ...,
        help="Model version or alias (e.g. SARAH3-predictor/7 or SARAH3-predictor@champion)",
    ),
    image_tag: str = typer.Option("latest", help="Serving image tag"),
    force: bool = typer.Option(
        False,
        help=(
            "Deploy even if the version is already live, "
            "useful for testing new images with the same model version"
        ),
    ),
):
    lambda_handler(
        {"model_uri": model_uri, "image_tag": image_tag, "force": force}, None
    )


if __name__ == "__main__":
    typer.run(main)
