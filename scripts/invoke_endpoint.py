from pathlib import Path
from typing import Annotated

import boto3
import typer

from heliocast.utils import config


def main(
    payload: Annotated[Path, typer.Argument(help="JSON payload file")] = Path(
        "sample_payload.json"
    ),
):
    response = boto3.client("sagemaker-runtime").invoke_endpoint(
        EndpointName=config.SARAH3_PREDICTOR_ENDPOINT_NAME,
        ContentType="application/json",
        Body=payload.read_bytes(),
    )
    print(response["Body"].read().decode())


if __name__ == "__main__":
    typer.run(main)
