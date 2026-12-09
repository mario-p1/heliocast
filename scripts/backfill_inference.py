import datetime as dt
import json
import logging
from typing import Annotated

import boto3
import typer

from heliocast.utils import config, setup_logging

logger = logging.getLogger(__name__)


def main(
    start_date: Annotated[dt.datetime, typer.Argument(formats=["%Y-%m-%d"])],
    end_date: Annotated[
        dt.datetime, typer.Argument(formats=["%Y-%m-%d"], help="Inclusive")
    ],
):
    setup_logging()
    client = boto3.client("lambda")
    day = start_date.date()
    while day <= end_date.date():
        res = client.invoke(
            FunctionName=config.LAMBDA_ENDPOINT_PROXY_FUNCTION_NAME,
            Payload=json.dumps({"inference_date": day.isoformat()}),
        )
        if res.get("FunctionError"):
            logger.error(f"{day}: failed {res['Payload'].read().decode()}")
        else:
            logger.info(f"{day}: ok")
        day += dt.timedelta(days=1)


if __name__ == "__main__":
    typer.run(main)
