import logging
import time
from typing import Any

import boto3
import mlflow

from heliocast.utils import config, setup_logging

logger = logging.getLogger(__name__)


def is_variant_deployed(sagemaker: Any, endpoint_name: str, variant_name: str) -> bool:
    endpoint = sagemaker.describe_endpoint(EndpointName=endpoint_name)
    return any(
        v["VariantName"] == variant_name for v in endpoint.get("ProductionVariants", [])
    )


def lambda_handler(event: dict, context: Any):
    setup_logging()
    endpoint_name = config.SARAH3_PREDICTOR_ENDPOINT_NAME

    model_uri = event["model_uri"]
    image_tag = event.get("image_tag", "latest")
    force = bool(event.get("force", False))

    logger.info(f"Deploying model {model_uri} to endpoint {endpoint_name}")

    client = mlflow.MlflowClient()
    if "@" in model_uri:
        name, alias = model_uri.split("@")
        model_version = client.get_model_version_by_alias(name, alias)
    else:
        name, version = model_uri.split("/")
        model_version = client.get_model_version(name, version)

    logger.info(f"Deploying model {model_version.name} version {model_version.version}")

    name_version = f"{model_version.name}-{model_version.version}"
    resource_name = f"{name_version}-{int(time.time())}"
    variant_name = f"AllTraffic-{name_version}"

    sagemaker = boto3.client("sagemaker")
    endpoints = sagemaker.list_endpoints(NameContains=endpoint_name)["Endpoints"]
    endpoint_exists = any(e["EndpointName"] == endpoint_name for e in endpoints)

    if (
        not force
        and endpoint_exists
        and is_variant_deployed(sagemaker, endpoint_name, variant_name)
    ):
        logger.error(f"{name_version} is already deployed to {endpoint_name}")
        raise RuntimeError(f"{name_version} is already deployed to {endpoint_name}")

    sagemaker.create_model(
        ModelName=resource_name,
        ExecutionRoleArn=config.SAGEMAKER_ROLE_ARN,
        PrimaryContainer={
            "Image": f"{config.IMAGE_REPO_URI}:{image_tag}",
            "Environment": {
                "MLFLOW_TRACKING_URI": config.MLFLOW_TRACKING_URI,
                "SERVED_MODEL_URI": f"models:/{model_version.name}/{model_version.version}",
            },
        },
    )
    sagemaker.create_endpoint_config(
        EndpointConfigName=resource_name,
        ProductionVariants=[
            {
                "VariantName": variant_name,
                "ModelName": resource_name,
                "ServerlessConfig": {"MaxConcurrency": 1, "MemorySizeInMB": 1024},
            }
        ],
    )

    if endpoint_exists:
        logger.info(f"Updating endpoint {endpoint_name} to {name_version}")
        sagemaker.update_endpoint(
            EndpointName=endpoint_name, EndpointConfigName=resource_name
        )
    else:
        logger.info(f"Creating endpoint {endpoint_name} with {name_version}")
        sagemaker.create_endpoint(
            EndpointName=endpoint_name, EndpointConfigName=resource_name
        )

    logger.info("Deployment initiated successfully.")
    return {"statusCode": 200, "result": f"Deploying {name_version} to {endpoint_name}"}
