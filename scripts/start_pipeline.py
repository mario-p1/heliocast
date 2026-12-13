import boto3
import typer

from heliocast.utils import config


def main(
    lat: str = typer.Argument(..., help="Latitude"),
    long: str = typer.Argument(..., help="Longitude"),
):
    sagemaker = boto3.client("sagemaker")
    response = sagemaker.start_pipeline_execution(
        PipelineName=config.TRAIN_PIPELINE_NAME,
        PipelineParameters=[
            {"Name": "Latitude", "Value": lat},
            {"Name": "Longitude", "Value": long},
        ],
    )
    print(f"Started {response['PipelineExecutionArn']}")


if __name__ == "__main__":
    typer.run(main)
