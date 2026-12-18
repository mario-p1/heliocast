# Heliocast
<center><img src="docs/logo.png" alt="Heliocast" width="500"></center>

Heliocast forecasts next-day hourly solar radiation from satellite data (SARAH-3, via [Open-Meteo](https://open-meteo.com/)).
It's an end-to-end MLOps project on AWS. SageMaker Pipelines builds the features and trains an XGBoost model, MLflow tracks the experiments and stores the models, and a serverless endpoint serves predictions.
Data is fetched and predictions are made daily, Evidently reports on how accurate they were, and the model is retrained every month.
A new model only goes to production if it beats a simple baseline.
The infrastructure is defined in CloudFormation.
The focus is on the MLOps cycle rather than on getting the most accurate model.

## AWS architecture
Defined in two CloudFormation stacks:
- `cloudformation-artifacts.yaml`: resources required before the main stack can be created (code bucket and ECR repository)
- `cloudformation.yaml`: main stack with everything else

The SageMaker endpoint is not part of either stack: it is created by [`heliocast/handlers/deploy_model.py`](heliocast/handlers/deploy_model.py).

| Service | Resource | Purpose |
|---|---|---|
| EventBridge Scheduler | Daily schedules | Trigger data fetching, inference and the monitoring report |
| | Monthly schedule | Trigger retraining |
| Lambda | Fetch data | Download SARAH-3 radiation data from Open-Meteo into S3 |
| | Endpoint proxy | Build features and request next-day predictions from the endpoint |
| | Report | Compare predictions with ground truth in an Evidently report |
| | Deploy model | Deploy a registered MLflow model to the SageMaker endpoint |
| S3 | Code and data buckets | Lambda code, raw data, features, training outputs, predictions and MLflow artifacts |
| ECR | Image repository | Shared Docker image for preprocessing, training, serving and the image-based Lambdas |
| SageMaker | Pipeline | Processing job builds features, training job trains the XGBoost regressor, Lambda step deploys the `@production` model |
| | MLflow App | Experiment tracking and model registry with automatic registration |
| | Endpoint | Serve the deployed model |
| | Domain | Studio domain and user profile |
| IAM | Roles | Execution roles for Lambda, SageMaker and the scheduler |

## Workflow
```mermaid
flowchart LR
    fetch["1. Fetch Data:<br/>Fetch and save satellite data"] --> |"S3"| retraining
    subgraph retraining["Training"]
        preprocess["2. Processing:<br/>SageMaker processing job builds features"] --> |"S3"| train
        train["3. Training:<br/>SageMaker training job trains regression model"] --> autoRegister
        autoRegister["4. Experiment tracking:<br/>MLflow logs run, model is auto-registered if criteria met"]
    end
    autoRegister -->|"update model"| endpoint
    subgraph prediction["Next day prediction"]
        predict["5. Predict Lambda"] --> |"features"| endpoint
        endpoint["SageMaker Endpoint<br/>serves model"] -->|"predictions"| predict
    end
    monitor["6. Monitor<br/>Evidently regression report"]
    fetch -.->|"ground truth, 2-day delay"| monitor
    autoRegister -.->|"model metadata"| monitor
    predict -.->|"predictions"| monitor
```

### 1. Fetch Data
A Lambda runs daily and downloads new SARAH-3 radiation data from Open-Meteo. It's stored in S3 as one CSV per year.

### 2. Processing
A SageMaker processing job turns the raw data into features: hour, day of year, lagged radiation values and a 7-day average for the same hour.
All lags are at least 49 hours, because SARAH-3 data arrives with a delay.

### 3. Training
A SageMaker training job trains an XGBoost regressor and evaluates it on the most recent part of the data.
The final model is then retrained on all of the data.

### 4. Experiment tracking
MLflow logs the parameters, metrics and model of each run.
The model is registered and set as `@production` only if its daylight RMSE beats a baseline that repeats the value from 49 hours earlier.

### 5. Prediction
The endpoint proxy Lambda builds features from the latest data and requests predictions from the serverless endpoint.
It runs at night, so the forecast covers the coming day.

### 6. Monitoring
A daily Lambda compares the last 14 days of predictions with the actual values and saves an Evidently regression report to S3.
The report also tests the model against a 7-day average baseline.
<table>
    <tr>
        <td>
            <a href="docs/performance_report.png">
                <img src="docs/performance_report.png" alt="Sample performance report" width="400">
            </a>
        </td>
        <td>
            <a href="docs/performance_tests.png">
                <img src="docs/performance_tests.png" alt="Sample performance tests" width="400">
            </a>
        </td>
    </tr>
    <tr>
        <td>
            <center>Sample performance report</center>
        </td>
        <td>
            <center>Sample performance tests</center>
        </td>
    </tr>
</table>

See the full [sample performance report](performance_report.html).

## Analysis and experiments
Before making bigger decisions about the data, features or training setup, they are tested first in notebooks.

### Exploratory data analysis
[`notebooks/eda.ipynb`](notebooks/eda.ipynb) checks the data quality of the SARAH-3 series and explores the daily and seasonal radiation patterns.
Missing values make up less than 0.5% of the data and occur mostly at night, so rows with missing values are dropped instead of imputed.

### Time series analysis
The [`notebooks/daily_series_analysis.ipynb`](notebooks/daily_series_analysis.ipynb) notebook compares smoothing methods (SMA, EMA, Holt-Winters) and decomposes the daily series into trend, yearly seasonality and residual.

The [`notebooks/hourly_series_analysis.ipynb`](notebooks/hourly_series_analysis.ipynb) notebook uses MSTL to separate the daily and yearly cycles of the hourly series.

### Retraining backtest
Does retraining help compared to a static model? See [`notebooks/retraining_backtest.ipynb`](notebooks/retraining_backtest.ipynb).

Two static models, trained on data up to 2004 and up to 2009, predict 2010-2026.
The retrained model is trained each year on all data up to the end of the previous year and predicts the current year.

Result: the retrained model scored the lowest RMSE over 2010-2026, dropping it from 106.81 (static 2004) to 105.50, an improvement of about 1.2%.

## Project setup from scratch
### Requirements
- `uv`
- `make`
- `zip`
- Docker
- AWS CLI (configure with `aws login`)

### Setup
The steps below use the coordinates of Skopje (`42.00`, `21.43`) as an example.

1. Install dependencies and create `.env`
    ```bash
    uv sync
    cp .env.template .env
    ```
2. Deploy the artifacts stack, then copy `ARTIFACTS_STACK` outputs to `.env`.
    ```bash
    make deploy_cf_artifacts
    make describe_stacks
    ```
3. Find your VPC and subnets from your AWS account, and fill in `VPC_ID` and `SUBNET_IDS` (comma-separated) in the `.env` file.
4. Build and upload the Lambda code to S3, the Docker image to ECR, and deploy the main CloudFormation stack.
Then copy the `MAIN STACK` outputs to the `.env` file.
    ```bash
    make upload_lambda
    make push_image
    make deploy_cf
    make describe_stacks
    ```
5. Fill the remaining variables in the `.env` file.
6. Fetch the data ([details](#1-fetch-data))
    ```bash
    set -a; source .env; set +a
    aws lambda invoke \
        --function-name $FETCH_DATA_FUNCTION_NAME \
        --cli-binary-format raw-in-base64-out \
        --payload '{"lat": "42.00", "long": "21.43"}' \
        /dev/stdout
    ```
7. Train and deploy the model ([details](#2-processing)). Wait until the pipeline finishes and the endpoint is `InService`.
    ```bash
    uv run --env-file .env python -m scripts.start_pipeline 42.00 21.43
    ```
8. Test the endpoint ([details](#5-prediction))
    ```bash
    set -a; source .env; set +a;
    aws lambda invoke \
        --function-name $LAMBDA_ENDPOINT_PROXY_FUNCTION_NAME \
        --cli-binary-format raw-in-base64-out \
        /dev/stdout
    ```

#### Manual deployment (optional)
To deploy a specific model, register it in the MLflow UI as `SARAH3-predictor`, then run this with its version number:
```bash
uv run --env-file .env python -m scripts.deploy_model SARAH3-predictor/<version>
```

#### Manual report (optional)
Run the [monitoring report](#6-monitoring) for today.
For another date, add `--payload '{"report_date": "2026-01-31"}'`.
```bash
set -a; source .env; set +a;
aws lambda invoke \
    --function-name $REPORT_FUNCTION_NAME \
    --cli-binary-format raw-in-base64-out \
    /dev/stdout
```

Or locally, using the data in `data/`:
```bash
uv run --env-file .env python -m scripts.run_report --report-date 2026-01-31
```

### Updating the Lambda code
Fetch data and endpoint proxy Lambdas use a ZIP from S3, the report and deploy model Lambdas use the Docker image from ECR.

```bash
make update_lambdas         # All Lambdas
make update_zip_lambdas     # Lambdas using .zip code
make update_image_lambdas   # Lambdas using Docker image
```

## Cleanup
1. Delete the SageMaker endpoint manually, it's not part of the stacks.
2. Delete the main stack, then the artifacts stack.

## Citation
Zippenfenig, P. (2023). Open-Meteo.com Weather API [Computer software]. Zenodo. [https://doi.org/10.5281/ZENODO.7970649](https://doi.org/10.5281/ZENODO.7970649)