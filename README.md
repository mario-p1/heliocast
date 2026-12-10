# Solar Radiation Predictor

Time series analysis and forecasting of solar radiation, based on satellite data.
Models are trained on SageMaker, tracked in MLflow and deployed to a serverless endpoint.

## Workflow Diagram
```mermaid
flowchart LR
    dailySchedule(["<b>TODO</b><br/>EventBridge<br/>daily schedule"]) -->|"triggers"| fetch
    monthlySchedule(["<b>TODO</b><br/> EventBridge<br/>monthly schedule"]) -->|"triggers"| retraining
    fetch["1. Fetch Lambda<br/>Fetch and save data"] -->|"S3 raw/"| retraining
    subgraph retraining["Monthly retraining"]
        preprocess["2. SageMaker Processing: builds features"] --> |"S3 features/"| train
        train["3. SageMaker Training: XGBoost regression"]
    end
    train --> mlflowRun
    mlflowRun["Mlflow run:<br/>params, test metrics, evaluations, artifacts"] --> manualRegister
    manualRegister["4. Register<br/>manually in MLflow"] --> deploy
    autoRegister["<b>TODO</b><br/> 4. Register<br/>automatically (if criteria met)"] --> deploy
    deploy["5. Deploy<br/>deploy_model.py: endpoint CloudFormation stack"] --> predict
    predict["6. Predict<br/>Lambda proxy: features, endpoint, predictions.jsonl"] --> monitor
    monitor["7. Monitor<br/>Evidently generates regression report"]
    fetch -.->|"ground truth, 2-day delay"| monitor
    mlflowRun -.->|"model metadata"| monitor
    mlflowRun--> autoRegister    
```


## AWS architecture
- **CloudFormation**: main stack and a separate endpoint stack
- **S3**: raw data, features, training outputs and MLflow artifacts
- **Lambda**: fetches SARAH-3 radiation data from Open-Meteo into S3, and proxies requests to the endpoint
- **ECR**: shared Docker image for preprocessing, training and serving
- **SageMaker Processing**: builds the features
- **SageMaker Training**: trains XGBoost on spot instances
- **SageMaker MLflow**: experiment tracking and model registry
- **SageMaker Serverless Endpoint**: serves a registered MLflow model
- **SageMaker Domain**: Studio domain and user profile
- **IAM**: Lambda and SageMaker execution roles

## Monitoring
SARAH-3 data arrives with a 2-day delay.
Once a day's data is received, a report is generated comparing the predictions with the ground truth.
Sample report:

![Performance report](docs/performance_report.png)

## Experiments
### Retraining backtest
Does retraining help compared to a static model? See [`notebooks/retraining_backtest.ipynb`](notebooks/retraining_backtest.ipynb).

Two static models, trained on data up to 2004 and up to 2009, predict 2010-2026.
The retrained model is trained each year on all data up to the end of the previous year and predicts the current year.

Result: the retrained model scored the lowest RMSE over 2010-2026, dropping it from 106.81 (static 2004) to 105.50, an improvement of about 1.2%.

## Setup from scratch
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
2. Create the code bucket and put its name in `CODE_BUCKET`.
3. Find your VPC and subnets, and fill in `VPC_ID` and `SUBNET_IDS` (comma-separated).
4. Build and upload the Lambda code to S3 and deploy the main stack
    ```bash
    make upload_lambda
    make deploy_cloudformation
    ```
5. Copy the outputs to `.env`. `MLFLOW_TRACKING_URI` is the `MLFLOW_APP_ARN` value.
    ```bash
    make describe_stacks
    ```
6. Push the Docker image
    ```bash
    make push_image
    ```
7. Invoke the fetch data Lambda to save the raw data to S3.
    ```bash
    set -a; source .env; set +a
    aws lambda invoke \
        --function-name $FETCH_DATA_FUNCTION_NAME \
        --cli-binary-format raw-in-base64-out \
        --payload '{"lat": "42.00", "long": "21.43"}' \
        /dev/stdout
    ```
8. Start the preprocessing on SageMaker preprocessing job
    ```bash
    uv run \
        --env-file .env \
        python -m scripts.start_preprocessing \
            --lat 42.00 \
            --long 21.43
    ```
9. Train the model on SageMaker training job
    ```bash
    uv run \
        --env-file .env \
        python -m scripts.start_train \
            --lat 42.00 \
            --long 21.43
    ```
10. Register the model in the MLflow UI as `SARAH3-predictor`
11. Deploy the model
    ```bash
    uv run \
        --env-file .env \
        python -m scripts.deploy_model \
            SARAH3-predictor/1
    ```
12. Copy the endpoint stack outputs to `.env`
    ```bash
    make describe_stacks
    ```
13. Test the whole pipeline by invoking the endpoint proxy Lambda
    ```bash
    set -a; source .env; set +a
    aws lambda invoke \
        --function-name $LAMBDA_ENDPOINT_PROXY_FUNCTION_NAME \
        --cli-binary-format raw-in-base64-out \
        /dev/stdout
    ```

### Updating the Lambda code
The following command will build the Lambda code, upload it to S3 and update both Lambdas to point to the new code.
```bash
make update_lambdas
```

## Notes
Used for saving debug commands.

```bash
# Invoke local model endpoint with sample payload
curl http://127.0.0.1:8080\/invocations -H "Content-Type:application/json" --data-binary "@sample_payload.json"
```