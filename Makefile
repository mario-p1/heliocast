-include .env
export

SRC := $(shell find heliocast -name '*.py')
.DELETE_ON_ERROR:

.PHONY: all
all: build/lambda.zip

build/lambda_base.zip: uv.lock
	rm -rf build/lambda_base build/lambda_base.zip
	mkdir -p build
	uv export \
		--frozen \
		--no-default-groups \
		--no-emit-project \
		-o build/requirements.txt
	uv pip install \
		--no-installer-metadata \
		--no-compile-bytecode \
		--python-platform x86_64-manylinux_2_34 \
		--python 3.14 \
		--target build/lambda_base \
		--only-binary :all: \
		-r build/requirements.txt
	cd build/lambda_base && zip -qr ../lambda_base.zip .

build/lambda.zip: build/lambda_base.zip $(SRC)
	cp build/lambda_base.zip build/lambda.zip
	zip -qr build/lambda.zip heliocast -x '*__pycache__*'

.PHONY: clean
clean:
	rm -rf build

.PHONY: format
format:
	uv run ruff check --fix .
	uv run ruff format .

.PHONY: upload_lambda
upload_lambda: build/lambda.zip
	aws s3 cp \
		build/lambda.zip \
		s3://$(CODE_BUCKET)/lambda.zip
	
.PHONY: update_fetch_data
update_fetch_data: upload_lambda
	aws lambda update-function-code \
		--function-name $(FETCH_DATA_FUNCTION_NAME) \
		--s3-bucket $(CODE_BUCKET) \
		--s3-key lambda.zip \
		--output off 

.PHONY: update_endpoint_proxy
update_endpoint_proxy: upload_lambda
	aws lambda update-function-code \
		--function-name $(LAMBDA_ENDPOINT_PROXY_FUNCTION_NAME) \
		--s3-bucket $(CODE_BUCKET) \
		--s3-key lambda.zip \
		--output off

.PHONY: update_report
update_report: push_image
	aws lambda update-function-code \
		--function-name $(REPORT_FUNCTION_NAME) \
		--image-uri $(IMAGE_REPO_URI):latest \
		--output off

.PHONY: update_lambdas
update_lambdas: update_fetch_data update_endpoint_proxy update_report

.PHONY: describe_stacks
describe_stacks:
	@echo "=== ARTIFACTS STACK ==="
	@aws cloudformation describe-stacks \
		--stack-name $(ARTIFACTS_STACK_NAME) \
		--query 'Stacks[0].Outputs[].[Description,OutputValue]' \
		--output text | tr '\t' '='

	@echo "=== MAIN STACK ==="
	@aws cloudformation describe-stacks \
		--stack-name $(MAIN_STACK_NAME) \
		--query 'Stacks[0].Outputs[].[Description,OutputValue]' \
		--output text | tr '\t' '='	

	@echo "=== ENDPOINT STACK ==="
	@aws cloudformation describe-stacks \
		--stack-name $(ENDPOINT_STACK_NAME) \
		--query 'Stacks[0].Outputs[].[Description,OutputValue]' \
		--output text | tr '\t' '='

.PHONY: deploy_cf_artifacts
deploy_cf_artifacts:
	aws cloudformation deploy \
		--template-file cloudformation-artifacts.yaml \
		--stack-name $(ARTIFACTS_STACK_NAME)

.PHONY: deploy_cf
deploy_cf:
	aws cloudformation deploy \
		--template-file cloudformation.yaml \
		--stack-name $(MAIN_STACK_NAME) \
		--capabilities CAPABILITY_IAM \
		--parameter-overrides \
			CodeBucket=${CODE_BUCKET} \
			ImageRepoUri=${IMAGE_REPO_URI} \
			VpcId=${VPC_ID} \
			SubnetIds=${SUBNET_IDS}	

.PHONY: push_image
push_image:
	aws ecr get-login-password | docker login --username AWS --password-stdin $(ECR_REGISTRY)
	docker buildx build \
		--platform linux/amd64 \
		--provenance=false \
		--output type=image,oci-mediatypes=false \
		-t $(IMAGE_REPO_URI):latest \
		.
	docker push $(IMAGE_REPO_URI):latest

.PHONY: download_data
download_data:
	aws s3 sync s3://$(DATA_BUCKET) data --exclude "mlflow/*"
