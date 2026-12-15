# Deploying to AWS

One straightforward route is: build the Docker image, push it to Amazon ECR, and run it
with AWS App Runner. These steps are a guide, not a tested script. The AWS console and
CLI change over time, so check the current AWS documentation for each service.

## 1. Build and push the image

```bash
export AWS_REGION=ap-south-1            # use your region
export ACCOUNT_ID=<your-12-digit-aws-account-id>

aws ecr create-repository --repository-name genai-portfolio --region $AWS_REGION

aws ecr get-login-password --region $AWS_REGION \
  | docker login --username AWS --password-stdin $ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com

docker build -t genai-portfolio .
docker tag genai-portfolio:latest $ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/genai-portfolio:latest
docker push $ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/genai-portfolio:latest
```

## 2. Create the App Runner service

In the AWS console open **App Runner**, then **Create service**:

- Source: **Container registry**, **Amazon ECR**, and pick the `genai-portfolio:latest` image.
- Port: **8000**.
- Health check: protocol **HTTP**, path **/health**.
- Smallest CPU/memory size is enough for the sample data.

App Runner gives you a public HTTPS URL. Test it:

```bash
curl https://<your-service-url>/health
curl -X POST https://<your-service-url>/ask -H 'content-type: application/json' \
     -d '{"question": "How many days do I have to request a refund?"}'
```

## 3. API key and cost safety

The `/agent` endpoint and Claude-written answers use your Anthropic account, and the
service has no login. If you set `ANTHROPIC_API_KEY` on a public URL, anyone who finds it
can spend your credits.

- For a public demo, **leave `ANTHROPIC_API_KEY` unset**. `/ask` then uses the offline fallback and `/agent` returns 503.
- If you do set it, store it in AWS Secrets Manager (not in the image or the repo) and add authentication or an API gateway with rate limiting first.

## 4. Clean up

App Runner and ECR bill while they exist. Delete the App Runner service and the ECR
repository when you finish the demo, or pause the service.
