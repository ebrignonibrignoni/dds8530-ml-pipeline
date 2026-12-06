# Data Integration Pipeline and Model Deployment on AWS

DDS-8530 Big Data Integration, Week 7. Author: C. Elizabeth Brignoni Brignoni.

An automated pipeline that ingests a public dataset into Amazon S3, cleans it with AWS Lambda, engineers features with an AWS Glue job, trains a scikit-learn classifier, stores the serialized model (.pkl) in S3, and serves predictions through a REST API (Amazon API Gateway + AWS Lambda). GitHub Actions deploys and tests the whole pipeline on every push.

**Dataset:** Palmer Penguins (Gorman et al., 2014; Horst et al., 2020), 344 rows x 7 columns, read from the public seaborn-data repository. **Task:** classify species (Adelie, Chinstrap, Gentoo) from island, sex and four body measurements.

## Pipeline

| Step | AWS service | Code |
| --- | --- | --- |
| 1. Ingest: download the CSV and upload it to the raw bucket | S3 (boto3) | `scripts/ingest.py` |
| 2. Clean and transform (types, case, missing values, ranges, duplicates); triggered by the S3 upload | Lambda | `pipeline/clean_lambda.py` |
| 3. Feature engineering (one-hot encoding, stratified train/test split); started automatically by the cleaning Lambda | Glue Python shell job (0.0625 DPU) | `pipeline/glue_job.py` |
| 4. Train and compare models with 5-fold cross-validation; save the best as .pkl; upload to S3 | scikit-learn, S3 | `pipeline/train.py` |
| 5. Serve predictions: POST JSON, receive species and class probabilities | API Gateway (HTTP API) + Lambda with a scikit-learn layer | `pipeline/predict_lambda.py` |
| 6. Test: unit tests, mocked-AWS deployment test, live end-to-end tests of S3 outputs, Glue and the API | pytest, moto, requests | `tests/` |

All infrastructure is created with boto3 by `deploy/deploy.py` (idempotent) and removed by `deploy/teardown.py`. Buckets block public access and use server-side encryption; each role allows only the buckets and job it needs.

## Run it

**In GitHub (recommended):** add two repository secrets, `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, for an IAM user with permissions for S3, Lambda, Glue, API Gateway and IAM roles. Every push runs `.github/workflows/pipeline.yml`. To delete all AWS resources, run the workflow manually with `teardown`.

**Locally:**

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests/test_units.py tests/test_deploy_mock.py   # no AWS account needed
# with AWS credentials configured (aws configure):
python -m deploy.deploy infra && python -m scripts.ingest && python -m deploy.deploy wait-etl
python -m pipeline.train && bash deploy/build_layer.sh && python -m deploy.deploy api
python -m pytest -v tests/test_pipeline.py
```

## Call the API

```bash
curl -X POST "$API_URL" -H "Content-Type: application/json" \
  -d '{"island":"Biscoe","sex":"MALE","bill_length_mm":50.0,"bill_depth_mm":15.5,"flipper_length_mm":225,"body_mass_g":5500}'
```

Send `{"instances": [ ... ]}` for up to 100 records. Invalid input returns HTTP 400 with the reason for each record.

## Sources

Gorman, K. B., Williams, T. D., & Fraser, W. R. (2014). Ecological sexual dimorphism and environmental variability within a community of Antarctic penguins (genus *Pygoscelis*). *PLOS ONE, 9*(3), e90081. https://doi.org/10.1371/journal.pone.0090081

Horst, A. M., Hill, A. P., & Gorman, K. B. (2020). *palmerpenguins: Palmer Archipelago (Antarctica) penguin data* (R package). https://doi.org/10.5281/zenodo.3960218
