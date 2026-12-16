# Serverless Machine Learning on AWS

**Automated pipeline from raw data upload to a live prediction API, deployed by CI/CD on every push**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![AWS S3](https://img.shields.io/badge/AWS%20S3-569A31?style=flat-square&logo=amazons3&logoColor=white) ![AWS Lambda](https://img.shields.io/badge/AWS%20Lambda-FF9900?style=flat-square&logo=awslambda&logoColor=white) ![AWS Glue](https://img.shields.io/badge/AWS%20Glue-8C4FFF?style=flat-square) ![API Gateway](https://img.shields.io/badge/API%20Gateway-FF4F8B?style=flat-square&logo=amazonapigateway&logoColor=white) ![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white)

**Business question:** how do you take a model from a notebook to a secure, repeatable, live service with no servers to manage?

## At a glance

- An upload to S3 triggers Lambda cleaning, which starts a Glue feature engineering job automatically
- Compares models with 5-fold cross-validation and publishes the best one (**0.995 macro F1**) to S3
- Serves predictions through API Gateway and Lambda, with encrypted, private buckets and least-privilege IAM roles
- All infrastructure is code: one script deploys, one tears down, and GitHub Actions tests the live system end to end

![Architecture](docs/architecture.png)

An automated pipeline that ingests a public dataset into Amazon S3, cleans it with AWS Lambda, engineers features with an AWS Glue job, trains a scikit-learn classifier, stores the serialized model (.pkl) in S3, and serves predictions through a REST API (Amazon API Gateway + AWS Lambda). GitHub Actions deploys and tests the whole pipeline on every push.

**Dataset:** Palmer Penguins (Horst et al., 2022), 344 rows x 7 columns, read from the public seaborn-data repository. **Task:** classify species (Adelie, Chinstrap, Gentoo) from island, sex and four body measurements.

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

## Results (GitHub Actions run 47597954448, us-east-2)

| Measure | Result |
| --- | --- |
| Rows x columns: raw / clean / features | 344 x 7 / 342 x 7 / 342 x 12 |
| Upload to clean file (S3 event + Lambda) | 6.8 s |
| Glue job (0.0625 DPU) | 12 s |
| 5-fold CV macro F1: baseline / logistic regression / random forest | .204 / .995 / .990 (CV time 0.03 s / 0.03 s / 1.10 s) |
| Test split (86 records), logistic regression | accuracy 1.00, macro F1 1.00 |
| API: cold start / warm median / 86-record batch | 9,152 ms / 61 ms / 84 ms |
| Tests | 9 offline + 11 live, all passed |

## Sources

Horst, A. M., Hill, A. P., & Gorman, K. B. (2022). Palmer Archipelago penguins data in the palmerpenguins R package: An alternative to Anderson's irises. *The R Journal, 14*(1), 244-254. https://doi.org/10.32614/RJ-2022-020

## Academic context

Built by C. Elizabeth Brignoni Brignoni as part of doctoral coursework (DDS-8530 Big Data Integration, National University, PhD in Technology Management, Data Science Specialization).

## About the author

C. Elizabeth Brignoni Brignoni, PhD student in Technology Management (Data Science Specialization) at National University and construction project manager with 12+ years in federal and commercial work. Portfolio: [c-elizabeth-brignoni.netlify.app](https://c-elizabeth-brignoni.netlify.app) | [LinkedIn](https://www.linkedin.com/in/c-brignoni-brignoni-47a58b246)
