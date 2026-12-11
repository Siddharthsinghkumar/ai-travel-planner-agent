# 🚀 TODO: AWS / GCP Cloud Infrastructure & Local Emulation Strategy

This document outlines the definitive 3-step execution strategy to permanently solve the remaining **AWS/GCP Infrastructure-as-Code (IaC) and cloud integrations** gap for the Travel Planner Agent, utilizing state-of-the-art open-source validation and zero-cost deployment techniques.

---

## 📋 The 3-Step Architecture & Execution Pipeline

### Step 1: Declarative Infrastructure via Terraform (`hashicorp/terraform`)
**Goal:** Prove cloud-native architecture skills by converting manual scripts or basic backend connections into verifiable Infrastructure-as-Code (IaC) `.tf` configurations.
- [ ] **Create Terraform Configs:** Establish a new `deploy/terraform/` configuration targeting AWS (or GCP equivalent).
- [ ] **Provision DynamoDB Checkpointer:** Write an `aws_dynamodb_table` resource to serve as the persistent LangGraph graph execution checkpointer, replacing local Redis/Postgres storage for cloud runs.
- [ ] **Provision S3 Bucket:** Write an `aws_s3_bucket` resource for storing generated travel itineraries, PDF reports, and caching user state artifacts.
- [ ] **Boto3 Integration:** Wire up `core/aws_clients.py` using `boto3` cleanly formatted to read endpoint overrides from environment variables (enabling local cloud emulation).

---

### Step 2: Zero-Cost Local Cloud Emulation via Floci (`floci-io/floci`)
**Goal:** Completely test and validate the AWS/GCP architecture entirely offline without AWS credentials, billing risks, or memory bloat.
- [ ] **Adopt Floci over LocalStack:** Use Floci — an ultra-lightweight, high-speed open-source local cloud emulator built on Quarkus Native that serves as a drop-in replacement for LocalStack with instant startup times and minimal RAM consumption.
- [ ] **Configure Endpoint Overrides:** Set `AWS_ENDPOINT_URL=http://localhost:4566` in local test environments so both `boto3` and the AWS CLI communicate directly with Floci instead of live AWS.
- [ ] **Local IaC Deployment:** Execute `terraform apply` against Floci to test table and bucket provisioning locally.
- [ ] **Automated Integration Suite:** Run full LangGraph checkpointing tests and S3 payload upload verification against the Floci local runtime.

---

### Step 3: Zero-Dollar Production Release via `ripienaar/free-for-dev`
**Goal:** Deploy the validated cloud pipeline to public infrastructure without incurring running costs.
- [ ] **Consult Free-For-Dev Strategy:** Refer to the curated [ripienaar/free-for-dev](https://github.com/ripienaar/free-for-dev) directory to match deployments with lifetime always-free tiers.
- [ ] **AWS Free-Tier Mapping:**
  - **DynamoDB:** Leverage the perpetual 25 GB of storage and 25 provisioned Write/Read Capacity Units forever free.
  - **S3:** Utilize the generous always-free free tier allocation for initial state artifact saving.
- [ ] **Alternative Cloud Platforms:** If avoiding AWS credit card billing hooks entirely, adapt Terraform endpoints to free-tier managed equivalents (e.g., Upstash, Supabase, Cloud Run / Oracle Cloud Free Tier) as discovered in the `free-for-dev` guide.

---

## 🎯 Final Verification Checklist
- [ ] `deploy/terraform/*.tf` code is cleanly formatted (`terraform fmt`), documented, and checked into git.
- [ ] Local tests pass seamlessly against a running Docker container of Floci (`floci-io/floci`).
- [ ] Live deployment verification confirmed at $0 operational cost.
