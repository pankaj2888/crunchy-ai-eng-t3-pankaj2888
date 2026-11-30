"""Generate the 120-document NovaCloud Engineering Handbook corpus and 42-question eval set."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "corpus"
EVAL_DIR = ROOT / "eval"

# 36 core engineering specification documents with distinct factual anchors
CORE_SPECS = [
    ("doc_001", "API Gateway v3 Limits", "Platform Edge",
     "NovaCloud API Gateway v3 enforces a maximum HTTP request payload of 12 MB for standard JSON endpoints and 64 MB for multipart upload routes. Requests exceeding this threshold receive HTTP 413 Payload Too Large immediately at the Envoy edge proxy. Default per-tenant burst rate is 450 requests per second with a sustained quota of 12,000 requests per minute.",
     "What is the maximum standard JSON request payload size on NovaCloud API Gateway v3?",
     "12 MB", ["12 MB"]),
    ("doc_002", "Inference Router SLO", "ML Serving",
     "The inference-router service in production must maintain a P99 end-to-end latency SLO of 185 ms for synchronous text-classification calls and 99.95% monthly availability. Any three consecutive 5-minute windows breaching 185 ms P99 trigger a Sev-2 PagerDuty alert to the ml-serving-oncall rotation.",
     "What is the P99 latency SLO for the inference-router service?",
     "185 ms", ["185 ms"]),
    ("doc_003", "PostgreSQL Primary Backup Policy", "Data Infrastructure",
     "Production PostgreSQL clusters run automated WAL archiving every 60 seconds to immutable S3 buckets in us-east-1 and eu-central-1. Full physical base backups execute daily at 02:15 UTC and are retained for 35 days. Point-in-time recovery (PITR) drills must be verified on staging on the first Tuesday of each month.",
     "How many days are full PostgreSQL physical base backups retained?",
     "35 days", ["35 days"]),
    ("doc_004", "Redis Session Cluster Ownership", "Core Caching",
     "The Redis 7.2 session cluster deployed in eu-west-2 (cluster ID redis-sess-euw2) is owned by the Identity & Session Reliability team (#team-identity-sre). Maximum key TTL is capped at 14,400 seconds (4 hours) and eviction policy is set to volatile-lru with 24 GB RAM per shard.",
     "Which team owns the Redis session cluster in eu-west-2?",
     "Identity & Session Reliability team", ["Identity", "Session"]),
    ("doc_005", "Kubernetes Pod Eviction & OOM Rules", "Compute Platform",
     "Stateless microservices on EKS cluster prod-k8s-04 must specify identical CPU requests and limits only for Tier-0 payment pods; all other services leave CPU limits unset while setting memory limits equal to memory requests. Pods exceeding 90% of node ephemeral storage for 10 minutes are evicted gracefully with a 45-second terminationGracePeriodSeconds.",
     "What terminationGracePeriodSeconds is used for graceful pod eviction on prod-k8s-04?",
     "45 seconds", ["45"]),
    ("doc_006", "Feature Store Online TTL", "ML Data",
     "The Feast-backed online feature store running on DynamoDB enforces a default feature TTL of 72 hours for user-engagement aggregates and 180 days for fraud risk scores. Batch materialization jobs run via Airflow every 4 hours starting at 00:30 UTC.",
     "What is the default online feature store TTL for user-engagement aggregates?",
     "72 hours", ["72 hours"]),
    ("doc_007", "JWT Signing Key Rotation", "Security Engineering",
     "Internal service-to-service JWTs are signed using EdDSA (Ed25519) keys managed by HashiCorp Vault. Active signing keys rotate automatically every 14 days, while public verification keys remain in the JWKS endpoint for 48 hours post-rotation to prevent clock-skew rejections.",
     "How often do internal service-to-service JWT signing keys rotate?",
     "Every 14 days", ["14 days"]),
    ("doc_008", "Kafka Topic Retention & Partitions", "Event Streaming",
     "High-throughput telemetry topic novacloud.events.raw is provisioned with 48 partitions and a replication factor of 3 across three availability zones. Log retention is 168 hours (7 days) with Snappy compression enabled on brokers.",
     "How many partitions are provisioned for the novacloud.events.raw Kafka topic?",
     "48 partitions", ["48"]),
    ("doc_009", "GPU Training Cluster Quotas", "ML Compute",
     "Shared A100-80GB training pool gpu-pool-alpha caps interactive notebook jobs at 2 GPUs for up to 6 hours. Unattended batch training jobs may request up to 16 GPUs for 48 hours via Slurm partition batch-ml, provided checkpointing to Lustre occurs every 15 minutes.",
     "What is the maximum duration for interactive notebook jobs on gpu-pool-alpha?",
     "6 hours", ["6 hours"]),
    ("doc_010", "Canary Rollout Promotion Gates", "Release Engineering",
     "Argo Rollouts promotes canary deployments through traffic steps of 5%, 25%, 50%, and 100%. Automated promotion halts and rolls back if HTTP 5xx error rate exceeds 0.4% or if canary P95 latency regresses by more than 22% over the baseline ReplicaSet.",
     "At what HTTP 5xx error rate does Argo Rollouts halt and roll back a canary deployment?",
     "0.4%", ["0.4%"]),
    ("doc_011", "S3 Data Lake Encryption Standard", "Security Engineering",
     "All raw and curated Parquet tables in the novacloud-datalake-prod S3 bucket must use SSE-KMS with customer-managed keys (CMK alias alias/datalake-cmk). Bucket policies explicitly deny s3:PutObject calls lacking the x-amz-server-side-encryption header.",
     "Which KMS key alias is required for S3 data lake objects in novacloud-datalake-prod?",
     "alias/datalake-cmk", ["datalake-cmk"]),
    ("doc_012", "Incident Severity Sev-1 Escalation", "Incident Management",
     "A Sev-1 incident is declared whenever customer-facing checkout or login availability drops below 98.0% for more than 3 minutes. The Incident Commander must join bridge channel #inc-war-room within 5 minutes, and external status page updates must be published every 20 minutes until mitigation.",
     "How often must external status page updates be published during a Sev-1 incident?",
     "Every 20 minutes", ["20 minutes"]),
    ("doc_013", "gRPC Retry & Circuit Breaker Policy", "Service Mesh",
     "Envoy sidecars enforce a retry budget of at most 2 retries on idempotent gRPC codes UNAVAILABLE and RESOURCE_EXHAUSTED with a per-try timeout of 400 ms. Circuit breakers trip after 5 consecutive 5xx responses from an upstream endpoint, ejecting the host for 30 seconds.",
     "For how many seconds is an upstream host ejected when the gRPC circuit breaker trips?",
     "30 seconds", ["30 seconds"]),
    ("doc_014", "ClickHouse Analytics Cluster Ports", "Observability",
     "Internal ClickHouse analytics nodes listen on TCP port 9000 for native client connections and HTTPS port 8443 for Grafana dashboard queries. Direct unencrypted HTTP on port 8123 is disabled in production by network policy.",
     "Which HTTPS port does ClickHouse listen on for Grafana dashboard queries?",
     "Port 8443", ["8443"]),
    ("doc_015", "Embedding Pipeline Batch Size", "Search & Retrieval",
     "The nightly document indexing pipeline encodes markdown chunks using BGE-small-en-v1.5 at a batch size of 128 chunks per forward pass on T4 workers. Vector embeddings are normalized to unit L2 length and upserted into FAISS IVF-Flat shards with nlist=256.",
     "What batch size does the nightly document indexing pipeline use for encoding chunks?",
     "128 chunks", ["128"]),
    ("doc_016", "Secrets Scanning Pre-Commit Gate", "AppSec",
     "Every GitHub repository under the novacloud-org organization enforces Gitleaks pre-receive hooks and CI secret scanning. Any commit containing AWS access keys, private RSA headers, or Stripe live tokens is blocked automatically, and leaked credentials must be revoked within 15 minutes.",
     "Within how many minutes must leaked credentials detected by secret scanning be revoked?",
     "15 minutes", ["15 minutes"]),
    ("doc_017", "Terraform State Locking Backend", "Cloud Infrastructure",
     "Infrastructure changes use Terraform 1.9.5 with remote state stored in S3 bucket novacloud-tfstate-global and distributed state locking backed by DynamoDB table tfstate-locks-prod. Local terraform apply against production workspaces is prohibited outside GitHub Actions OIDC runners.",
     "Which DynamoDB table provides distributed state locking for Terraform?",
     "tfstate-locks-prod", ["tfstate-locks-prod"]),
    ("doc_018", "Webhook Delivery Exponential Backoff", "Integrations",
     "Outbound customer webhooks use an exponential backoff schedule of 10s, 60s, 300s, 1800s, and 7200s across up to 5 retry attempts. Webhook signatures are sent in the X-Nova-Signature-256 header computed with HMAC-SHA256.",
     "Which HTTP header carries the HMAC-SHA256 signature on outbound webhooks?",
     "X-Nova-Signature-256", ["X-Nova-Signature-256"]),
    ("doc_019", "Docker Base Image Policy", "Container Security",
     "Production Python services must build on top of distroless or python:3.12-slim-bookworm images signed via Cosign. Containers must run as non-root UID 10001 with readOnlyRootFilesystem set to true in Kubernetes manifests.",
     "Which non-root UID must production containers run as?",
     "UID 10001", ["10001"]),
    ("doc_020", "Prometheus Metrics Retention", "Observability",
     "Prometheus scrapes service /metrics endpoints every 15 seconds. Local TSDB retention on Prometheus pods is 24 hours, while Thanos Store Gateway retains downsampled metrics in object storage for 400 days.",
     "How long does Thanos Store Gateway retain downsampled metrics?",
     "400 days", ["400 days"]),
    ("doc_021", "Model Registry Promotion Criteria", "MLOps",
     "Candidate models pushed to MLflow Model Registry cannot transition to the Staging alias unless offline validation macro-F1 exceeds the current Production baseline by at least 0.015 and inference memory footprint stays under 1.8 GB.",
     "What is the maximum inference memory footprint allowed for Staging model promotion?",
     "1.8 GB", ["1.8 GB"]),
    ("doc_022", "Snowflake Warehouse Auto-Suspend", "Data Warehouse",
     "Interactive BI Snowflake virtual warehouse bi_analytics_wh runs at size MEDIUM and auto-suspends after 120 seconds of inactivity. ETL transform warehouse etl_batch_wh runs at size LARGE and auto-suspends after 60 seconds.",
     "After how many seconds of inactivity does the bi_analytics_wh Snowflake warehouse auto-suspend?",
     "120 seconds", ["120 seconds"]),
    ("doc_023", "TLS Cipher & Protocol Baseline", "Network Security",
     "Public load balancers accept TLS 1.2 and TLS 1.3 only, rejecting TLS 1.0 and 1.1. HSTS is enabled with max-age=31536000 and includeSubDomains across all *.novacloud.internal and *.novacloud.io domains.",
     "What HSTS max-age value is configured on public load balancers?",
     "31536000", ["31536000"]),
    ("doc_024", "Celery Dead Letter Queue Handling", "Async Workers",
     "Background billing tasks that fail after 3 retries in Celery queue billing.high are routed to RabbitMQ dead-letter exchange dlx.billing. Messages remain in dlq.billing for 14 days for manual replay via the ops-cli replay command.",
     "How many days do failed billing messages remain in dlq.billing?",
     "14 days", ["14 days"]),
    ("doc_025", "OpenTelemetry Sampling Rate", "Observability",
     "Distributed traces across ingress services use head-based probabilistic sampling at 5% for HTTP 2xx traffic, while tail-based sampling in the OTel Collector retains 100% of error traces and traces slower than 750 ms.",
     "What percentage of normal HTTP 2xx traffic is sampled by head-based tracing?",
     "5%", ["5%"]),
    ("doc_026", "Vector Index Rebuild Cadence", "Search & Retrieval",
     "The production semantic search FAISS index undergoes full compaction and rebuild every Sunday at 03:00 UTC to purge soft-deleted tombstones. Incremental deltas between weekly rebuilds are merged every 10 minutes via a shadow index swap.",
     "How often are incremental deltas merged into the production semantic search index?",
     "Every 10 minutes", ["10 minutes"]),
    ("doc_027", "PII Redaction Middleware", "Privacy & Compliance",
     "All structured JSON logs emitted to stdout must pass through the nova-redact middleware, which masks email addresses, 16-digit PANs, and Indian Aadhaar numbers before shipping via Fluent Bit. Unredacted debug logging is strictly banned in staging and production.",
     "Which middleware masks email addresses and PANs before logs are shipped?",
     "nova-redact", ["nova-redact"]),
    ("doc_028", "GraphQL Query Depth Limit", "API Platform",
     "The partner GraphQL federation gateway rejects queries exceeding a nesting depth of 7 levels or a calculated complexity score above 2,500 points. Query introspection is disabled in production.",
     "What is the maximum GraphQL query nesting depth allowed by the gateway?",
     "7 levels", ["7"]),
    ("doc_029", "DNS TTL & Failover Policy", "Traffic Engineering",
     "Global Route53 weighted records pointing to active-active regions us-east-1 and eu-west-1 use a DNS TTL of 30 seconds. Health checks probe /healthz every 10 seconds and fail over after 3 consecutive failures.",
     "What DNS TTL is configured on global Route53 weighted records?",
     "30 seconds", ["30 seconds"]),
    ("doc_030", "LLM Guardrail Cost Ceiling", "AI Safety",
     "Customer-facing LLM endpoints enforce a per-user daily token ceiling of 80,000 input+output tokens and a hard monthly workspace spend cap of $250 USD unless elevated by Enterprise Billing.",
     "What is the per-user daily token ceiling for customer-facing LLM endpoints?",
     "80,000 tokens", ["80,000"]),
    ("doc_031", "DuckDB Local Analytics Guidelines", "Data Science",
     "Ad-hoc exploratory queries over Parquet exports under 25 GB should use DuckDB inside JupyterHub workspaces rather than spinning up Spark clusters. Workspaces are allocated 32 GB RAM and 8 vCPUs.",
     "Below what dataset size should exploratory queries use DuckDB instead of Spark?",
     "25 GB", ["25 GB"]),
    ("doc_032", "Code Review Approval Policy", "Engineering Process",
     "Pull requests targeting main require at least 2 approving reviews, including 1 approval from a CODEOWNERS maintainer for touched directories, plus green unit tests and ruff/mypy checks.",
     "How many approving reviews are required for pull requests targeting main?",
     "At least 2 approving reviews", ["2"]),
]

UNANSWERABLE_QUESTIONS = [
    ("u_001", "What is the personal cell phone number of NovaCloud's Chief Executive Officer?"),
    ("u_002", "What was NovaCloud's Q3 2025 gross revenue reported in Japanese Yen?"),
    ("u_003", "Which Linux kernel version is required by the quantum-annealing-solver service?"),
    ("u_004", "What is the Wi-Fi password for the third-floor Bengaluru office guest network?"),
    ("u_005", "How many vacation days are granted per year under the Brazil subsidiary HR policy?"),
    ("u_006", "Which Nvidia CUDA driver version is installed on the CEO's personal laptop?"),
    ("u_007", "What is the exact price per seat of NovaCloud Enterprise Plan in 2027?"),
    ("u_008", "Which airline does NovaCloud use as its exclusive corporate travel vendor?"),
    ("u_009", "What is the MAC address of the core firewall in the Tokyo colocation rack?"),
    ("u_010", "Who won the 2024 internal NovaCloud company chess tournament?"),
]

DOMAIN_TEMPLATES = [
    ("Regional Endpoint Directory", "Traffic Engineering",
     "Service endpoints in region {region} route through edge POP {pop}. Internal mTLS uses SPIFFE IDs under trust domain novacloud.{region}.internal. Health probe interval is {interval} seconds with keepalive idle timeout of {idle} seconds."),
    ("Database Migration Checklist", "Data Infrastructure",
     "Schema migrations for service {svc} must run backward-compatible expand-and-contract DDL steps using Liquibase. Long-running index creations must include CONCURRENTLY and lock_timeout set to {timeout} ms to avoid blocking live reads."),
    ("Alert Runbook: Queue Lag", "Observability",
     "When consumer lag on queue {svc}.jobs exceeds {lag} messages for 5 minutes, inspect worker pod HPA scaling events and database connection pool saturation. Escalate to the owning squad if dead-letter growth exceeds 2%."),
    ("Artifact Retention Standard", "Release Engineering",
     "Container tags for {svc} pushed to Amazon ECR are retained for the latest {count} production releases and purged after {days} days for untagged dev builds. Vulnerability scans run via Trivy on every push."),
]


def main() -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    docs_manifest = []
    eval_items = []

    # 1. Write 32 core docs and build 32 answerable eval pairs
    for doc_id, title, team, body, question, expected_ans, key_terms in CORE_SPECS:
        content = (
            f"# {title}\n"
            f"Document ID: {doc_id} | Owning Team: {team} | Last Reviewed: 2026-10-15\n\n"
            f"## Specification\n{body}\n\n"
            f"## Operational Notes\n"
            f"Changes to {title} require an RFC reviewed by {team} and cross-checked against "
            f"NovaCloud production readiness checklists before deployment.\n"
        )
        (CORPUS_DIR / f"{doc_id}.md").write_text(content, encoding="utf-8")
        docs_manifest.append({"doc_id": doc_id, "title": title, "team": team})
        eval_items.append(
            {
                "id": f"q_{doc_id}",
                "question": question,
                "answerable": True,
                "expected_doc_id": doc_id,
                "expected_answer": expected_ans,
                "key_terms": key_terms,
            }
        )

    # 2. Generate 88 additional realistic docs -> total 120 docs in corpus
    regions = ["us-east-1", "us-west-2", "eu-west-1", "eu-central-1", "ap-south-1", "ap-southeast-1"]
    services = [
        "billing-api", "auth-token-svc", "search-ranker", "feature-ingestor", "doc-parser",
        "email-dispatcher", "audit-ledger", "quota-enforcer", "media-transcoder", "vector-sync",
        "model-router", "eval-runner", "cache-warmer", "webhook-relay", "metrics-proxy",
    ]
    doc_num = len(CORE_SPECS) + 1
    while doc_num <= 120:
        t_idx = (doc_num - 1) % len(DOMAIN_TEMPLATES)
        title_base, team, tmpl = DOMAIN_TEMPLATES[t_idx]
        region = regions[doc_num % len(regions)]
        svc = services[doc_num % len(services)]
        doc_id = f"doc_{doc_num:03d}"
        title = f"{title_base} — {svc} ({region})"
        body = tmpl.format(
            region=region,
            pop=f"pop-{region[:2]}-{doc_num % 9 + 1}",
            interval=10 + (doc_num % 4) * 5,
            idle=60 + (doc_num % 3) * 30,
            svc=svc,
            timeout=1500 + (doc_num % 5) * 500,
            lag=5000 + (doc_num % 6) * 2500,
            count=25 + (doc_num % 4) * 10,
            days=14 + (doc_num % 3) * 7,
        )
        content = (
            f"# {title}\n"
            f"Document ID: {doc_id} | Owning Team: {team} | Last Reviewed: 2026-10-18\n\n"
            f"## Guidelines\n{body}\n\n"
            f"## Verification\n"
            f"On-call engineers supporting {svc} in {region} must verify dashboard panels and "
            f"runbook links during quarterly game days.\n"
        )
        (CORPUS_DIR / f"{doc_id}.md").write_text(content, encoding="utf-8")
        docs_manifest.append({"doc_id": doc_id, "title": title, "team": team})
        doc_num += 1

    # 3. Add 10 unanswerable eval questions
    for u_id, question in UNANSWERABLE_QUESTIONS:
        eval_items.append(
            {
                "id": u_id,
                "question": question,
                "answerable": False,
                "expected_doc_id": None,
                "expected_answer": "INSUFFICIENT_CONTEXT",
                "key_terms": [],
            }
        )

    (EVAL_DIR / "eval_set.json").write_text(json.dumps(eval_items, indent=2), encoding="utf-8")
    print(f"Generated {len(docs_manifest)} documents in {CORPUS_DIR}")
    print(f"Generated {len(eval_items)} eval items (32 answerable + 10 unanswerable) in {EVAL_DIR}")


if __name__ == "__main__":
    main()
