# Project Guidelines

> Operational, coding, security and ops conventions used in this project.
> Every contributor and operator should skim this before making changes.

---

## 1. Repository conventions

### 1.1 Folder layout

| Folder | Owns |
|---|---|
| `app/server/` | Node.js Express backend for the Ops UI |
| `app/web/` | React (Vite) frontend |
| `bat/` | Numbered Windows batch scripts — operator entry points |
| `config/` | Single source of truth for runtime config (`config.yaml`) |
| `docker/` | Custom training image (optional path) |
| `docs/` | Markdown sources + generated PDFs |
| `infra/` | CloudFormation templates + IAM policy snippets |
| `manifests/` | SageMaker Ground-Truth manifests |
| `pipeline/` | SageMaker Pipelines definition + Lambda handler |
| `scripts/` | Python entry points for every step (CLI-style) |
| `test/`, `train/`, `valid/` | YOLO-formatted dataset folders |

### 1.2 Naming

| Domain | Convention | Example |
|---|---|---|
| AWS resources | lower kebab + suffix | `weld-defect-detection-1084505618147` |
| Python modules | `snake_case.py` | `train_via_processing.py` |
| JS/JSX files | `camelCase.js` / `PascalCase.jsx` | `aws.js`, `DashboardTab.jsx` |
| CFN stack names | `weld-<purpose>` | `weld-defect-base`, `weld-ops-app` |
| Endpoint name | `weld-defect-endpoint` (stable, never renamed) | — |
| Schedules | `weld-<verb>-<noun>` | `weld-ec2-start`, `weld-ec2-stop` |

### 1.3 Idempotency

Every script must be **safe to re-run**:

- CFN scripts use the `.cfn-suffix` to reuse the same physical resource
  names. Never hard-code names that could collide on a re-run.
- S3 uploads use `aws s3 sync` (skip-if-equal), not `cp`.
- Endpoint deploy uses `CreateOrUpdate` semantics; if the
  ServerlessConfig changes from a provisioned past, falls back to
  delete-then-create with the same name.
- Lambda / EventBridge / IAM creations check for `EntityAlreadyExists`
  and continue.

---

## 2. Python coding standards

### 2.1 Style

- Python 3.11+, type hints encouraged on public functions
- Format with `black` (line length 88), import-sort with `isort`
- No `print` for production code — use `logging` with a per-module logger
- Top-of-file docstring explains what the module does and how to run it

### 2.2 Layering

- `scripts/` files are **CLI entry points**. They use `argparse`, read
  config from `config/config.yaml`, and call into reusable helpers.
- `scripts/aws_helpers.py`, `yolo_helpers.py`, `utils.py` host the
  reusable functions. **Never** put `boto3` calls directly in `train.py`
  or other model code; route them through helpers so unit tests can mock.
- `pipeline/` defines the SageMaker Pipeline; the lambda handler is
  separate from the pipeline definition so they can deploy independently.

### 2.3 Dependencies

- One requirements file per concern:
  - `scripts/requirements.txt` — driver scripts (boto3, click, …)
  - `scripts/requirements-training.txt` — heavy ML deps (ultralytics,
    torch) — only installed inside the training container
  - `scripts/requirements-inference.txt` — minimal runtime for the
    endpoint container
  - `docker/requirements.txt` — pinned for the Docker image
- Pin only what we directly import. Let transitive deps float so security
  patches flow in.

### 2.4 Error handling

- Never silently swallow an exception. Either re-raise with context or
  log at WARNING+.
- For AWS calls, catch `botocore.exceptions.ClientError` only when you
  know the exact `Code` you want to tolerate; let everything else bubble.
- All long-running scripts must emit progress (use `scripts/progress.py`
  helper) so the operator can tell they're not hung.

---

## 3. JavaScript / React standards

### 3.1 Backend (Express)

- ESM modules (`type: "module"` in `package.json`)
- Routes live in `app/server/src/routes/<noun>.js` — one router per noun
- Mount them in `app/server/src/index.js` with the matching `/api/<noun>`
  prefix
- AWS SDK v3 only (`@aws-sdk/client-…`). Never the v2 monolith.
- All AWS clients are created in `app/server/src/aws.js` with the same
  default region; routes import named clients (`sm`, `s3`, `cw`, `ce`).
- Never read AWS credentials from env vars at runtime — use the EC2
  instance profile in prod, your CLI profile in dev.

### 3.2 Frontend (React)

- Functional components + hooks only, no class components
- All API calls go through `app/web/src/api.js` — one thin wrapper per
  endpoint, returns parsed JSON
- Lucide icons (`lucide-react`) for all iconography (consistent look)
- Styling: hand-written CSS variables in `app/web/src/styles.css` —
  resist adding a CSS-in-JS dep
- No global state library (no Redux / Zustand). Local `useState` per tab
  is enough for this size of app.

### 3.3 Build

```text
cd app/web && npm run build
```

Produces `app/web/dist/` which the Express server static-serves at
`/` in production. Hot-reload bundler ships this folder.

---

## 4. Security guidelines

| Rule | Why | Where enforced |
|---|---|---|
| No static AWS keys in code or `.env` committed to git | Leakage = full account takeover | `.gitignore` excludes `.env`; EC2 uses IAM role |
| S3 bucket = SSE-KMS, public access **fully blocked** | Defence in depth | `infra/cloudformation.yaml` `S3BucketPolicy` |
| Basic Auth password in SSM SecureString (KMS-encrypted) | No plaintext secrets on disk | `scripts/deploy_app.py` `_store_basic_auth_pass` |
| IAM role scoped to one bucket prefix + one endpoint | Blast radius if instance compromised | `infra/iam_policy.json` |
| HTTPS-only edge | Browsers and corp proxies | CloudFront viewer policy = `redirect-to-https` |
| Constant-time auth comparison | Avoid timing attack | `crypto.timingSafeEqual` in `app/server/src/index.js` |
| 30% capture sampling, not 100% | PII / cost | `scripts/deploy_from_pt.py` `_capture_config` |
| Endpoint logs retention = 7 days | Cost + log-bloat | Enabled by `enable_monitoring.py` |
| Capture bucket prefix encrypted with the same KMS key | Encrypt-at-rest end-to-end | Bucket policy |
| Region pinned in every script | Avoid leaking into wrong region (default CLI is often ap-south-1) | Every boto3 client passes `region_name="us-east-1"` |

### 4.1 Secrets rotation

- Basic Auth password — regenerate at any time with
  `python -m scripts.deploy_app --rotate-basic-auth` (writes a new
  password to SSM, the next operator login will need it).
- KMS key — auto-rotated yearly (`EnableKeyRotation=true` in CFN).
- IAM access keys — **don't create any**. Everything uses instance
  profiles or SSO.

### 4.2 What to do if a credential leaks

1. Immediately revoke the credential in IAM Console
2. Rotate the bucket KMS key (`aws kms schedule-key-deletion` for the
   old, generate a new one, update CFN to reference the new key)
3. Re-encrypt the existing bucket objects:
   `aws s3 cp s3://bucket s3://bucket --recursive --sse aws:kms --sse-kms-key-id <new>`
4. Audit CloudTrail for the period the key was active

---

## 5. Operational guidelines

### 5.1 Daily

- Open the Ops UI → **Dashboard** tab. Green dots everywhere means
  nothing to do. Red dot on **Endpoint** → click through and check the
  alarm history.
- Use **Cost** tab once a week to confirm spend is under $20 / month.

### 5.2 Weekly

- **Drift** tab: review the per-class confidence histogram. If the mean
  confidence on a class drops > 10% week-over-week, schedule a retrain
  with extra labelled samples for that class.
- **Capture** tab: spot-check 5 random captures for obvious mis-labels
  the model is making.

### 5.3 Monthly

- Rotate the Basic Auth password
- Review CloudWatch alarms — if any alarm has fired in the last 30 days,
  add a runbook note in this doc under § 8
- Check AWS credit balance — if < 30 days remaining at current burn,
  raise an internal request for a refresh

### 5.4 When you retrain

1. `python -m scripts.train_via_processing --epochs 50 --wait`
2. Wait for completion, note the new job name
3. Eyeball `metrics.json` — only deploy if `mAP@50` is **not worse** than
   the current production model (see § 6 below for the current value)
4. `python -m scripts.deploy_from_pt --job-name <new-job>`
5. Smoke-test from the UI → **Inference** tab with 3 known images
6. Watch the **Endpoint** tab for 24 h — if `Invocation5XXErrors` stays
   at 0, you're good
7. Tag the model in S3 (`current_prod=true`) for traceability

### 5.5 Rollback

If a deploy goes bad:

```text
python -m scripts.deploy_from_pt --rollback
```

This finds the previous model.tar.gz in `s3://.../models/` (by
LastModified timestamp), recreates the EndpointConfig and reapplies it.
Takes ~3 minutes.

---

## 6. Quality bar for model versions

A model is **production-ready** only if:

| Check | Threshold |
|---|---|
| `mAP@50` on the held-out test set | ≥ 0.50 |
| `mAP@50-95` | ≥ 0.25 |
| Worst-class recall | ≥ 0.45 (no class is systematically missed) |
| Cold-start latency | < 8 s |
| Warm latency p95 | < 5 s |
| Smoke test on 3 known-good + 3 known-bad images | All correct |

Record the values in `metrics.json` and link the job name in the commit
message: `deploy: <job-name>  mAP@50=0.537  warm=3.44s`.

---

## 7. Cost guidelines

| Hard ceiling | Action |
|---|---|
| > $30 / month | Investigate immediately — check Cost Explorer per-service |
| > $50 / month | Auto-disable the Ops UI EC2 (see runbook) until resolved |
| > $80 / month | Page the on-call (when SNS topics are wired) |

Cheap defaults baked in:

- Endpoint = **Serverless** (zero idle cost)
- EC2 = **t3.micro** (free-tier)
- EC2 schedule: **11am-11pm Asia/Kolkata only** (12 h / day instead of 24)
- Data capture = **30% sampling** (caps S3 growth)
- Cost Explorer queries = **cached 60 s** in the Express layer

---

## 8. Runbook excerpts (links into ARCHITECTURE.pdf § 16)

| Scenario | Quick action |
|---|---|
| Endpoint stuck in `Updating` > 15 min | `aws sagemaker describe-endpoint` → check `FailureReason` |
| Ops UI 502 from CloudFront | SSH (SSM) into EC2 → `systemctl status weld-ops.service` → restart |
| Bucket size growing fast | `aws s3 ls --recursive --summarize` per prefix; usually capture is the culprit — drop the lifecycle to 14 days |
| Stuck CFN stack | `aws cloudformation continue-update-rollback --stack-name weld-defect-base` or delete & redeploy |
| Hot-reload broke the app | Roll back: `ssm send-command 'mv /opt/weld-app.old /opt/weld-app && systemctl restart weld-ops'` |

Full runbook is in `ARCHITECTURE.pdf` § 16.

---

## 9. Documentation guidelines

- All long-form docs live in `docs/*.md`
- Generate PDFs with `bat\10_pdf.bat` (renders every `*.md` into
  matching `*.pdf` via `docs/_md2pdf.py`)
- Architecture diagrams: Mermaid inside the markdown. The PDF renderer
  falls back to a styled placeholder; viewers open the markdown in
  VS Code to see the live diagram.
- Every doc has a single owner — listed in the front-matter:

  > **Owner**: \<name\> · **Last reviewed**: YYYY-MM-DD

- A doc is **stale** if `Last reviewed` is > 6 months old. Re-review and
  bump the date even if nothing changed (so we can prove someone looked).

---

## 10. Adding a new feature — checklist

Before merging a change:

- [ ] Code follows the style above (black + prettier where applicable)
- [ ] Unit-testable helpers are extracted (not buried in scripts)
- [ ] New AWS resource? Add it to `infra/cloudformation.yaml`, not
      out-of-band CLI calls
- [ ] New env var? Document it in `bat/_common.bat` and in
      `docs/ARCHITECTURE.md` § 3
- [ ] New API route? Bump the README and add a wrapper in
      `app/web/src/api.js`
- [ ] If user-facing — screenshot in the PR description
- [ ] Cost impact estimated (even rough — "+ $2 / month for X")
- [ ] Smoke-tested against the live endpoint (`Inference` tab)
- [ ] Pushed via `python -m scripts.hot_reload_app` (or full re-deploy
      for backend-schema changes)

---

## 11. Anti-patterns (don't do these)

- Hard-coding bucket / endpoint / account in Python or JS — read from
  config or env
- Adding a new IAM permission to the EC2 role without scoping it to the
  project bucket / endpoint
- Storing model weights in git (use S3)
- Publishing the bucket public for "ease of access" (use a presigned URL
  with 1-hour expiry from the Ops UI)
- Skipping `--wait` on training so the script returns immediately — you
  lose the log tail
- Disabling CloudWatch alarms because they "are noisy" — fix the noise
  first
- Copy-pasting AWS CLI output as JSON — always use the SDK so the
  envelope structure is typed

---

## 12. Contact / ownership

| Surface | Owner |
|---|---|
| Model & training | ML lead |
| AWS infrastructure | Cloud lead |
| Ops UI | Frontend lead |
| Documentation | Whoever made the latest change |
| Incident escalation | (SNS topic to be configured — placeholder today) |

When in doubt, check the git log for who last touched a file — that
person is the de-facto owner.
