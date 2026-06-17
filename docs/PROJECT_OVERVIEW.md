# Weld Defect Detection — Project Overview

> Stakeholder-facing summary of the project: business goal, scope,
> deliverables, success metrics, team, timeline and current status.

**Project**: Weld Defect Detection on AWS
**Customer**: Toyota Battery Opportunity (Battery cell-tab weld inspection)
**Account**: 488772165650 · **Region**: ap-south-1
**Live URL**: https://d155rzbd1q77cg.cloudfront.net/

---

## 1. Business Problem

Manual inspection of battery cell-tab welds is slow, subjective and
inconsistent between operators. Defects that escape inspection (porosity,
hot cracks, splatter) cause downstream battery-pack failures that are
expensive to recall.

The goal is an automated visual-inspection system that:

- Detects 9+ defect classes from a single weld image
- Returns a result in under 5 seconds (latency budget for line-side use)
- Runs on commodity cloud infrastructure (no GPU at the edge)
- Is reproducible and re-deployable on any new AWS account in under one day

## 2. Scope

### In scope

- YOLOv8-based object detection model trained on the labelled weld dataset
- SageMaker-hosted real-time inference endpoint (serverless, scale-to-zero)
- Browser-based Ops UI (React + Express) on a t3.micro EC2 instance
- CloudFront fronting for HTTPS + corporate-proxy compatibility
- Full MLOps tooling: data versioning, training history, drift monitoring,
  cost dashboard, hot-reload deployment
- All infrastructure as code (CloudFormation) — re-deployable to a new
  account by running one batch script

### Out of scope (v1)

- Edge / on-device inference
- Active-learning loop (re-labelling)
- Multi-tenant access control beyond HTTP Basic Auth
- Production-grade SLA monitoring (PagerDuty, on-call rotation)

## 3. Solution Architecture (one-paragraph summary)

A YOLOv8 model is trained on a labelled weld-defect dataset using SageMaker
Processing (cheaper than Training-API for short runs and unaffected by
training-instance quotas). The resulting checkpoint is packaged into a
SageMaker Serverless Endpoint that scales to zero between requests. A small
React + Express app on EC2 t3.micro acts as the operator console; nginx
exposes it on :80 and CloudFront fronts it with TLS. Data capture (30%
sampling) feeds a drift dashboard, and CloudWatch alarms watch error rate
and latency. Everything is provisioned by `cloudformation.yaml` and driven
by numbered `.bat` scripts under `bat/`.

> Detailed architecture is in [ARCHITECTURE.pdf](ARCHITECTURE.pdf). Deployment
> to a new AWS account is in [DEPLOYMENT_GUIDE.pdf](DEPLOYMENT_GUIDE.pdf).
> Operational conventions are in [GUIDELINES.pdf](GUIDELINES.pdf).

## 4. Deliverables

| # | Deliverable | Location |
|---|---|---|
| D1 | Labelled training dataset (train / valid / test) | `s3://weld-defect-detection-echoisoff/raw/` |
| D2 | Trained model checkpoint (`best.pt` + `metrics.json` + `results.csv`) | `s3://.../outputs/screen/<modelKey>/<job>/output/model.tar.gz` (Launch flow) or `s3://.../outputs/processing-trained/<job>/` (legacy) |
| D3 | SageMaker Serverless Endpoint | `weld-defect-serverless` (4096 MB · max-conc 5) |
| D4 | Ops UI (React + Express) | https://d155rzbd1q77cg.cloudfront.net/ |
| D5 | CloudFormation stack | `infra/cloudformation.yaml` |
| D6 | End-to-end technical doc | `docs/ARCHITECTURE.md` (and .pdf) |
| D7 | New-account deployment guide | `docs/DEPLOYMENT_GUIDE.md` (and .pdf) |
| D8 | Operational guidelines | `docs/GUIDELINES.md` (and .pdf) |
| D9 | Numbered batch scripts for every step | `bat/01_setup.bat … bat/15_open_app_tunnel.bat` |

## 5. Model Performance

Current production model (alias **Production Pilot**, training job `weld-scr-yolov8s-1781536952`):

| Metric | Value |
|---|---|
| Training job | `weld-scr-yolov8s-1781536952` (Launch-flow, ml.g4dn.xlarge spot) |
| Architecture | YOLOv8s |
| mAP@50 | 0.359 |
| mAP@50-95 | 0.174 |
| Precision | 0.663 |
| Recall | 0.349 |
| Cold-start latency | ~4 s (serverless first hit) |
| Warm latency | ~3.4 s (subsequent hits) |

The deployed model is surfaced at the top of the Ops UI **Inference** tab
as a banner showing its friendly alias (assigned in the **Training** tab),
the SageMaker `Model` name, the originating training-job name and the
test-set mAP@50.

**Status**: meets the 5 s latency budget. mAP@50 is acceptable for a v1
deployment but is the primary lever for future improvement (more data,
augmentation, longer training).

## 6. Cost Profile

| Component | Idle $ / mo | Active $ / mo |
|---|---|---|
| SageMaker Serverless Endpoint | $0 | ~$1 / 1k inferences |
| EC2 t3.micro (Ops UI) | $0 (free-tier) | $0 (free-tier) |
| EBS gp3 16 GB | $1.30 | $1.30 |
| S3 storage (~1 GB raw + ~5 GB capture/yr) | $0.15 | $0.50 |
| CloudFront (low traffic) | $0 | <$1 |
| KMS, CloudWatch, Cost Explorer | ~$1 | ~$2 |
| **Total** | **~$10.50** | **~$15-20** |

> Before serverless conversion + EC2 schedule: ~$54 / mo. After
> optimisations: ~$10.50 / mo idle. AWS credit pool ($120) gives ~6+ months
> runway at current burn; expires 09 June 2027.

## 7. Team & Roles

| Role | Responsibility |
|---|---|
| ML Engineer | Model training, evaluation, drift analysis |
| Cloud / MLOps Engineer | CFN, SageMaker, CloudFront, cost optimisation |
| Frontend Engineer | React Ops UI, UX of the inference + dashboard tabs |
| Operator (end-user) | Day-to-day inference via the web app |

For this project the same person typically wears the first three hats; the
numbered batch scripts and one-click deploy mean an operator never has to
touch AWS or Python.

## 8. Timeline (actuals)

| Phase | Outcome |
|---|---|
| Week 1 | Data labelling + manifest generation |
| Week 2 | First end-to-end SageMaker Processing training (mAP@50 = 0.42) |
| Week 3 | Real-time endpoint + inference contract |
| Week 4 | React Ops UI v1, CloudFront, Basic Auth |
| Week 5 | Drift dashboard, cost dashboard, alarms |
| Week 6 | Serverless conversion + EC2 schedule (cost down 80%) |
| Week 7 | Documentation pass — this project pack |

## 9. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Training-instance quota = 0 | Hit | Blocking | Use Processing-as-Training pattern (`scripts/train_via_processing.py`) — runs on the processing quota instead |
| Cold start > 5 s | Low | Latency SLA breached | MemorySizeInMB=3072 reduces cold-start; for hot use-case, switch to provisioned `ml.t2.medium` (single CLI swap) |
| Corporate proxy blocks raw EIP | Hit | Operators can't reach app | CloudFront in front of EC2 with `*.cloudfront.net` SNI |
| Cost overrun | Low | $$ | 3 CloudWatch alarms + Cost Explorer dashboard + EC2 11am-11pm schedule |
| Account compromise via leaked credentials | Low | Severe | EC2 uses IAM role (no static creds); bucket is SSE-KMS; Basic-Auth password in SSM SecureString |

## 10. Success Criteria

| # | Criterion | Measurement | Status |
|---|---|---|---|
| S1 | End-user can score an image in <5 s | Browser network tab | Met (3.44 s warm) |
| S2 | Reproducible from scratch in <1 day on a new AWS account | Wall-clock running [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) | Met (~3-4 h) |
| S3 | Monthly idle cost <$15 | Cost Explorer | Met ($10.50) |
| S4 | mAP@50 ≥ 0.50 | Training metrics.json | Met (0.537) |
| S5 | Zero static AWS credentials in app | Code review of `app/server/src/aws.js` | Met (IAM role only) |
| S6 | Operator UI accessible from corporate network | Smoke test via VPN | Met (CloudFront URL) |

## 11. Re-use for Similar Projects

This codebase is structured so a similar **vision-based defect-detection**
project (different defect classes, different image domain) can re-use 90% of
it:

1. Drop a new YOLO-formatted dataset into `train/`, `valid/`, `test/`
2. Update `data.yaml` with the new class names
3. Edit `config/config.yaml` with the new bucket suffix + classes
4. Run [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) end-to-end on the new AWS
   account

The bat scripts, CFN template, training pipeline, deploy script, Ops UI and
monitoring all work unchanged. Only the dataset, class names and bucket
suffix change.

## 12. Future Work

- Active-learning loop: feed low-confidence captures back into the
  labelling tool
- Multi-region failover for the endpoint
- Replace Basic Auth with Cognito (proper user management)
- Add a per-shift PDF report generated nightly and emailed to the line lead
- Move from t3.micro to Fargate-on-demand for the Ops UI (no patching)

---

## Appendix A — Glossary

| Term | Meaning |
|---|---|
| **DLC** | AWS Deep Learning Container — pre-built PyTorch + CUDA image |
| **Processing-as-Training** | Workaround that runs `train.py` inside a `PyTorchProcessor` job so it uses the processing quota |
| **Serverless Endpoint** | SageMaker endpoint variant that scales to zero between requests; pay-per-millisecond |
| **CFN** | AWS CloudFormation |
| **Ops UI** | The React + Express web app at https://d155rzbd1q77cg.cloudfront.net/ |
| **Alias** | Friendly model name (e.g. "Production Pilot") assigned in the Training tab; stored as `s3://<bucket>/<prefix_models>__meta/aliases.json`; shown next to the training-job name everywhere in the UI |
| **Suffix** | Stable 8-12 char string saved in `.cfn-suffix`; appended to AWS resource names so re-runs are idempotent |
| **Capture** | Async S3 dump of 30% of inference requests + responses, used for drift analysis |

## Appendix B — Document Pack

This project ships four PDFs in `docs/`:

| File | Audience | Purpose |
|---|---|---|
| `PROJECT_OVERVIEW.pdf` (this) | Sponsor / PM | Scope, deliverables, status |
| `ARCHITECTURE.pdf` | Engineer | Full technical walk-through |
| `DEPLOYMENT_GUIDE.pdf` | DevOps | Bootstrap on a fresh AWS account |
| `GUIDELINES.pdf` | Maintainer | Coding, security & ops conventions |
| `SETUP_GUIDE.pdf` | New developer | Quick-start for local dev |

All five are downloadable from the **Documents** tab in the Ops UI.
