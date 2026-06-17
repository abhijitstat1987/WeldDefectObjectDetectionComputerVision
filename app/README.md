# Weld-Defect Ops UI

Local browser UI to drive the deployed SageMaker endpoint and watch every moving part of the system.

## Architecture

```
 Browser (React @ http://localhost:5173)
        |  fetch /api/*   (Vite dev-proxy)
        v
 Express backend (http://localhost:5174)
        |  AWS SDK v3      (uses your shared credentials)
        v
 AWS account 604360241570 / us-east-1
   - SageMaker Runtime  -> InvokeEndpoint        (Inference tab)
   - CloudWatch         -> GetMetricData, DescribeAlarms (Health, Drift)
   - S3                 -> ListObjectsV2, GetObject     (Capture, Drift)
   - SageMaker          -> ListProcessingJobs, ...     (Jobs)
   - Cost Explorer      -> GetCostAndUsage             (Cost)
```

## Run it

```powershell
.\bat\13_run_app.bat
```

That installs npm dependencies on the first run, then opens two console windows: one for the backend (`:5174`) and one for the frontend dev server (`:5173`). Open <http://localhost:5173> in your browser.

## Tabs

| Tab               | Purpose |
| ----------------- | ------- |
| Inference         | Upload a JPEG/PNG, see latency + bounding-box overlay + raw JSON. |
| Endpoint Health   | Status, instance type, data-capture state, CloudWatch alarms, 6 live metric charts. |
| Data Capture      | Counts/sizes of capture files in S3, per-day chart, inspect a sample record. |
| Model Drift       | Per-hour mean top-1 confidence + detection count from captured outputs, plus a tail-vs-head drift signal. |
| Training Jobs     | Recent `weld-train-proc-*` processing jobs with status/duration/estimated cost. |
| Cost              | Cost-Explorer breakdown of SageMaker spend by usage-type (7/14/30/90 days). |

## Layout

```
app/
  server/    Express + AWS SDK v3 backend
    src/
      index.js
      config.js   (reads ../../config/config.yaml + ../../.env)
      aws.js
      routes/
        inference.js   POST /api/inference  (multipart "image")
        health.js      GET  /api/health?hours=24
        capture.js     GET  /api/capture[ ?sample=<key> ]
        jobs.js        GET  /api/jobs?limit=20
        cost.js        GET  /api/cost?days=7
        drift.js       GET  /api/drift?maxFiles=50
  web/       React + Vite + recharts frontend
    src/
      App.jsx
      api.js
      components/
        InferenceTab.jsx
        HealthTab.jsx
        CaptureTab.jsx
        DriftTab.jsx
        JobsTab.jsx
        CostTab.jsx
      styles.css
```

## Required IAM permissions

The local user (default profile) must have:

- `sagemaker:InvokeEndpoint`, `DescribeEndpoint`, `DescribeEndpointConfig`,
  `ListProcessingJobs`, `DescribeProcessingJob`, `ListTrainingJobs`
- `cloudwatch:GetMetricData`, `DescribeAlarms`
- `s3:ListBucket`, `s3:GetObject` on the project bucket
- `ce:GetCostAndUsage` (Cost Explorer must also be enabled in Billing console)

If Cost Explorer isn't enabled the Cost tab will show a hint; everything else still works.
