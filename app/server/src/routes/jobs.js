// Jobs route: GET /api/jobs
// Lists recent SageMaker Processing jobs whose name starts with
// "weld-train-proc-" (our free-tier training-via-processing convention).
// Also includes any standard Training jobs once that path is unlocked.
import { Router } from "express";
import {
  ListProcessingJobsCommand,
  DescribeProcessingJobCommand,
  ListTrainingJobsCommand,
} from "@aws-sdk/client-sagemaker";

import { smClient } from "../aws.js";

const router = Router();

// Rough on-demand $/hr for the instances we use on the free-tier path.
const PRICE_PER_HOUR = {
  "ml.t3.medium":  0.05,
  "ml.t3.large":   0.10,
  "ml.t3.xlarge":  0.166,
  "ml.m5.large":   0.115,
  "ml.m5.xlarge":  0.23,
  "ml.g4dn.xlarge": 0.736,
  "ml.t2.medium":  0.056,
};

function estimateCost(instance, start, end) {
  const rate = PRICE_PER_HOUR[instance];
  if (!rate || !start || !end) return null;
  const hrs = (end.getTime() - start.getTime()) / 3_600_000;
  return Math.round(rate * hrs * 10000) / 10000;
}

router.get("/", async (req, res) => {
  const limit = Math.min(parseInt(req.query.limit || "10", 10), 50);
  try {
    const list = await smClient.send(new ListProcessingJobsCommand({
      NameContains: "weld-train-proc",
      SortBy: "CreationTime",
      SortOrder: "Descending",
      MaxResults: limit,
    }));
    const summaries = list.ProcessingJobSummaries || [];
    const details = await Promise.all(summaries.map(s =>
      smClient.send(new DescribeProcessingJobCommand({ ProcessingJobName: s.ProcessingJobName }))
    ));
    const jobs = details.map(d => {
      const instance = d.ProcessingResources?.ClusterConfig?.InstanceType;
      const start = d.ProcessingStartTime || d.CreationTime;
      const end   = d.ProcessingEndTime   || new Date();
      const cost  = estimateCost(instance, start, end);
      return {
        kind:       "processing",
        name:       d.ProcessingJobName,
        status:     d.ProcessingJobStatus,
        reason:     d.FailureReason || null,
        instance,
        createdAt:  d.CreationTime,
        startedAt:  d.ProcessingStartTime,
        endedAt:    d.ProcessingEndTime,
        durationSec: start && end ? Math.round((end.getTime() - start.getTime()) / 1000) : null,
        costUsdEstimate: cost,
      };
    });

    // Also include real training jobs if the customer ever flips to that path.
    let trainingJobs = [];
    try {
      const tj = await smClient.send(new ListTrainingJobsCommand({
        NameContains: "weld", SortBy: "CreationTime",
        SortOrder: "Descending", MaxResults: 5,
      }));
      trainingJobs = (tj.TrainingJobSummaries || []).map(t => ({
        kind:      "training",
        name:      t.TrainingJobName,
        status:    t.TrainingJobStatus,
        createdAt: t.CreationTime,
        endedAt:   t.TrainingEndTime,
      }));
    } catch { /* ignore -- no training-job perms or none exist */ }

    res.json({ jobs, trainingJobs });
  } catch (err) {
    res.status(500).json({ error: err.name, message: err.message });
  }
});

export default router;
