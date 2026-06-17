// CloudWatch metrics: GET /api/metrics?metric=Invocations&hours=24
//   Returns a time-series for one SageMaker endpoint metric.

import { Router } from "express";
import { GetMetricStatisticsCommand } from "@aws-sdk/client-cloudwatch";
import { config } from "../config.js";
import { cwClient } from "../aws.js";

const router = Router();

const KNOWN = {
  Invocations:           { stat: "Sum",     unit: "Count" },
  ModelLatency:          { stat: "Average", unit: "Microseconds" },
  OverheadLatency:       { stat: "Average", unit: "Microseconds" },
  Invocation4XXErrors:   { stat: "Sum",     unit: "Count" },
  Invocation5XXErrors:   { stat: "Sum",     unit: "Count" },
  CPUUtilization:        { stat: "Average", unit: "Percent" },
  MemoryUtilization:     { stat: "Average", unit: "Percent" },
};

router.get("/", async (req, res) => {
  const metric = String(req.query.metric || "Invocations");
  const hours  = Math.max(1, Math.min(168, Number(req.query.hours || 24)));
  const k = KNOWN[metric];
  if (!k) return res.status(400).json({ error: `unknown metric ${metric}` });

  const end   = new Date();
  const start = new Date(end.getTime() - hours * 3600_000);
  // 1h buckets if window > 12h, else 5-minute
  const periodSec = hours > 12 ? 3600 : 300;

  const isEndpointMetric = ![ "CPUUtilization", "MemoryUtilization" ].includes(metric);
  const namespace = isEndpointMetric ? "AWS/SageMaker" : "/aws/sagemaker/Endpoints";
  const dims = [
    { Name: "EndpointName", Value: config.endpointName },
    { Name: "VariantName",  Value: "AllTraffic" },
  ];

  try {
    const r = await cwClient.send(new GetMetricStatisticsCommand({
      Namespace: namespace,
      MetricName: metric,
      Dimensions: dims,
      StartTime: start,
      EndTime: end,
      Period: periodSec,
      Statistics: [k.stat],
      Unit: k.unit,
    }));
    const points = (r.Datapoints || [])
      .sort((a, b) => a.Timestamp - b.Timestamp)
      .map(p => ({
        t: p.Timestamp,
        v: metric.includes("Latency") ? (p[k.stat] / 1000) : p[k.stat],   // -> ms
      }));
    res.json({ metric, stat: k.stat, hours, periodSec, unit: k.unit, points });
  } catch (err) {
    res.status(500).json({ error: err.name, message: err.message });
  }
});

export default router;
