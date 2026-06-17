// Health route: GET /api/health
// Returns:
//   endpoint   { status, instanceType, createdAt, lastModifiedAt }
//   alarms     [{ name, state, reason }]
//   metrics    { invocations[], modelLatencyMs[], errors4xx[], errors5xx[], cpuPct[] }
//              each is [{t: iso, v: number}]
import { Router } from "express";
import {
  DescribeEndpointCommand,
  DescribeEndpointConfigCommand,
  DescribeModelCommand,
  ListTagsCommand,
} from "@aws-sdk/client-sagemaker";
import {
  GetMetricDataCommand,
  DescribeAlarmsCommand,
} from "@aws-sdk/client-cloudwatch";

import { config } from "../config.js";
import { cwClient, smClient } from "../aws.js";
import { getAlias } from "./aliases.js";
import { fetchLogEvents, parseLastMetricsFromLogs } from "../lib/jobHistory.js";

const router = Router();

const HOUR = 60 * 60 * 1000;

function metricQuery(id, name, stat, dim) {
  return {
    Id: id,
    MetricStat: {
      Metric: { Namespace: "AWS/SageMaker", MetricName: name, Dimensions: dim },
      Period: 300,
      Stat:   stat,
    },
    ReturnData: true,
  };
}

router.get("/", async (req, res) => {
  const endpoint = config.endpointName;
  const hours = Math.min(Math.max(parseInt(req.query.hours || "24", 10), 1), 168);
  const end   = new Date();
  const start = new Date(end.getTime() - hours * HOUR);

  try {
    // --- endpoint description -----------------------------------------------
    const ep = await smClient.send(new DescribeEndpointCommand({ EndpointName: endpoint }));
    const epCfgName = ep.EndpointConfigName;
    const epCfg = await smClient.send(new DescribeEndpointConfigCommand({ EndpointConfigName: epCfgName }));
    const variant = epCfg.ProductionVariants?.[0];
    const dc = epCfg.DataCaptureConfig || null;

    // --- deployed model: name, modelKey, training job, alias, mAP50 --------
    let modelInfo = null;
    if (variant?.ModelName) {
      try {
        const md = await smClient.send(new DescribeModelCommand({ ModelName: variant.ModelName }));
        const tagsRes = await smClient.send(new ListTagsCommand({ ResourceArn: md.ModelArn })).catch(() => ({ Tags: [] }));
        const tags = Object.fromEntries((tagsRes.Tags || []).map(t => [t.Key, t.Value]));
        const trainingJobName = tags.TrainingJobName || null;
        const modelKey        = tags.ModelKey || md.PrimaryContainer?.Environment?.MODEL_KEY || null;
        const alias = trainingJobName ? await getAlias(trainingJobName).catch(() => null) : null;
        // Best-effort: fetch metrics from training-job log tail (cached upstream)
        let metrics = null;
        if (trainingJobName) {
          try {
            const events = await fetchLogEvents(trainingJobName, 400);
            const parsed = parseLastMetricsFromLogs(events);
            metrics = parsed?.metrics || null;
          } catch { /* swallow */ }
        }
        modelInfo = {
          name:            md.ModelName,
          modelKey,
          trainingJobName,
          alias,
          modelDataUrl:    md.PrimaryContainer?.ModelDataUrl || null,
          createdAt:       md.CreationTime || null,
          metrics,
        };
      } catch (e) {
        // Don't fail the whole /api/health response if the deployed Model
        // got replaced or IAM blocks DescribeModel — just log and return null.
        console.warn("[health] model lookup failed:", e?.name, e?.message);
      }
    }

    // --- alarms (the 3 created by enable_monitoring.py) ---------------------
    const alarmNames = [
      `${endpoint}-ModelLatencyHigh`,
      `${endpoint}-4XXErrors`,
      `${endpoint}-5XXErrors`,
    ];
    const alarmRes = await cwClient.send(new DescribeAlarmsCommand({ AlarmNames: alarmNames }));
    const alarms = (alarmRes.MetricAlarms || []).map(a => ({
      name:    a.AlarmName,
      state:   a.StateValue,
      reason:  a.StateReason,
      metric:  a.MetricName,
      updated: a.StateUpdatedTimestamp,
    }));

    // --- CloudWatch metric data ---------------------------------------------
    const dim = [
      { Name: "EndpointName", Value: endpoint },
      { Name: "VariantName",  Value: variant?.VariantName || "AllTraffic" },
    ];
    const invocationDim = [
      { Name: "EndpointName", Value: endpoint },
      { Name: "VariantName",  Value: variant?.VariantName || "AllTraffic" },
    ];

    const md = await cwClient.send(new GetMetricDataCommand({
      StartTime: start,
      EndTime:   end,
      ScanBy:    "TimestampAscending",
      MetricDataQueries: [
        metricQuery("inv",   "Invocations",          "Sum",     invocationDim),
        metricQuery("lat",   "ModelLatency",         "Average", dim),
        metricQuery("e4",    "Invocation4XXErrors",  "Sum",     invocationDim),
        metricQuery("e5",    "Invocation5XXErrors",  "Sum",     invocationDim),
        metricQuery("cpu",   "CPUUtilization",       "Average", dim),
        metricQuery("mem",   "MemoryUtilization",    "Average", dim),
      ],
    }));

    const series = {};
    for (const r of md.MetricDataResults || []) {
      series[r.Id] = (r.Timestamps || []).map((t, i) => ({
        t: t.toISOString(),
        v: r.Values?.[i] ?? null,
      }));
    }
    // ModelLatency comes back in microseconds. Convert to ms for readability.
    if (series.lat) series.lat = series.lat.map(p => ({ t: p.t, v: p.v == null ? null : p.v / 1000 }));

    res.json({
      endpoint: {
        name:           ep.EndpointName,
        arn:            ep.EndpointArn,
        status:         ep.EndpointStatus,
        instanceType:   variant?.InstanceType,
        instanceCount:  variant?.InitialInstanceCount,
        createdAt:      ep.CreationTime,
        lastModifiedAt: ep.LastModifiedTime,
        configName:     epCfgName,
        dataCapture:    dc ? {
          enabled:           dc.EnableCapture,
          destinationS3Uri:  dc.DestinationS3Uri,
          samplingPct:       dc.InitialSamplingPercentage,
        } : null,
      },
      model: modelInfo,
      alarms,
      window: { startTime: start.toISOString(), endTime: end.toISOString(), hours },
      metrics: {
        invocations:     series.inv || [],
        modelLatencyMs:  series.lat || [],
        errors4xx:       series.e4  || [],
        errors5xx:       series.e5  || [],
        cpuPct:          series.cpu || [],
        memPct:          series.mem || [],
      },
    });
  } catch (err) {
    res.status(500).json({ error: err.name, message: err.message });
  }
});

export default router;
