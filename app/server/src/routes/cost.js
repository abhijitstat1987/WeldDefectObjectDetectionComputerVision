// Cost route: GET /api/cost?days=7
// Calls Cost Explorer (pinned to us-east-1) and returns daily SageMaker spend
// broken down by USAGE_TYPE. Falls back gracefully if Cost Explorer isn't
// enabled on the account.
import { Router } from "express";
import { GetCostAndUsageCommand } from "@aws-sdk/client-cost-explorer";

import { ceClient } from "../aws.js";

const router = Router();

function isoDay(d) { return d.toISOString().slice(0, 10); }

router.get("/", async (req, res) => {
  const days = Math.min(Math.max(parseInt(req.query.days || "7", 10), 1), 90);
  const end   = new Date(); end.setUTCHours(0, 0, 0, 0); end.setUTCDate(end.getUTCDate() + 1);
  const start = new Date(end.getTime() - days * 86_400_000);

  try {
    const out = await ceClient.send(new GetCostAndUsageCommand({
      TimePeriod: { Start: isoDay(start), End: isoDay(end) },
      Granularity: "DAILY",
      Metrics: ["UnblendedCost"],
      Filter: { Dimensions: { Key: "SERVICE", Values: ["Amazon SageMaker"] } },
      GroupBy: [{ Type: "DIMENSION", Key: "USAGE_TYPE" }],
    }));

    const byDay = (out.ResultsByTime || []).map(rt => {
      const groups = (rt.Groups || []).map(g => ({
        usageType: g.Keys?.[0] || "(unknown)",
        amount:    parseFloat(g.Metrics?.UnblendedCost?.Amount || "0"),
        unit:      g.Metrics?.UnblendedCost?.Unit || "USD",
      })).filter(g => g.amount > 0);
      const total = groups.reduce((s, g) => s + g.amount, 0);
      return {
        date:   rt.TimePeriod?.Start,
        total:  Math.round(total * 10000) / 10000,
        groups: groups.sort((a, b) => b.amount - a.amount),
      };
    });

    const grandTotal = byDay.reduce((s, d) => s + d.total, 0);

    res.json({
      window: { start: isoDay(start), end: isoDay(end), days },
      service: "Amazon SageMaker",
      grandTotalUsd: Math.round(grandTotal * 10000) / 10000,
      byDay,
    });
  } catch (err) {
    // Cost Explorer needs to be enabled (and ce:GetCostAndUsage perm).
    res.status(503).json({
      error: err.name, message: err.message,
      hint:  "Cost Explorer may need to be enabled in the AWS Console, or the IAM role lacks ce:GetCostAndUsage.",
    });
  }
});

export default router;
