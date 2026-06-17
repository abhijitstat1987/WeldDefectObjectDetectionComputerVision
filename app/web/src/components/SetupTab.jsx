import React, { useState } from "react";
import { Copy, CheckCircle2, BookOpen, Terminal as TerminalIcon } from "lucide-react";
import DocDownloadCard from "./DocDownloadCard.jsx";

function Cmd({ children }) {
  const [copied, setCopied] = useState(false);
  return (
    <div style={{ position: "relative", marginTop: 6 }}>
      <pre>{children}</pre>
      <button className="ghost" style={{ position: "absolute", top: 8, right: 8, padding: "3px 8px", fontSize: 11 }}
              onClick={() => { navigator.clipboard.writeText(children); setCopied(true); setTimeout(() => setCopied(false), 1200); }}>
        {copied ? <CheckCircle2 size={11} color="var(--good)" /> : <Copy size={11} />}
        {copied ? "Copied" : "Copy"}
      </button>
    </div>
  );
}

const STEPS = [
  {
    title: "Provision the base AWS resources",
    body: "S3 bucket (KMS-encrypted), ECR repo, IAM roles, Lambda hooks. Idempotent CloudFormation stack.",
    cmd:  "python -m scripts.bootstrap_aws",
  },
  {
    title: "Upload the dataset to S3",
    body: "Uploads the train/valid/test folders under the raw/ prefix.",
    cmd:  "python -m scripts.upload_dataset",
  },
  {
    title: "Train YOLOv8 on SageMaker Processing",
    body: "Launches a Processing job (cheaper than SageMaker Training for short YOLO runs) on ml.t3.xlarge. Writes best.pt, metrics.json and now results.csv to outputs/processing-trained/<job>/.",
    cmd:  "python -m scripts.train_via_processing --epochs 30 --instance ml.t3.xlarge --wait",
  },
  {
    title: "Deploy the model to a real-time endpoint",
    body: "Packages best.pt → model.tar.gz, registers a SageMaker Model + EndpointConfig with 30% data capture, then either creates or updates weld-defect-endpoint.",
    cmd:  "python -m scripts.deploy_from_pt --job-name <weld-train-proc-…> --enable-capture",
  },
  {
    title: "Enable monitoring (alarms + Cost Explorer)",
    body: "Creates three CloudWatch alarms (5xx, 4xx, latency) and turns on Cost Explorer daily granularity.",
    cmd:  "python -m scripts.enable_monitoring",
  },
  {
    title: "Deploy the Ops app to EC2",
    body: "Stands up a t3.micro behind nginx with the React + Express bundle. Outputs the EIP and Basic-Auth credentials.",
    cmd:  "python -m scripts.deploy_app",
  },
  {
    title: "Put CloudFront in front (HTTPS + corporate-proxy friendly)",
    body: "Creates a CloudFront distribution that fronts the EC2 origin with TLS. Useful when corporate proxies block raw EIPs.",
    cmd:  "python -m scripts.add_cloudfront",
  },
  {
    title: "Hot-reload app changes",
    body: "Bundles the local app/ tree, uploads to S3, and SSM-RunCommand swaps /opt/weld-app + restarts the systemd unit in ~10 seconds.",
    cmd:  "python -m scripts.hot_reload_app",
  },
];

export default function SetupTab() {
  return (
    <>
      <DocDownloadCard
        title="Download project documentation"
      />

      <div className="card">
        <h2><BookOpen size={13} /> Repro from scratch in 8 commands</h2>
        <p className="muted" style={{ fontSize: 13 }}>
          Each step is independent and idempotent. Run them in order on a workstation with AWS credentials
          (<code className="inline">aws configure</code>) and Python 3.11+.
        </p>

        {STEPS.map((s, i) => (
          <div className="step" key={i}>
            <div className="num">{i + 1}</div>
            <div className="body">
              <h4>{s.title}</h4>
              <p>{s.body}</p>
              <Cmd>{s.cmd}</Cmd>
            </div>
          </div>
        ))}
      </div>

      <div className="grid grid-2">
        <div className="card">
          <h2><TerminalIcon size={13} /> Day-2 commands</h2>
          <p className="muted" style={{ fontSize: 13 }}>Useful operational shortcuts.</p>
          <h4 style={{ fontSize: 13, marginTop: 14 }}>Re-train with more epochs</h4>
          <Cmd>python -m scripts.train_via_processing --epochs 50 --instance ml.t3.xlarge --wait</Cmd>
          <h4 style={{ fontSize: 13, marginTop: 14 }}>Roll out a new checkpoint</h4>
          <Cmd>python -m scripts.deploy_from_pt --job-name &lt;job-name&gt; --enable-capture</Cmd>
          <h4 style={{ fontSize: 13, marginTop: 14 }}>Tear everything down</h4>
          <Cmd>python -m scripts.cleanup</Cmd>
        </div>

        <div className="card">
          <h2>Free-tier guardrails</h2>
          <ul style={{ paddingLeft: 18, color: "var(--muted)", lineHeight: 1.85, fontSize: 13 }}>
            <li>Endpoint instance: <code className="inline">ml.t2.medium</code> (~$0.056/hr).</li>
            <li>Training instance: <code className="inline">ml.t3.xlarge</code>, ~5 min for 30 epochs on this dataset.</li>
            <li>App host: <code className="inline">t3.micro</code> (free-tier).</li>
            <li>Capture sampling: 30% — caps S3 growth.</li>
            <li>CloudWatch alarms: 3 only (well under the free-tier 10).</li>
            <li>Cost Explorer queries: cached per request to avoid the $0.01/call charge.</li>
          </ul>
        </div>
      </div>

      <div className="card">
        <h2>Connect from a corporate network</h2>
        <p className="muted" style={{ fontSize: 13 }}>
          Most corporate proxies block raw EC2 IPs but allow <code className="inline">*.cloudfront.net</code>. The CloudFront
          URL printed by <code className="inline">add_cloudfront.py</code> is what to share with reviewers. The Basic-Auth
          username / password are stored in SSM Parameter Store:
        </p>
        <Cmd>{`aws ssm get-parameter --name /weld-defect/ops-app/basic-auth-pass --with-decryption --query Parameter.Value --output text`}</Cmd>
      </div>
    </>
  );
}
