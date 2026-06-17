// aws.js -- one place to construct AWS SDK clients (uses the same credential
// chain as the AWS CLI: env vars, shared creds file, SSO, etc).
import { CloudWatchClient }       from "@aws-sdk/client-cloudwatch";
import { CloudWatchLogsClient }   from "@aws-sdk/client-cloudwatch-logs";
import { CostExplorerClient }     from "@aws-sdk/client-cost-explorer";
import { S3Client }               from "@aws-sdk/client-s3";
import { SageMakerClient }        from "@aws-sdk/client-sagemaker";
import { SageMakerRuntimeClient } from "@aws-sdk/client-sagemaker-runtime";

import { config } from "./config.js";

const opts = { region: config.region };
// Cost Explorer is only available in us-east-1 -- pin it explicitly.
const ceOpts = { region: "us-east-1" };

export const cwClient  = new CloudWatchClient(opts);
export const cwlClient = new CloudWatchLogsClient(opts);
export const ceClient  = new CostExplorerClient(ceOpts);
export const s3Client  = new S3Client(opts);
export const smClient  = new SageMakerClient(opts);
export const smrClient = new SageMakerRuntimeClient(opts);
