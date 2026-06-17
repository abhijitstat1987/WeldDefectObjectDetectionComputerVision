// config.js -- load config/config.yaml + .env so the rest of the server has
// a single source of truth for region / bucket / endpoint / prefixes.
import fs from "node:fs";
import path from "node:path";
import url from "node:url";
import yaml from "js-yaml";
import dotenv from "dotenv";

const __filename = url.fileURLToPath(import.meta.url);
const __dirname  = path.dirname(__filename);

// repo root is .../dataset, two levels above this file (app/server/src -> app/server -> app -> dataset)
const REPO_ROOT = path.resolve(__dirname, "..", "..", "..");

// Pull .env values (S3_BUCKET, AWS_REGION, etc) into process.env if present.
dotenv.config({ path: path.join(REPO_ROOT, ".env") });

function loadYaml(p) {
  return yaml.load(fs.readFileSync(p, "utf8"));
}

const yamlCfg = loadYaml(path.join(REPO_ROOT, "config", "config.yaml"));

// .env wins where it provides a value (mirrors the Python `load_config` behaviour).
const region   = process.env.AWS_REGION   || yamlCfg.aws.region;
const bucket   = process.env.S3_BUCKET    || yamlCfg.aws.s3.bucket;
const account  = process.env.AWS_ACCOUNT_ID || yamlCfg.aws.account_id;

// Prefer the serverless endpoint (cost-optimized default), fall back to the
// legacy real-time endpoint, then any explicit ENDPOINT_NAME env override.
const serverlessName = yamlCfg.sagemaker?.serverless_endpoint?.name;
const realtimeName   = yamlCfg.sagemaker?.endpoint?.name;
const endpointName   = process.env.ENDPOINT_NAME
                    || serverlessName
                    || realtimeName;

export const config = {
  repoRoot:        REPO_ROOT,
  region,
  account,
  bucket,
  endpointName,
  variantName:     "AllTraffic",
  // For UI-launched training / deployment
  sagemakerRoleArn: process.env.SAGEMAKER_ROLE_ARN || yamlCfg.aws.role_arn,
  sourceDirS3Key:   process.env.SOURCE_DIR_S3_KEY  || null,
  kmsKeyArn:        process.env.KMS_KEY_ARN        || null,
  // Default serverless endpoint config (mirrors config.yaml)
  serverless: {
    memoryMb:       yamlCfg.sagemaker?.serverless_endpoint?.memory_size_mb || 4096,
    maxConcurrency: yamlCfg.sagemaker?.serverless_endpoint?.max_concurrency || 5,
  },
  prefixes: {
    raw:        yamlCfg.aws.s3.prefix_raw,
    processed:  yamlCfg.aws.s3.prefix_processed,
    manifest:   yamlCfg.aws.s3.prefix_manifest,
    models:     yamlCfg.aws.s3.prefix_models,
    outputs:    yamlCfg.aws.s3.prefix_outputs,
    monitoring: yamlCfg.aws.s3.prefix_monitoring,
  },
  classes:       yamlCfg.dataset.classes,
  yaml:          yamlCfg,
};
