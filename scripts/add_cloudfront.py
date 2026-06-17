"""
Stand up a CloudFront distribution in front of the Weld-Defect ops EC2.

Why: corporate Squid proxies often block raw HTTP to arbitrary EC2 IPs but
allow well-known CDN hostnames (*.cloudfront.net) over HTTPS. This script
gives you a permanent https://xxxx.cloudfront.net URL.

Idempotent: if a distribution with the matching CallerReference / origin is
already present, we just print its URL instead of creating another.
"""
from __future__ import annotations
import argparse, boto3

ORIGIN_ID    = "weld-defect-ec2-origin"
CALLER_REF   = "weld-defect-ops-app-cf-1"   # change to force a new distro
OPS_STACK    = "weld-defect-ops-app"


def _ec2_dns_from_stack(session, stack_region: str) -> str:
    cfn = session.client("cloudformation", region_name=stack_region)
    outs = cfn.describe_stacks(StackName=OPS_STACK)["Stacks"][0]["Outputs"]
    ip = next(o["OutputValue"] for o in outs if o["OutputKey"] == "PublicIp")
    # AWS public DNS pattern for Elastic IPs
    if stack_region == "us-east-1":
        return f"ec2-{ip.replace('.', '-')}.compute-1.amazonaws.com"
    return f"ec2-{ip.replace('.', '-')}.{stack_region}.compute.amazonaws.com"


def _find_existing(cf, ec2_dns: str):
    paginator = cf.get_paginator("list_distributions")
    for page in paginator.paginate():
        for d in page.get("DistributionList", {}).get("Items", []) or []:
            for o in d.get("Origins", {}).get("Items", []):
                if o.get("DomainName") == ec2_dns:
                    return d
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="welddefect")
    ap.add_argument("--stack-region", default="ap-south-1",
                    help="Region where the ops EC2 stack lives.")
    ap.add_argument("--ec2-dns", default=None,
                    help="Override origin DNS instead of auto-detecting from the stack.")
    args = ap.parse_args()

    session = boto3.Session(profile_name=args.profile)
    ec2_dns = args.ec2_dns or _ec2_dns_from_stack(session, args.stack_region)
    print(f"Origin: {ec2_dns}")

    # CloudFront is a global service; the client must be created in us-east-1.
    cf = session.client("cloudfront", region_name="us-east-1")
    existing = _find_existing(cf, ec2_dns)
    if existing:
        print("Existing distribution found:")
        print(f"  Id      : {existing['Id']}")
        print(f"  Domain  : https://{existing['DomainName']}/")
        print(f"  Status  : {existing['Status']}")
        print(f"  Enabled : {existing['Enabled']}")
        return

    config = {
        "CallerReference": CALLER_REF,
        "Comment": "Weld-Defect Ops UI (HTTPS in front of EC2)",
        "Enabled": True,
        "PriceClass": "PriceClass_100",   # US + EU only -> cheapest
        "HttpVersion": "http2",
        "IsIPV6Enabled": True,
        "Origins": {
            "Quantity": 1,
            "Items": [{
                "Id": ORIGIN_ID,
                "DomainName": ec2_dns,
                "CustomOriginConfig": {
                    "HTTPPort": 80,
                    "HTTPSPort": 443,
                    "OriginProtocolPolicy": "http-only",
                    "OriginSslProtocols": {"Quantity": 1, "Items": ["TLSv1.2"]},
                    "OriginReadTimeout": 60,
                    "OriginKeepaliveTimeout": 5,
                },
                "ConnectionAttempts": 3,
                "ConnectionTimeout": 10,
                "OriginShield": {"Enabled": False},
                "CustomHeaders": {"Quantity": 0},
            }],
        },
        "DefaultCacheBehavior": {
            "TargetOriginId": ORIGIN_ID,
            "ViewerProtocolPolicy": "redirect-to-https",
            "AllowedMethods": {
                "Quantity": 7,
                "Items": ["GET", "HEAD", "OPTIONS", "PUT", "POST", "PATCH", "DELETE"],
                "CachedMethods": {"Quantity": 2, "Items": ["GET", "HEAD"]},
            },
            "Compress": True,
            # AWS-managed CachingDisabled policy id
            "CachePolicyId":           "4135ea2d-6df8-44a3-9df3-4b5a84be39ad",
            # AWS-managed AllViewer origin-request policy (forwards all headers,
            # cookies, query strings, INCLUDING Authorization for Basic Auth)
            "OriginRequestPolicyId":   "216adef6-5c7f-47e4-b989-5492eafa07d3",
            "ResponseHeadersPolicyId": None,
            "SmoothStreaming": False,
            "FieldLevelEncryptionId": "",
            "LambdaFunctionAssociations": {"Quantity": 0},
            "FunctionAssociations":       {"Quantity": 0},
            "TrustedSigners":             {"Enabled": False, "Quantity": 0},
            "TrustedKeyGroups":           {"Enabled": False, "Quantity": 0},
        },
        "ViewerCertificate": {
            "CloudFrontDefaultCertificate": True,
            "MinimumProtocolVersion": "TLSv1",
            "CertificateSource": "cloudfront",
        },
        "Restrictions": {
            "GeoRestriction": {"RestrictionType": "none", "Quantity": 0},
        },
        "WebACLId": "",
        "Aliases": {"Quantity": 0},
        "CacheBehaviors": {"Quantity": 0},
        "CustomErrorResponses": {"Quantity": 0},
        "Logging": {
            "Enabled": False, "IncludeCookies": False,
            "Bucket": "", "Prefix": "",
        },
        "DefaultRootObject": "",
        "Staging": False,
    }
    # Drop the None field (boto3 rejects it explicitly).
    config["DefaultCacheBehavior"].pop("ResponseHeadersPolicyId", None)

    print("Creating CloudFront distribution...")
    resp = cf.create_distribution(DistributionConfig=config)
    dist  = resp["Distribution"]
    print(f"  Id     : {dist['Id']}")
    print(f"  Domain : https://{dist['DomainName']}/")
    print(f"  Status : {dist['Status']}  (deploying ~5-10 min)")
    print()
    print("You can use the URL right now, but you may get errors")
    print("until status reports 'Deployed'.")

if __name__ == "__main__":
    main()
