"""Idempotent creation (and teardown) of the sample resources: S3 bucket, execution role, and MLflow App."""
from __future__ import annotations

import json
import time

from botocore.exceptions import ClientError

from . import settings as S


# ----------------------------------------------------------------- S3
def ensure_bucket() -> str:
    s3 = S.session().client("s3")
    name = S.bucket()
    try:
        s3.head_bucket(Bucket=name)
        print(f"bucket already exists: {name}")
    except ClientError:
        kw = {} if S.REGION == "us-east-1" else {"CreateBucketConfiguration": {"LocationConstraint": S.REGION}}
        try:
            s3.create_bucket(Bucket=name, **kw)
            print(f"bucket created: {name}")
        except ClientError as e:  # no s3:CreateBucket (accounts with restricted permissions): use the SageMaker default bucket
            import os
            from sagemaker.core.helper.session_helper import Session
            name = Session().default_bucket()
            os.environ["PRAGMA_BUCKET"] = name
            print(f"no permission to create a bucket ({e.response['Error']['Code']}): using {name}")
            print("  in the other notebooks, set this first: os.environ['PRAGMA_BUCKET'] = '" + name + "'")
            return name
    s3.put_public_access_block(Bucket=name, PublicAccessBlockConfiguration={
        "BlockPublicAcls": True, "IgnorePublicAcls": True, "BlockPublicPolicy": True, "RestrictPublicBuckets": True})
    s3.put_bucket_encryption(Bucket=name, ServerSideEncryptionConfiguration={
        "Rules": [{"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "aws:kms"}, "BucketKeyEnabled": True}]})
    s3.put_bucket_tagging(Bucket=name, Tagging={"TagSet": S.TAGS})
    return name


# ----------------------------------------------------------------- IAM
TRUST = {"Version": "2012-10-17", "Statement": [{
    "Effect": "Allow", "Principal": {"Service": "sagemaker.amazonaws.com"}, "Action": "sts:AssumeRole"}]}


def _inline_policy() -> dict:
    acct, region, b = S.account_id(), S.REGION, S.bucket()
    return {"Version": "2012-10-17", "Statement": [
        {"Sid": "ProjectBucket", "Effect": "Allow",
         "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject", "s3:ListBucket", "s3:GetBucketLocation",
                    "s3:AbortMultipartUpload", "s3:ListMultipartUploadParts"],
         "Resource": [f"arn:aws:s3:::{b}", f"arn:aws:s3:::{b}/*"]},
        {"Sid": "MlflowApp", "Effect": "Allow", "Action": ["sagemaker-mlflow:*"],
         "Resource": [f"arn:aws:sagemaker:{region}:{acct}:mlflow-app/*",
                      f"arn:aws:sagemaker:{region}:{acct}:mlflow-tracking-server/*"]},
        {"Sid": "ModelRegistry", "Effect": "Allow",
         "Action": ["sagemaker:CreateModelPackage", "sagemaker:CreateModelPackageGroup",
                    "sagemaker:DescribeModelPackageGroup", "sagemaker:UpdateModelPackage"],
         "Resource": "*"},
    ]}


def ensure_role() -> str:
    """Create the project role. Without IAM permissions, fall back to the Studio execution role."""
    iam = S.session().client("iam")
    try:
        iam.get_role(RoleName=S.ROLE_NAME)
    except iam.exceptions.NoSuchEntityException:
        pass
    except Exception as e:
        print(f"no IAM access ({type(e).__name__}): using {S.role_arn()}")
        return S.role_arn()
    try:
        return _create_or_update_role(iam)
    except Exception as e:
        if "AccessDenied" not in str(e):
            raise
        print(f"no permission to create an IAM role: using the Studio role {S.role_arn()}\n"
              "  it needs: AmazonSageMakerFullAccess + sagemaker-mlflow:* (see README)")
        return S.role_arn()


def _create_or_update_role(iam) -> str:
    try:
        iam.get_role(RoleName=S.ROLE_NAME)
        print(f"role already exists: {S.ROLE_NAME}")
    except iam.exceptions.NoSuchEntityException:
        iam.create_role(RoleName=S.ROLE_NAME, AssumeRolePolicyDocument=json.dumps(TRUST),
                        Description="SageMaker execution role for the Pragma sample", Tags=S.TAGS)
        print(f"role created: {S.ROLE_NAME}")
        time.sleep(10)  # IAM propagation
    iam.attach_role_policy(RoleName=S.ROLE_NAME, PolicyArn="arn:aws:iam::aws:policy/AmazonSageMakerFullAccess")
    iam.put_role_policy(RoleName=S.ROLE_NAME, PolicyName="pragma-project-access",
                        PolicyDocument=json.dumps(_inline_policy()))
    return S.role_arn()


# ----------------------------------------------------------------- MLflow App
def ensure_mlflow_app(wait: bool = True) -> dict:
    """Create the project MLflow App, or use an existing MLflow if PRAGMA_MLFLOW_ARN is set."""
    import os
    sm = S.session().client("sagemaker")
    if os.environ.get("PRAGMA_MLFLOW_ARN"):
        arn = os.environ["PRAGMA_MLFLOW_ARN"]
        if ":mlflow-tracking-server/" in arn:
            d = sm.describe_mlflow_tracking_server(TrackingServerName=arn.rsplit("/", 1)[1])
            desc = {"Arn": arn, "Status": d.get("TrackingServerStatus"), "MlflowVersion": d.get("MlflowVersion")}
        else:
            desc = sm.describe_mlflow_app(Arn=arn)
            if desc.get("ModelRegistrationMode") != "AutoModelRegistrationEnabled":
                # without this, the model stays only in the MLflow registry (it does not show up in SageMaker Model Registry)
                sm.update_mlflow_app(Arn=arn, ModelRegistrationMode="AutoModelRegistrationEnabled")
                print("automatic registration in SageMaker Model Registry: ENABLED (it was disabled on this MLflow App)")
        print(f"using existing MLflow: {arn} | status: {desc.get('Status')} | MLflow {desc.get('MlflowVersion')}")
        return desc
    try:
        arn = S.mlflow_app_arn()
        print(f"MLflow App already exists: {arn}")
    except RuntimeError:
        resp = sm.create_mlflow_app(
            Name=S.MLFLOW_APP_NAME, ArtifactStoreUri=S.s3("mlflow/"), RoleArn=S.role_arn(),
            ModelRegistrationMode="AutoModelRegistrationEnabled",
            **({"DefaultDomainIdList": [S.STUDIO_DOMAIN_ID]} if S.STUDIO_DOMAIN_ID else {}), Tags=S.TAGS)
        arn = resp["Arn"]
        print(f"MLflow App created: {arn}")
    desc = sm.describe_mlflow_app(Arn=arn)
    while wait and desc.get("Status") not in ("Created", "InService", "Active", "CreateFailed", "Failed"):
        print("  waiting for MLflow App:", desc.get("Status"))
        time.sleep(20)
        desc = sm.describe_mlflow_app(Arn=arn)
    print("status:", desc.get("Status"), "| MLflow", desc.get("MlflowVersion"))
    return desc


def mlflow_ui_url() -> str:
    sm, arn = S.session().client("sagemaker"), S.mlflow_app_arn()
    if ":mlflow-tracking-server/" in arn:
        return sm.create_presigned_mlflow_tracking_server_url(TrackingServerName=arn.rsplit("/", 1)[1])["AuthorizedUrl"]
    return sm.create_presigned_mlflow_app_url(Arn=arn)["AuthorizedUrl"]


# ----------------------------------------------------------------- teardown
def teardown(delete_bucket: bool = False, delete_role: bool = False, delete_mlflow: bool = False) -> None:
    """Remove the sample resources. Everything is off by default: explicitly choose what to delete."""
    sess = S.session()
    if delete_mlflow:
        try:
            sess.client("sagemaker").delete_mlflow_app(Arn=S.mlflow_app_arn())
            print("MLflow App: deletion requested")
        except RuntimeError as e:
            print(e)
    if delete_bucket:
        b = sess.resource("s3").Bucket(S.bucket())
        b.object_versions.delete(); b.objects.all().delete(); b.delete()
        print("bucket deleted:", S.bucket())
    if delete_role:
        iam = sess.client("iam")
        iam.delete_role_policy(RoleName=S.ROLE_NAME, PolicyName="pragma-project-access")
        iam.detach_role_policy(RoleName=S.ROLE_NAME, PolicyArn="arn:aws:iam::aws:policy/AmazonSageMakerFullAccess")
        iam.delete_role(RoleName=S.ROLE_NAME)
        print("role deleted:", S.ROLE_NAME)


def check_permissions() -> None:
    """Quick (read-only) check of what the notebooks need."""
    sess, out = S.session(), []
    def chk(name, fn):
        try:
            fn(); out.append(("OK", name))
        except Exception as e:
            out.append(("MISSING", f"{name}: {type(e).__name__}"))
    sm = sess.client("sagemaker")
    chk("sts:GetCallerIdentity", lambda: sess.client("sts").get_caller_identity())
    chk("sagemaker:ListTrainingJobs", lambda: sm.list_training_jobs(MaxResults=1))
    chk("sagemaker:ListMlflowApps", lambda: sm.list_mlflow_apps(MaxResults=1))
    chk("s3:ListAllMyBuckets", lambda: sess.client("s3").list_buckets())
    try:
        sess.client("service-quotas").list_service_quotas(ServiceCode="sagemaker", MaxResults=1)
        out.append(("OK", "servicequotas:ListServiceQuotas"))
    except Exception as e:
        out.append(("INFO", f"cannot read quotas ({type(e).__name__}): notebook 02 uses 1 node and the PRAGMA_INSTANCE_CANDIDATES list"))
    try:
        sess.client("iam").get_role(RoleName=S.ROLE_NAME)
        out.append(("OK", f"project role exists ({S.ROLE_NAME})"))
    except sess.client("iam").exceptions.NoSuchEntityException:
        out.append(("INFO", "project role does not exist yet: step 1 tries to create it; without permission, the Studio role is used"))
    except Exception as e:
        out.append(("INFO", f"no IAM access ({type(e).__name__}): jobs use the Studio role"))
    for status, name in out:
        print(f"{status:7} {name}")
    print("job role:", S.role_arn())
