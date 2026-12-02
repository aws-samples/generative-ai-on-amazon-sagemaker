import argparse
import json
import re

import mlflow
import sagemaker_mlflow  # noqa: F401
import yaml
from mlflow.tracking import MlflowClient
from sagemaker.mlops.workflow.steps import (
    ProcessingStep,
    TrainingStep,
    # CacheConfig,
)
from sagemaker.mlops.workflow.lambda_step import (
    LambdaStep,
    LambdaOutput,
    LambdaOutputTypeEnum,
)
from sagemaker.mlops.workflow.model_step import ModelStep
from sagemaker.core.lambda_helper import Lambda
import boto3
from sagemaker.mlops.workflow.pipeline import Pipeline
from sagemaker.core.workflow.functions import JsonGet
from sagemaker.core.workflow.parameters import ParameterString
from sagemaker.core.workflow.pipeline_context import PipelineSession
from sagemaker.core.workflow.properties import PropertyFile

from process import (
    METADATA_FILE_NAME,
    METADATA_OUTPUT_NAME,
    create_processor,
    run_processor,
)
from train import make_model_trainer, run_model_trainer
from register import make_model_builder, register_model

# The pipeline parameter and the container environment variable that carry the
# MLflow run a step should nest its own run under
MLFLOW_PARENT_RUN_ID_PARAM = "MlflowParentRunId"
MLFLOW_PARENT_RUN_ID_ENV = "MLFLOW_PARENT_RUN_ID"

# Studio and SageMaker Unified Studio both write the running space's metadata here;
# a local IDE has no such file
SPACE_METADATA_PATH = "/opt/ml/metadata/resource-metadata.json"

# Tags SMUS scopes its resource lists by, and the AdditionalMetadata fields that
# carry their values
SMUS_TAG_SOURCES = {
    "AmazonDataZoneDomain": "DataZoneDomainId",
    "AmazonDataZoneProject": "DataZoneProjectId",
    "AmazonDataZoneScopeName": "DataZoneScopeName",
    "AmazonDataZoneUser": "DataZoneUserId",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline launcher")
    parser.add_argument(
        "--env",
        default="orchestrate.yaml",
        help="YAML config file name in orchestrate/ (default: orchestrate.yaml)",
    )
    return parser.parse_args()


def model_card_lambda_name(model_name):
    return f"create-update-model-card-{re.sub(r'[^A-Za-z0-9_-]', '-', model_name)}"[:64]


def create_update_model_card_lambda(
    sagemaker_execution_role,
    lambda_execution_role,
    image_uri,
    mlflow_arn,
    mlflow_experiment_name,
    model_name,
    model_description,
    pipeline_session,
):
    lambda_client = boto3.client(
        "lambda", region_name=pipeline_session.boto_region_name
    )
    function_name = model_card_lambda_name(model_name)
    environment_vars = {
        "MLFLOW_ARN": mlflow_arn,
        "MLFLOW_EXPERIMENT_NAME": mlflow_experiment_name,
        "MODEL_NAME": model_name,
        "MODEL_DESCRIPTION": model_description,
    }
    environment = {"Variables": environment_vars}

    try:
        response = lambda_client.get_function(FunctionName=function_name)
        lambda_client.update_function_code(
            FunctionName=function_name,
            ImageUri=image_uri,
        )
        lambda_client.get_waiter("function_updated_v2").wait(FunctionName=function_name)
        lambda_client.update_function_configuration(
            FunctionName=function_name,
            Role=lambda_execution_role,
            MemorySize=10240,
            Timeout=900,
            Environment=environment,
        )
        function_arn = response["Configuration"]["FunctionArn"]
    except lambda_client.exceptions.ResourceNotFoundException:
        response = lambda_client.create_function(
            FunctionName=function_name,
            PackageType="Image",
            Code={"ImageUri": image_uri},
            Role=lambda_execution_role,
            MemorySize=10240,
            Timeout=900,
            Environment=environment,
        )
        function_arn = response["FunctionArn"]
    lambda_client.get_waiter("function_updated_v2").wait(FunctionName=function_name)
    return Lambda(
        function_arn=function_arn,
        script=None,  # We have a Docker image instead
        zipped_code_dir=None,  # We have a Docker image instead
        environment=environment_vars,
        execution_role_arn=lambda_execution_role,
        memory_size=10240,
        timeout=900,
    )


# ---------------------------------------------------------------------------
# SageMaker Unified Studio
# ---------------------------------------------------------------------------


def smus_project_tags(metadata_path=SPACE_METADATA_PATH):
    """
    The project tags a pipeline needs to belong to a SMUS project, or {} elsewhere
    """
    try:
        with open(metadata_path) as f:
            metadata = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}

    additional_metadata = metadata.get("AdditionalMetadata") or {}
    if not additional_metadata.get("DataZoneDomainId"):
        return {}

    return {
        tag: additional_metadata[field]
        for tag, field in SMUS_TAG_SOURCES.items()
        if additional_metadata.get(field)
    }


# ---------------------------------------------------------------------------
# MLflow run nesting
# ---------------------------------------------------------------------------


def mlflow_tracking_target(node_configs):
    """
    The one MLflow server and experiment the pipeline's steps log to, or None
    """
    targets = {
        (config["mlflow_arn"], config.get("mlflow_experiment_name", "Default"))
        for config in node_configs.values()
        if config.get("mlflow_arn")
    }
    if len(targets) > 1:
        raise ValueError(
            "the pipeline's steps log to more than one MLflow experiment, so their runs "
            f"cannot nest under a single parent: {sorted(targets)}"
        )
    return targets.pop() if targets else None


def attach_parent_run(job, env_attribute, node_config, parent_run_id):
    """
    Tell a job's container which MLflow run to nest its own run under
    """
    if parent_run_id is None or not node_config.get("mlflow_arn"):
        return
    setattr(
        job,
        env_attribute,
        {
            **(getattr(job, env_attribute) or {}),
            MLFLOW_PARENT_RUN_ID_ENV: parent_run_id,
        },
    )


def start_parent_run(tracking_target, pipeline_name):
    mlflow_arn, experiment_name = tracking_target
    mlflow.set_tracking_uri(mlflow_arn)
    mlflow.set_experiment(experiment_name)

    run = mlflow.start_run(run_name=f"{pipeline_name}-starting")
    mlflow.set_tags({"pipeline_name": pipeline_name, "step": "pipeline"})
    return run.info.run_id


def finish_parent_run(parent_run_id, execution_arn):
    """
    Name the parent run after the execution it groups, then close it

    The execution id does not exist until the pipeline has started, so the run is
    opened under a placeholder and renamed here
    """
    execution_id = execution_arn.rsplit("/", 1)[-1]
    mlflow.set_tag("pipeline_execution_arn", execution_arn)
    mlflow.end_run()
    MlflowClient().update_run(parent_run_id, name=execution_id)
    return execution_id


# ---------------------------------------------------------------------------
# DAG shape
# ---------------------------------------------------------------------------


def build_edges(pipeline_definition):
    """
    children and parents for every node named in the DAG, including the leaves
    """
    children = {node: list(deps or []) for node, deps in pipeline_definition.items()}
    parents = {node: [] for node in children}
    for node, kids in list(children.items()):
        for kid in kids:
            parents.setdefault(kid, []).append(node)
            children.setdefault(kid, [])
    return children, parents


def topo_order(children, parents):
    """
    Parents before children (Kahn, keeping yaml order among ready nodes)
    """
    pending = {node: len(node_parents) for node, node_parents in parents.items()}
    ready = [node for node, count in pending.items() if count == 0]
    order = []
    while ready:
        node = ready.pop(0)
        order.append(node)
        for kid in children[node]:
            pending[kid] -= 1
            if pending[kid] == 0:
                ready.append(kid)
    if len(order) != len(pending):
        raise ValueError(
            "pipeline_definition is not a DAG; these nodes are in a cycle: "
            f"{sorted(set(pending) - set(order))}"
        )
    return order


def train_node_for(node, parents, orchestrate_env_config):
    """
    The training node from which a register node takes its model artifact, image and experiment

    `model_card_training_step` is only the fallback, for a register node whose parent is not a
    training step (like an eval step sitting between the two)
    """
    train_parents = [
        parent for parent in parents.get(node, []) if parent.startswith("train")
    ]
    if len(train_parents) > 1:
        raise ValueError(
            f"{node} has more than one training step as a parent ({train_parents}), so which "
            "model it registers is ambiguous; give each training step its own register node"
        )
    if train_parents:
        return train_parents[0]
    return orchestrate_env_config.get("model_card_training_step")


def node_stem(node, prefix):
    """`register.yaml` -> ``, `register.scikit-learn-model.yaml` -> `scikit-learn-model`."""
    return node.removesuffix(".yaml").removeprefix(prefix).strip(".")


def register_step_name(node):
    """`register.yaml` -> `register-model`; `register.xgboost.yaml` -> `register-model-xgboost`.

    Unique per register node; a DAG with two of them would otherwise define two steps under one
    name and fail at upsert
    """
    stem = node_stem(node, "register")
    if not stem:
        return "register-model"
    return f"register-model-{stem.replace('.', '-')}"


def model_card_step_name(node):
    """The card LambdaStep paired with a given register node, named the same way"""
    stem = node_stem(node, "register")
    if not stem:
        return "create_update_model_card"
    return f"create_update_model_card_{stem.replace('.', '_')}"


def metadata_property_file(node, node_config):
    """
    How a later step reads the JSON a process node published on its metadata channel
    """
    if not node_config.get("metadata_output_s3_path"):
        return []
    stem = node_stem(node, "process").replace(".", "_")
    return [
        PropertyFile(
            name=f"{stem or 'process'}_metadata",
            output_name=METADATA_OUTPUT_NAME,
            path=METADATA_FILE_NAME,
        )
    ]


def upstream_training_job_name(node, parents, steps_dict):
    for parent in parents.get(node, []):
        parent_step = steps_dict.get(parent)
        property_files = getattr(parent_step, "property_files", None)
        if property_files:
            return JsonGet(
                step_name=parent_step.name,
                property_file=property_files[0],
                json_path="$.training_job_name",
            )
    return None


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


def process_node(
    node,
    pipeline_session,
    steps_dict=None,
    train_node=None,
    training_job_name=None,
    parent_run_id=None,
    depends_on=None,
):
    """One DAG node -> one pipeline step, plus that node's config for the caller that needs it"""
    steps_dict = {} if steps_dict is None else steps_dict
    depends_on = depends_on or None
    node_config = {}

    if node.startswith("process"):
        processor, processor_args, node_config = create_processor(env=node)
        processor.sagemaker_session = pipeline_session
        attach_parent_run(processor, "env", node_config, parent_run_id)
        step_args = run_processor(processor, processor_args)
        step = ProcessingStep(
            name=processor.base_job_name,
            display_name=processor.base_job_name,
            step_args=step_args,
            property_files=metadata_property_file(node, node_config),
            depends_on=depends_on,
            # cache_config=cache_config,
        )
    elif node.startswith("train"):
        model_trainer, input_config, node_config = make_model_trainer(env=node)
        model_trainer.sagemaker_session = pipeline_session
        attach_parent_run(model_trainer, "environment", node_config, parent_run_id)
        step_args = run_model_trainer(model_trainer, input_config, node_config)
        step = TrainingStep(
            name=model_trainer.base_job_name,
            display_name=model_trainer.base_job_name,
            step_args=step_args,
            depends_on=depends_on,
            # cache_config=cache_config,
        )
    elif node.startswith("register"):
        train_step = steps_dict.get(train_node) if train_node else None
        from_step = {}
        if train_step is not None:
            # Without this, register.py describes the `training_job_name` in the yaml - a job that
            # does not exist yet when the pipeline is defined. With it, the artifact and the image
            # are read off the training step instead.
            from_step = {
                "train_step": train_step,
                "train_step_image_uri": train_step.step_args.func_args[
                    0
                ].training_image,
            }
        model_builder, model_card, node_config, model_metrics = make_model_builder(
            env=node,
            skip_model_card=True,
            pipeline_session=pipeline_session,
            **from_step,
        )
        step_args = register_model(
            model_builder,
            model_card,
            node_config,
            model_metrics,
            customer_metadata=(
                {"training_job_name": training_job_name}
                if training_job_name is not None
                else None
            ),
        )
        step = ModelStep(
            name=register_step_name(node),
            display_name=register_step_name(node),
            step_args=step_args,
            depends_on=depends_on,
            # cache_config=cache_config,
        )
    else:
        raise ValueError(f"Unknown step type for env file: {node}")

    return step, node_config


def patch_pipeline_for_model_card(
    steps_dict,
    node,
    train_node,
    register_step,
    orchestrate_env_config,
    register_env_config,
    pipeline_session,
):
    # Create LambdaStep to create/update Model Card and make it
    # depend on the training step
    if train_node not in steps_dict:
        raise ValueError(
            f"the training step for {node} resolved to {train_node}, which is not a node in "
            f"pipeline_definition; either give {node} a train.* parent or point "
            f"model_card_training_step at one of {sorted(steps_dict)}"
        )
    train_step = steps_dict[train_node]
    command = train_step.step_args.func_args[0].source_code.command
    mlflow_experiment_name = command.split("--")[-1].split(" ")[-1].strip()
    lambda_function = create_update_model_card_lambda(
        orchestrate_env_config["sagemaker_execution_role"],
        orchestrate_env_config["lambda_execution_role"],
        orchestrate_env_config["lambda_mlflow_image_uri"],
        register_env_config["mlflow_arn"],
        mlflow_experiment_name,
        register_env_config["model_name"],
        register_env_config["model_description"],
        pipeline_session,
    )

    # Create LambdaStep after register to create/update model card
    # and associate it with the model package
    lambda_step = LambdaStep(
        name=model_card_step_name(node),
        display_name=model_card_step_name(node),
        lambda_func=lambda_function,
        inputs={
            "training_job_name": train_step.properties.TrainingJobName,
            "model_package_arn": register_step.properties.ModelPackageArn,
        },
        outputs=[LambdaOutput("model_card_name", LambdaOutputTypeEnum.String)],
        depends_on=[register_step],
    )
    steps_dict[model_card_step_name(node)] = lambda_step
    return steps_dict


def run_pipeline(env=False):
    args = parse_args()
    if env:
        args.env = env

    with open(f"orchestrate/{args.env}") as f:
        orchestrate_env_config = yaml.safe_load(f)

    pipeline_definition = orchestrate_env_config["pipeline_definition"]
    children, parents = build_edges(pipeline_definition)

    # Cache Pipeline steps to reduce execution time on subsequent executions
    # cache_config = CacheConfig(enable_caching=True, expire_after="30d")

    pipeline_session = PipelineSession()

    # A parameter rather than a value baked into the definition, so the pipeline can
    # be upserted once and every execution still gets its own parent run
    parent_run_id_param = ParameterString(
        name=MLFLOW_PARENT_RUN_ID_PARAM, default_value=""
    )

    # Build every node parents-first, so a step that reads an upstream step's properties can.
    steps_dict = {}
    node_configs = {}
    register_steps = []
    for node in topo_order(children, parents):
        train_node = (
            train_node_for(node, parents, orchestrate_env_config)
            if node.startswith("register")
            else None
        )
        step, node_config = process_node(
            node,
            pipeline_session,
            steps_dict=steps_dict,
            train_node=train_node,
            training_job_name=(
                upstream_training_job_name(node, parents, steps_dict)
                if node.startswith("register") and train_node is None
                else None
            ),
            parent_run_id=parent_run_id_param,
            depends_on=[steps_dict[parent] for parent in parents[node]],
        )
        steps_dict[node] = step
        node_configs[node] = node_config
        if node.startswith("register"):
            register_steps.append((node, train_node, step, node_config))

    # Attach a LambdaStep after registration to create/update the Model Card and associate it with
    # the new model package version.
    for node, train_node, register_step, register_env_config in register_steps:
        if (
            register_env_config.get("mlflow_arn")
            and orchestrate_env_config.get("lambda_mlflow_image_uri")
            and train_node
        ):
            steps_dict = patch_pipeline_for_model_card(
                steps_dict,
                node,
                train_node,
                register_step,
                orchestrate_env_config,
                register_env_config,
                pipeline_session,
            )

    # Create pipeline/DAG
    pipeline = Pipeline(
        name=orchestrate_env_config["pipeline_name"],
        parameters=[parent_run_id_param],
        steps=list(steps_dict.values()),
        sagemaker_session=pipeline_session,
    )
    project_tags = smus_project_tags()
    if project_tags:
        print(f"SMUS project {project_tags['AmazonDataZoneProject']}; tagging pipeline")

    pipeline.upsert(
        role_arn=orchestrate_env_config["sagemaker_execution_role"],
        description=orchestrate_env_config["pipeline_description"],
        tags=project_tags or None,
    )

    tracking_target = mlflow_tracking_target(node_configs)
    if tracking_target is None:
        return pipeline.start()

    # Open the parent run first so its id can be passed in, then name it after the
    # pipeline execution it started
    parent_run_id = start_parent_run(
        tracking_target, orchestrate_env_config["pipeline_name"]
    )
    try:
        execution = pipeline.start(
            parameters={MLFLOW_PARENT_RUN_ID_PARAM: parent_run_id}
        )
    except Exception:
        mlflow.end_run(status="FAILED")
        raise

    execution_id = finish_parent_run(parent_run_id, execution.arn)
    print(f"\nExecution {execution_id}")
    print(f"Step runs nest under MLflow run {parent_run_id}")

    return execution


if __name__ == "__main__":
    run_pipeline()
