"""Retrain pipeline: validate data -> train -> evaluate -> champion/challenger gate -> register.

    uv run python -m pipelines.repeat_purchase_pipeline compile
    uv run python -m pipelines.repeat_purchase_pipeline run [--wait]
"""
import argparse
from pathlib import Path

from google.cloud import aiplatform
from kfp import compiler, dsl

from bakeoff.config import DATASET, PROJECT
from pipelines.components import REGION, SERVING_IMAGE, gate, register, train, validate_data

TEMPLATE = Path(__file__).with_name("repeat_purchase_pipeline.json")
PIPELINE_ROOT = f"gs://{PROJECT}-bakeoff/pipeline-root"
SERVICE_ACCOUNT = f"bakeoff-pipeline@{PROJECT}.iam.gserviceaccount.com"
MODEL_NAME = "bakeoff-repeat-purchase"


@dsl.pipeline(name="repeat-purchase-retrain", pipeline_root=PIPELINE_ROOT)
def retrain(project: str = PROJECT, region: str = REGION, dataset: str = DATASET,
            table: str = "repeat_purchase", train_end: str = "2026-03-31",
            min_max_date: str = "2026-08-01", margin: float = 0.005,
            model_name: str = MODEL_NAME, serving_image: str = SERVING_IMAGE):
    v = validate_data(project=project, dataset=dataset, table=table, min_max_date=min_max_date)
    t = train(project=project, dataset=dataset, table=table, train_end=train_end).after(v)
    g = gate(project=project, region=region, model_name=model_name, new_pr_auc=t.outputs["pr_auc"],
             margin=margin)
    register(project=project, region=region, model_name=model_name, serving_image=serving_image,
             promote=g.outputs["promote"], pr_auc=t.outputs["pr_auc"], roc_auc=t.outputs["roc_auc"],
             reason=g.outputs["reason"], model=t.outputs["model"])


def compile_pipeline() -> Path:
    compiler.Compiler().compile(retrain, str(TEMPLATE))
    return TEMPLATE


def run(wait: bool, **params) -> None:
    compile_pipeline()
    aiplatform.init(project=PROJECT, location=REGION)
    job = aiplatform.PipelineJob(
        display_name="repeat-purchase-retrain", template_path=str(TEMPLATE), pipeline_root=PIPELINE_ROOT,
        parameter_values=params or None, enable_caching=False)
    job.submit(service_account=SERVICE_ACCOUNT)
    print("submitted:", job.resource_name)
    if wait:
        job.wait()
        print("state:", job.state)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["compile", "run"])
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--margin", type=float, default=None,
                    help="gate margin; a negative value force-promotes (use after fixing serving only)")
    args = ap.parse_args()
    if args.cmd == "compile":
        compile_pipeline()
    else:
        run(args.wait, **({"margin": args.margin} if args.margin is not None else {}))


if __name__ == "__main__":
    main()
