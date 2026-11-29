import json

from pipelines.repeat_purchase_pipeline import compile_pipeline


def test_pipeline_compiles_with_expected_stages():
    spec = json.loads(compile_pipeline().read_text())
    tasks = spec["root"]["dag"]["tasks"]
    assert {"validate-data", "train", "gate", "register"} <= set(tasks)
    # train waits for the data contract; register consumes the gate decision
    assert tasks["train"]["dependentTasks"] == ["validate-data"]
    assert "gate" in tasks["register"]["dependentTasks"]
