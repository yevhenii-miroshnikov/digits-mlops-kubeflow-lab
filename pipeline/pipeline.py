from kfp import compiler, dsl

from pipeline.components import (
    load_data,
    prepare_data,
    train_model,
    evaluate_model,
    prediction
)


@dsl.pipeline(
    name="digits-mlops-pipeline",
    description="Handwritten digit recognition using Random Forest"
)
def digits_pipeline(sample_index: int = 0):

    load_task = load_data()

    prepare_task = prepare_data(
        raw_data=load_task.outputs["raw_data"]
    )

    train_task = train_model(
        train_data=prepare_task.outputs["train_data"]
    )

    evaluate_task = evaluate_model(
        test_data=prepare_task.outputs["test_data"],
        trained_model=train_task.outputs["trained_model"]
    )

    prediction_task = prediction(
        test_data=prepare_task.outputs["test_data"],
        trained_model=train_task.outputs["trained_model"],
        sample_index=sample_index
    )

    prediction_task.after(evaluate_task)


if __name__ == "__main__":
    compiler.Compiler().compile(
        pipeline_func=digits_pipeline,
        package_path="pipeline/digits-pipeline.yaml"
    )

    print("Pipeline compilation: OK")
