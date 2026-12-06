from kfp import dsl
from kfp.dsl import Artifact, Dataset, Input, Metrics, Model, Output


@dsl.component(
    base_image="python:3.12-slim",
    packages_to_install=[
        "scikit-learn==1.7.2",
        "numpy==2.5.5"
    ]
)
def load_data(raw_data: Output[Dataset]):
    import numpy as np
    from sklearn.datasets import load_digits

    digits = load_digits()

    X = digits.data
    y = digits.target

    with open(raw_data.path, "wb") as file:
        np.savez_compressed(file, X=X, y=y)

    raw_data.metadata["samples"] = int(X.shape[0])
    raw_data.metadata["features"] = int(X.shape[1])

    print(f"Dataset loaded: {X.shape[0]} samples")
    print(f"Number of features: {X.shape[1]}")
    print(f"Number of classes: {len(digits.target_names)}")


@dsl.component(
    base_image="python:3.12-slim",
    packages_to_install=[
        "scikit-learn==1.7.2",
        "numpy==2.5.5"
    ]
)
def prepare_data(
    raw_data: Input[Dataset],
    train_data: Output[Dataset],
    test_data: Output[Dataset]
):
    import numpy as np
    from sklearn.model_selection import train_test_split

    with np.load(raw_data.path) as data:
        X = data["X"]
        y = data["y"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    with open(train_data.path, "wb") as file:
        np.savez_compressed(file, X=X_train, y=y_train)

    with open(test_data.path, "wb") as file:
        np.savez_compressed(file, X=X_test, y=y_test)

    train_data.metadata["samples"] = int(len(X_train))
    train_data.metadata["features"] = int(X_train.shape[1])

    test_data.metadata["samples"] = int(len(X_test))
    test_data.metadata["features"] = int(X_test.shape[1])

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Number of features: {X_train.shape[1]}")


@dsl.component(
    base_image="python:3.12-slim",
    packages_to_install=[
        "scikit-learn==1.7.2",
        "numpy==2.5.5",
        "scipy==1.18.1",
        "joblib==1.5.2"
    ]
)
def train_model(
    train_data: Input[Dataset],
    trained_model: Output[Model]
):
    import numpy as np
    import joblib
    from sklearn.ensemble import RandomForestClassifier

    with np.load(train_data.path) as data:
        X_train = data["X"]
        y_train = data["y"]

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=2
    )

    model.fit(X_train, y_train)

    joblib.dump(model, trained_model.path)

    trained_model.metadata["framework"] = "scikit-learn"
    trained_model.metadata["algorithm"] = "RandomForestClassifier"
    trained_model.metadata["n_estimators"] = 100
    trained_model.metadata["training_samples"] = int(len(X_train))

    print("Model training completed")
    print(f"Training samples: {len(X_train)}")
    print(f"Number of trees: {len(model.estimators_)}")
    print(f"Model saved to: {trained_model.path}")


@dsl.component(
    base_image="python:3.12-slim",
    packages_to_install=[
        "scikit-learn==1.7.2",
        "numpy==2.5.5",
        "scipy==1.18.1",
        "joblib==1.5.2"
    ]
)
def evaluate_model(
    test_data: Input[Dataset],
    trained_model: Input[Model],
    metrics: Output[Metrics]
):
    import numpy as np
    import joblib
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score
    )

    with np.load(test_data.path) as data:
        X_test = data["X"]
        y_test = data["y"]

    model = joblib.load(trained_model.path)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, average="macro", zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, average="macro", zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, average="macro", zero_division=0
    )

    metrics.log_metric("accuracy", float(accuracy))
    metrics.log_metric("precision", float(precision))
    metrics.log_metric("recall", float(recall))
    metrics.log_metric("f1_score", float(f1))

    print(f"Testing samples: {len(X_test)}")
    print(f"Correct predictions: {int(np.sum(y_test == y_pred))}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")


@dsl.component(
    base_image="python:3.12-slim",
    packages_to_install=[
        "scikit-learn==1.7.2",
        "numpy==2.5.5",
        "scipy==1.18.1",
        "joblib==1.5.2"
    ]
)
def prediction(
    test_data: Input[Dataset],
    trained_model: Input[Model],
    prediction_result: Output[Artifact],
    sample_index: int = 0
):
    import json
    import numpy as np
    import joblib

    with np.load(test_data.path) as data:
        X_test = data["X"]
        y_test = data["y"]

    if not 0 <= sample_index < len(X_test):
        raise ValueError("Invalid sample index")

    model = joblib.load(trained_model.path)

    sample = X_test[sample_index].reshape(1, -1)

    predicted_digit = int(model.predict(sample)[0])
    actual_digit = int(y_test[sample_index])

    probabilities = model.predict_proba(sample)[0]
    confidence = float(probabilities.max())

    result = {
        "sample_index": sample_index,
        "actual_digit": actual_digit,
        "predicted_digit": predicted_digit,
        "confidence": confidence,
        "correct": predicted_digit == actual_digit
    }

    with open(prediction_result.path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    prediction_result.metadata.update(result)

    print(f"Sample index: {sample_index}")
    print(f"Actual digit: {actual_digit}")
    print(f"Predicted digit: {predicted_digit}")
    print(f"Confidence: {confidence:.2%}")
    print(f"Correct prediction: {predicted_digit == actual_digit}")
