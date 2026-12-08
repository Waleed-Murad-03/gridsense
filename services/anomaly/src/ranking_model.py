"""Portable MLflow model definition for a registered ranking snapshot."""

import mlflow
import pandas as pd


class RankingSnapshot(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.ranking = pd.read_csv(context.artifacts["scores"])[["meter_id", "score", "rank"]]

    def predict(self, context, model_input):
        result = model_input[["meter_id"]].merge(self.ranking, how="left", on="meter_id")
        if result["score"].isna().any():
            raise ValueError("meter is outside the registered scoring snapshot")
        return result


mlflow.models.set_model(RankingSnapshot())
