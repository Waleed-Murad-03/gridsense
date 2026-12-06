"""Score ONE chosen trained model on validation and test with the shared evaluation.

Usage (from services/forecast, with the venv active):
    python src/evaluate_model.py --name lstm_h64_l1

Run this once, for the model picked by validation WAPE. It loads
services/forecast/models/<name>/ (model.pt + config.json), predicts the saved
validation and test windows, and calls evaluation.report(), exactly as the
baselines did: same windows, same mask, same kW conversion, same tables and an
MLflow run named lstm_final.
"""
import argparse
import json
from pathlib import Path

import torch

from evaluation import SPLITS, load_windows, report
from model import Seq2SeqForecaster
from train import MODELS, predict, to_tensors


def load_model(name):
    cfg = json.loads((MODELS / name / "config.json").read_text())
    model = Seq2SeqForecaster(cell=cfg["cell"], hidden=cfg["hidden"], layers=cfg["layers"],
                              dropout=cfg["dropout"], emb_dim=cfg["emb"])
    model.load_state_dict(torch.load(MODELS / name / "model.pt", weights_only=True))
    model.eval()
    return model, cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="folder in services/forecast/models/")
    a = p.parse_args()
    model, cfg = load_model(a.name)
    preds = {s: predict(model, to_tensors(load_windows(s))).numpy() for s in SPLITS}
    params = {"chosen_run": a.name, "model_dir": str(MODELS / a.name),
              **{k: cfg[k] for k in ["cell", "hidden", "layers", "dropout", "emb", "lr", "stride", "seed",
                                      "n_parameters", "train_windows"]}}
    report("lstm_final", params, preds)


if __name__ == "__main__":
    main()
