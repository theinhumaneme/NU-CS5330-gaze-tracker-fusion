# Inference wrapper for the demo fusion models (B0, B1, M1_ridge, M1, M2).
#
# Train and save once with: python -m src.demo_train (writes models/demo/)
# then: demo_models = DemoModels.load("models/demo")
#       out = demo_models.predict(dnn=(pitch, yaw), ent=(ent_a, ent_b), cues={...})
#       out = demo_models.predict_batch(dnn_angles, entropies, cues)
#
# Angles are degrees (pitch, yaw), MPIIGaze convention. The features are built like in
# src.fusion.run_lopo: X = standardised [DNN + cues], G = standardised gate signals,
# B1 = ridge on the standardised DNN angles, M1_ridge = DNN + ridge(X).

import json
from pathlib import Path

import numpy as np
import torch

from src.fusion import ResidualNet

NAMES = ["B0", "B1", "M1_ridge", "M1", "M2"]


def get_column(cues, name):
    return np.asarray(cues[name], dtype=np.float64).reshape(-1)


class DemoModels:
    def __init__(self, meta, m1, m2):
        self.meta = meta
        self.m1 = m1
        self.m2 = m2

    @classmethod
    def load(cls, model_dir="models/demo"):
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "meta.json").read_text())
        n_inputs = len(meta["dnn_cols"]) + len(meta["cue_cols"])
        m1 = ResidualNet(n_inputs, 0, meta["hidden"])
        m1.load_state_dict(torch.load(model_dir / "m1.pt", weights_only=True))
        m2 = ResidualNet(n_inputs, len(meta["gate_cols"]), meta["hidden"])
        m2.load_state_dict(torch.load(model_dir / "m2.pt", weights_only=True))
        return cls(meta, m1.eval(), m2.eval())

    @property
    def crop(self):
        return self.meta["crop"]

    def standardise(self, x, mean, std):
        return ((x - np.asarray(mean)) / np.asarray(std)).astype(np.float32)

    def predict_b1(self, dnn_angles):
        b1 = self.meta["b1"]
        dnn_std = self.standardise(dnn_angles, self.meta["d_mu"], self.meta["d_sd"])
        return dnn_std @ np.array(b1["coef"]).T + np.array(b1["intercept"])

    def predict_batch(self, dnn_angles, entropies, cues):
        meta = self.meta
        dnn_angles = np.asarray(dnn_angles, dtype=np.float64).reshape(-1, 2)
        entropies = np.asarray(entropies, dtype=np.float64).reshape(-1, 2)
        cue_values = np.stack([get_column(cues, c) for c in meta["cue_cols"]], axis=1)
        ent = {"l2cs_ent_a": entropies[:, 0], "l2cs_ent_b": entropies[:, 1]}
        gate_signals = np.stack([ent[g] if g in ent else get_column(cues, g) for g in meta["gate_cols"]], axis=1)

        out = {"B0": dnn_angles.copy()}
        out["B1"] = self.predict_b1(dnn_angles)
        X = self.standardise(np.concatenate([dnn_angles, cue_values], axis=1), meta["x_mu"], meta["x_sd"])
        ridge = meta["m1_ridge"]
        out["M1_ridge"] = dnn_angles + X @ np.array(ridge["coef"]).T + np.array(ridge["intercept"])
        dnn_t = torch.from_numpy(dnn_angles.astype(np.float32))
        X_t = torch.from_numpy(X)
        gate_t = torch.from_numpy(self.standardise(gate_signals, meta["g_mu"], meta["g_sd"]))
        with torch.no_grad():
            out["M1"] = self.m1(X_t, dnn_t)[0].numpy().astype(np.float64)
            m2_pred, weight = self.m2(X_t, dnn_t, gate_t)
        out["M2"] = m2_pred.numpy().astype(np.float64)
        out["M2_gate"] = weight.numpy()[:, 0].astype(np.float64)
        return out

    # one sample. the cue based models give None if a cue is NaN or missing
    def predict(self, dnn, ent, cues):
        meta = self.meta
        needed = list(meta["cue_cols"]) + [g for g in meta["gate_cols"] if not g.startswith("l2cs_ent")]
        values = [cues.get(c) if cues is not None else None for c in needed]
        cues_ok = all(v is not None and np.isfinite(v) for v in values)
        dnn_angles = np.asarray(dnn, dtype=np.float64).reshape(1, 2)
        if not cues_ok:
            basic = self.predict_batch_no_cues(dnn_angles)
            return {"B0": basic["B0"][0], "B1": basic["B1"][0], "M1_ridge": None, "M1": None, "M2": None,
                    "M2_gate": None}
        cue_dict = {c: [cues[c]] for c in needed}
        out = self.predict_batch(dnn_angles, np.asarray(ent, dtype=np.float64).reshape(1, 2), cue_dict)
        result = {name: out[name][0] for name in NAMES}
        result["M2_gate"] = float(out["M2_gate"][0])
        return result

    def predict_batch_no_cues(self, dnn_angles):
        return {"B0": dnn_angles.copy(), "B1": self.predict_b1(dnn_angles)}
