"""Step 7.7 explanation records during training (D87).

RoundXAI is called after every aggregation with the current global model. It keeps Grad-CAM maps (true class,
Figshare test tumour images with expert masks, src/xai/audit.figshare_test_index) of the last `last` rounds, so
that maps averaged over the last 1, 5 and 10 released models can be scored at the end (post-processing of DP
releases costs no privacy). With per_round it also records, for every round, the top-15% IoU of each image, its
Grad-CAM pooled to 8 x 8 (cross-seed consistency) and the test-set softmax outputs, which the early-stopping
controls need. finish() adds the same metrics for the selected (best validation loss) model.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from src.xai import maps as M
from src.xai import metrics as X
from src.xai.audit import figshare_test_index

AVERAGES = (1, 5, 10)


class RoundXAI:
    def __init__(self, data, per_round: bool = False, last: int = 10, batch: int = 64, rounds: int | None = None):
        self.data, self.per_round, self.batch = data, per_round, batch
        # without per-round records, maps are needed only for the last `last` releases
        self.first = 1 if (per_round or rounds is None) else max(1, rounds - max(last, max(AVERAGES)) + 1)
        self.idx = figshare_test_index(data)
        self.dev = data.x.device
        self.masks = torch.as_tensor(data.masks[self.idx], device=self.dev)
        self.test_idx = data.idx("test")
        self.recent = deque(maxlen=max(last, max(AVERAGES)))
        self.rounds, self.iou, self.cam8, self.probs = [], [], [], []

    def maps(self, model) -> torch.Tensor:
        out = []
        for s in range(0, len(self.idx), self.batch):
            b = torch.as_tensor(self.idx[s:s + self.batch], device=self.dev)
            out.append(M.gradcam(model, self.data.x[b], self.data.y[b]).detach())
        model.zero_grad(set_to_none=True)
        return torch.cat(out) if out else torch.zeros((0,) + tuple(self.data.x.shape[-2:]), device=self.dev)

    def score(self, mp: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        iou = X.topk_iou(mp, self.masks).cpu().numpy().astype(np.float32)
        cam8 = F.adaptive_avg_pool2d(mp[:, None].float(), 8)[:, 0].cpu().numpy().astype(np.float16)
        return iou, cam8

    def __call__(self, model, t: int) -> None:
        if t < self.first:
            return
        was_training = model.training
        mp = self.maps(model)
        self.recent.append(mp.half().cpu())
        if self.per_round:
            iou, cam8 = self.score(mp)
            self.rounds.append(t)
            self.iou.append(iou)
            self.cam8.append(cam8)
            with torch.no_grad():
                model.eval()
                xt = self.data.x[torch.as_tensor(self.test_idx, device=self.dev)]
                p = torch.cat([F.softmax(model(xt[s:s + 256]).float(), 1) for s in range(0, len(xt), 256)])
            self.probs.append(p.cpu().numpy().astype(np.float16))
        model.train(was_training)

    def finish(self, best_model) -> dict:
        out = {"rows": self.idx.astype(np.int64), "test_rows": self.test_idx.astype(np.int64)}
        out["iou_best"], out["cam8_best"] = self.score(self.maps(best_model))
        for r in AVERAGES:
            if len(self.recent) >= r:
                avg = torch.stack(list(self.recent)[-r:]).float().mean(0).to(self.dev)
                out[f"iou_avg{r}"], out[f"cam8_avg{r}"] = self.score(avg)
        if self.per_round:
            out["rounds"] = np.asarray(self.rounds, np.int32)
            out["iou_rounds"] = np.stack(self.iou).astype(np.float16)
            out["cam8_rounds"] = np.stack(self.cam8)
            out["test_probs_rounds"] = np.stack(self.probs)
        return out
