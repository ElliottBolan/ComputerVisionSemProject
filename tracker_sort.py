"""A minimal SORT tracker implementation (Kalman filter + IoU data association).

This is a concise, permissive reimplementation intended for educational and
scaffolding use. It supports feeding detections as [x1,y1,x2,y2,score] per frame
and returns tracked objects with persistent IDs.
"""
from __future__ import annotations
import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment


def iou(bb_test, bb_gt):
    # bb: [x1,y1,x2,y2]
    xx1 = np.maximum(bb_test[0], bb_gt[0])
    yy1 = np.maximum(bb_test[1], bb_gt[1])
    xx2 = np.minimum(bb_test[2], bb_gt[2])
    yy2 = np.minimum(bb_test[3], bb_gt[3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    inter = w * h
    area1 = (bb_test[2] - bb_test[0]) * (bb_test[3] - bb_test[1])
    area2 = (bb_gt[2] - bb_gt[0]) * (bb_gt[3] - bb_gt[1])
    union = area1 + area2 - inter
    return inter / (union + 1e-6)


def convert_bbox_to_z(bbox):
    # from [x1,y1,x2,y2] to [cx, cy, s, r]
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    # sanitize width/height
    eps = 1e-6
    w = float(w) if np.isfinite(w) else eps
    h = float(h) if np.isfinite(h) else eps
    if w <= 0:
        w = eps
    if h <= 0:
        h = eps
    cx = bbox[0] + w / 2.0
    cy = bbox[1] + h / 2.0
    s = w * h
    r = w / float(h + eps)
    return np.array([cx, cy, s, r]).reshape((4, 1))


def convert_x_to_bbox(x, score=None):
    # from state vector to [x1,y1,x2,y2]
    # ensure values are floats and finite
    eps = 1e-6
    cx = float(np.nan_to_num(x[0], nan=0.0, posinf=0.0, neginf=0.0))
    cy = float(np.nan_to_num(x[1], nan=0.0, posinf=0.0, neginf=0.0))
    s = float(np.nan_to_num(x[2], nan=eps, posinf=None, neginf=None))
    r = float(np.nan_to_num(x[3], nan=1.0, posinf=None, neginf=None))
    # clamp to sensible ranges
    if s <= 0:
        s = eps
    if r <= 0:
        r = 1.0
    # compute width/height safely
    w = np.sqrt(max(s * r, eps))
    h = max(s / (w + eps), eps)
    x1 = cx - w / 2.
    y1 = cy - h / 2.
    x2 = cx + w / 2.
    y2 = cy + h / 2.
    if score is None:
        return np.array([x1, y1, x2, y2]).reshape((1, 4))
    else:
        return np.array([x1, y1, x2, y2, score]).reshape((1, 5))


class KalmanBoxTracker:
    count = 0

    def __init__(self, bbox):
        # bbox: [x1,y1,x2,y2]
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        # state: [cx,cy,s,r, vx,vy, vs]
        dt = 1.
        self.kf.F = np.array([
            [1, 0, 0, 0, dt, 0, 0],
            [0, 1, 0, 0, 0, dt, 0],
            [0, 0, 1, 0, 0, 0, dt],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1],
        ])
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ])
        self.kf.R[2:, 2:] *= 10.
        self.kf.P[4:, 4:] *= 1000.
        self.kf.P *= 10.
        self.kf.Q[-1, -1] *= 0.01
        self.kf.x[:4] = convert_bbox_to_z(bbox)

        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0

    def update(self, bbox):
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        z = convert_bbox_to_z(bbox)
        self.kf.update(z)

    def predict(self):
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(convert_x_to_bbox(self.kf.x))
        return self.history[-1]

    def get_state(self):
        return convert_x_to_bbox(self.kf.x)[0]


class Sort:
    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []

    def update(self, dets=np.empty((0, 5))):
        # dets: N x 5 array [[x1,y1,x2,y2,score], ...]
        trks = np.zeros((len(self.trackers), 5))
        to_del = []
        ret = []
        for t, trk in enumerate(self.trackers):
            pos = trk.predict()[0]
            trks[t][:4] = pos
            trks[t][4] = 0

        # sanitize detections: remove any rows with non-finite values or invalid boxes
        if dets is None:
            dets = np.empty((0, 5))
        if dets.shape[0] > 0:
            good = []
            for i in range(dets.shape[0]):
                d = dets[i][:4]
                if not np.all(np.isfinite(d)):
                    continue
                x1, y1, x2, y2 = d
                if x2 <= x1 or y2 <= y1:
                    continue
                good.append(dets[i])
            if len(good) > 0:
                dets = np.vstack(good)
            else:
                dets = np.empty((0, 5))

        if dets.shape[0] > 0 and len(trks) > 0:
            iou_matrix = np.zeros((dets.shape[0], trks.shape[0]), dtype=np.float32)
            for d, det in enumerate(dets):
                for t, trk in enumerate(trks):
                    # guard against invalid tracker boxes
                    try:
                        i = iou(det[:4], trk[:4])
                    except Exception:
                        i = 0.0
                    if not np.isfinite(i):
                        i = 0.0
                    iou_matrix[d, t] = i
            # Replace any NaNs (can occur due to invalid boxes) with zeros so
            # the assignment solver doesn't fail. This is a robustness guard;
            # NaNs indicate problematic track state and are treated as no-overlap.
            if np.isnan(iou_matrix).any():
                iou_matrix = np.nan_to_num(iou_matrix, nan=0.0, posinf=0.0, neginf=0.0)
            try:
                matched = linear_sum_assignment(-iou_matrix)
                matched_indices = np.array(list(zip(matched[0], matched[1])))
            except Exception:
                matched_indices = np.empty((0, 2), dtype=int)
        else:
            matched_indices = np.empty((0, 2), dtype=int)

        unmatched_dets = []
        for d in range(dets.shape[0]):
            if matched_indices.shape[0] == 0 or d not in matched_indices[:, 0]:
                unmatched_dets.append(d)

        unmatched_trks = []
        for t in range(trks.shape[0]):
            if matched_indices.shape[0] == 0 or t not in matched_indices[:, 1]:
                unmatched_trks.append(t)

        # filter out low iou matches
        matches = []
        for m in matched_indices:
            if iou_matrix[m[0], m[1]] < self.iou_threshold:
                unmatched_dets.append(m[0])
                unmatched_trks.append(m[1])
            else:
                matches.append(m.reshape(1, 2))
        if len(matches) > 0:
            matches = np.concatenate(matches, axis=0)
        else:
            matches = np.empty((0, 2), dtype=int)

        # update matched trackers
        for m in matches:
            d, t = int(m[0]), int(m[1])
            self.trackers[t].update(dets[d][:4])

        # create and initialise new trackers for unmatched detections
        for i in unmatched_dets:
            trk = KalmanBoxTracker(dets[i][:4])
            self.trackers.append(trk)

        i = len(self.trackers)
        for trk in reversed(self.trackers):
            d = trk.get_state()
            if (trk.time_since_update < 1) and (trk.hit_streak >= self.min_hits or True):
                ret.append(np.concatenate((d, [trk.id])).reshape(1, -1))
            i -= 1
            # remove dead tracklet
            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)

        if len(ret) > 0:
            return np.concatenate(ret)
        return np.empty((0, 5))
