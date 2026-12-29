import argparse
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from filterpy.kalman import KalmanFilter
from filterpy.common import Q_discrete_white_noise
import tifffile

p = argparse.ArgumentParser()
p.add_argument('--snakes', default=r'data/processed/snake3.txt')
p.add_argument('--gt', default=r'data/synthetic_extracted/S0001/S0001')
p.add_argument('--distance', type=float, default=5)
p.add_argument('--coverage', type=float, default=0.7)
p.add_argument('--shape-weight', type=float, default=0.0)
p.add_argument('--q', type=float, default=0.25)
p.add_argument('--r', type=float, default=3)
p.add_argument('--max-distance', type=float, default=20)
p.add_argument('--max-missed', type=int, default=5)
p.add_argument('--velocity-weight', type=float, default=0)
p.add_argument('--cascade', choices=['off', 'full', 'two-stage'], default='full')
a = p.parse_args()
if not np.isfinite(a.velocity_weight) or a.velocity_weight < 0:
    p.error('--velocity-weight must be finite and nonnegative')
if not np.isfinite(a.shape_weight) or a.shape_weight < 0:
    p.error('--shape-weight must be finite and nonnegative')
root = Path(a.gt)
with tifffile.TiffFile(root / 'stack.tif') as f:
    n_frames, h, w = f.series[0].shape
MAX_DISTANCE = a.max_distance
MAX_MISSED = a.max_missed
frames = {}
by_frame = {}
buffer = defaultdict(list)
rows = []
in_tracks = False
for line in Path(a.snakes).read_text().splitlines():
    line = line.strip()
    if line == 'Tracks':
        in_tracks = True
        continue
    if in_tracks:
        if line:
            rows.append([int(x) for x in line.split()])
        continue
    if line.startswith('$frame'):
        t = int(line.split()[1])
        by_frame[t] = {sid: np.array([(x,h-1-y) for _,x,y in sorted(pts)]) for sid,pts in buffer.items() if len(pts)>=2}
        frames[t] = list(by_frame[t].values())
        buffer.clear()
        continue
    parts = line.split()
    if len(parts)==6:
        try:
            sid, idx = map(int, parts[:2]); x,y = map(float,parts[2:4])
            buffer[sid].append((idx,x,y))
        except ValueError:
            pass
assert set(frames)==set(range(n_frames)) and not buffer, 'Unexpected frame indexing'
assert all(len(row)==n_frames for row in rows), 'Unexpected track length'
def features(points):
    center = points.mean(axis=0)

    length = np.linalg.norm(
        np.diff(points, axis=0),
        axis=1
    ).sum()

    direction = points[-1] - points[0]

    angle = np.arctan2(
        direction[1], direction[0]
    ) % np.pi

    chord = np.linalg.norm(direction)

    curvature = 1 - chord / max(length, 1e-8)

    return center, length, angle, curvature


# Создание новой траектории
class Track:

    def __init__(self, track_id, points, t):
        self.id = track_id

        center, length, angle, curvature = features(points)

        self.length = length
        self.angle = angle
        self.curvature = curvature

        self.missed = 0

        self.history = {t: points}
        self.speeds = {t: 0.0}

        # Состояние: x, y, vx, vy
        self.kf = KalmanFilter(dim_x=4, dim_z=2)

        self.kf.x = np.array([
            center[0], center[1], 0., 0.
        ])

        self.kf.F = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])

        self.kf.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])

        self.kf.P = np.diag([4., 4., 25., 25.])
        self.kf.R = np.eye(2) * a.r

        self.kf.Q = Q_discrete_white_noise(
            dim=2,
            dt=1,
            var=a.q,
            block_size=2,
            order_by_dim=False
        )

    def predict(self):
        self.kf.predict()

    def update(self, points, t):
        center, length, angle, curvature = features(points)

        self.kf.update(center)

        self.length = length
        self.angle = angle
        self.curvature = curvature

        self.missed = 0
        self.history[t] = points

        self.speeds[t] = np.linalg.norm(
            self.kf.x[2:4]
        )


# Стоимость сопоставления
def matching_cost(track, detection, points, shape_weight, velocity_weight):

    center, length, angle, curvature = detection

    distance = np.linalg.norm(
        track.kf.x[:2] - center
    )

    if distance > MAX_DISTANCE:
        return 1e6

    length_diff = abs(
        track.length - length
    ) / max(track.length, length, 1)

    angle_diff = abs(track.angle - angle)

    angle_diff = min(
        angle_diff, np.pi - angle_diff
    )

    curvature_diff = abs(
        track.curvature - curvature
    )

    shape_cost = 0.0
    if shape_weight:
        previous = track.history[max(track.history)]
        predicted = previous + (track.kf.x[:2] - previous.mean(axis=0))
        distances = cdist(predicted, points)
        shape_cost = 0.5 * (distances.min(axis=0).mean() + distances.min(axis=1).mean())

    velocity_cost = 0.0
    if velocity_weight > 0 and len(track.history) >= 2:
        velocity = track.kf.x[2:4]
        previous = track.history[max(track.history)]
        displacement = center - previous.mean(axis=0)
        speed = np.linalg.norm(velocity)
        movement = np.linalg.norm(displacement)
        if speed > 1.0 and movement > 1.0:
            cosine = np.dot(velocity, displacement) / (speed * movement)
            velocity_cost = 1.0 - np.clip(cosine, -1.0, 1.0)

    return (
        distance
        + 5 * length_diff
        + 3 * angle_diff
        + 4 * curvature_diff
        + shape_weight * shape_cost
        + velocity_weight * velocity_cost
    )


# Основной алгоритм отслеживания
def run_tracker(name, shape_weight, velocity_weight=0.0, cascade="off"):
    active = []
    all_tracks = []
    next_id = 1

    for t in range(n_frames):

        detections = frames.get(t, [])
        detection_features = [
            features(p) for p in detections
        ]

        for track in active:
            track.predict()

        cost = np.full(
            (len(active), len(detections)),
            1e6
        )

        for i, track in enumerate(active):
            for j, detection in enumerate(detection_features):
                cost[i, j] = matching_cost(
                    track, detection, detections[j], shape_weight, velocity_weight
                )

        matched_tracks = set()
        matched_detections = set()

        # Match recent tracks first, using only remaining detections.
        if cascade == "full":
            groups = [[i for i, tr in enumerate(active) if tr.missed == age]
                      for age in sorted({tr.missed for tr in active})]
        elif cascade == "two-stage":
            groups = [[i for i, tr in enumerate(active) if tr.missed == 0],
                      [i for i, tr in enumerate(active) if tr.missed > 0]]
        else:
            groups = [list(range(len(active)))]

        for track_indices in groups:
            remaining = [j for j in range(len(detections))
                         if j not in matched_detections]
            if not track_indices or not remaining:
                continue
            subcost = cost[np.ix_(track_indices, remaining)]
            match_rows, match_cols = linear_sum_assignment(subcost)
            for row, col in zip(match_rows, match_cols):
                i, j = track_indices[row], remaining[col]
                if cost[i, j] >= 1e6:
                    continue
                active[i].update(detections[j], t)
                matched_tracks.add(i)
                matched_detections.add(j)

        for i, track in enumerate(active):

            if i not in matched_tracks:
                track.missed += 1

        active = [
            track for track in active
            if track.missed <= MAX_MISSED
        ]

        for j, points in enumerate(detections):

            if j not in matched_detections:

                track = Track(next_id, points, t)

                active.append(track)
                all_tracks.append(track)

                next_id += 1

        print(
            f"{name} | Frame {t + 1}/{n_frames} | "
            f"Detections: {len(detections)} | "
            f"Active: {len(active)}"
        )



    # Convert both algorithms to frame -> {identity: polyline}.
    custom = defaultdict(dict)
    for tr in all_tracks:
        for t, pts in tr.history.items():
            custom[t][tr.id] = pts
    return custom

custom_v1 = run_tracker("V1", 0.0)
custom_v2 = run_tracker("V2", a.shape_weight)
custom_v4 = run_tracker("V4", a.shape_weight, a.velocity_weight)
custom_v5 = run_tracker("V5", a.shape_weight, a.velocity_weight, a.cascade)
invalid = [(t,sid) for row in rows for t,sid in enumerate(row) if sid and sid not in by_frame.get(t,{})]
refs = [(t,sid) for row in rows for t,sid in enumerate(row) if sid]
duplicates = len(refs)-len(set(refs))
baseline_ok = bool(refs) and not invalid and not duplicates
if not baseline_ok:
    print(f"TSOAX baseline skipped: {len(invalid)} invalid references, {duplicates} duplicate references, {len(refs)} total references.")
else:
    baseline = defaultdict(dict)
    used = set()
    for tid, row in enumerate(rows,1):
        for t,sid in enumerate(row):
            if sid:
                assert sid in by_frame[t], (t,sid)
                assert (t,sid) not in used, (t,sid)
                used.add((t,sid))
                baseline[t][tid] = by_frame[t][sid]
    # Equal-detection baseline: unassociated contours get unique singleton IDs.
    fair = defaultdict(dict, {t:dict(v) for t,v in baseline.items()})
    next_id = len(rows)+1
    for t, contours in by_frame.items():
        for sid,pts in contours.items():
            if (t,sid) not in used:
                fair[t][next_id] = pts
                next_id += 1

gt = defaultdict(dict)
df = pd.read_csv(root / 'tracks.csv')
for (t,tid), g in df.groupby(['frame','track_id']):
    gt[t][tid] = g.sort_values('point_index')[['x','y']].to_numpy()

def evaluate(name, pred):
    pairs = Counter(); last = {}; tp=fp=fn=sw=0
    for t in range(n_frames):
        g=gt[t]; q=pred[t]; gi=list(g); qi=list(q)
        cost=np.full((len(gi),len(qi)),1e6)
        for i,k in enumerate(gi):
            for j,l in enumerate(qi):
                d=cdist(g[k],q[l]); u=d.min(axis=0); v=d.min(axis=1)
                if min((u<=a.distance).mean(),(v<=a.distance).mean())>=a.coverage:
                    cost[i,j]=(u.mean()+v.mean())/2
        matches=[]
        if cost.size:
            ii,jj=linear_sum_assignment(cost)
            matches=[(gi[i],qi[j]) for i,j in zip(ii,jj) if cost[i,j]<1e6]
        tp+=len(matches); fp+=len(q)-len(matches); fn+=len(g)-len(matches)
        for k,l in matches:
            pairs[k,l]+=1
            sw+=int(k in last and last[k]!=l)
            last[k]=l
    ng=tp+fn; npred=tp+fp
    gids=sorted({k for g in gt.values() for k in g}); pids=sorted({k for q in pred.values() for k in q})
    # Global identity assignment using framewise accepted matches (proxy IDF1).
    m=np.array([[pairs[k,l] for l in pids] for k in gids]).reshape(len(gids),len(pids))
    ii,jj=linear_sum_assignment(-m)
    idtp=m[ii,jj].sum()
    print(f'\n{name}: GT={ng} Pred={npred} TP={tp} FP={fp} FN={fn}')
    print(f'Precision={tp/max(npred,1):.4f} Recall={tp/max(ng,1):.4f} F1={2*tp/max(ng+npred,1):.4f}')
    print(f'IDF1_proxy={2*idtp/max(ng+npred,1):.4f} ID_switches={sw} MOTA_proxy={1-(fp+fn+sw)/max(ng,1):.4f}')

if baseline_ok:
    evaluate('TSOAX exported', baseline)
    evaluate('TSOAX equal detections', fair)
evaluate('Custom V1', custom_v1)
evaluate(f'Custom V2 (shape weight={a.shape_weight:g})', custom_v2)

evaluate(f'Custom V4 (velocity weight={a.velocity_weight:g})', custom_v4)

evaluate(f"Custom V5 (cascade={a.cascade})", custom_v5)
