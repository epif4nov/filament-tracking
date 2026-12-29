from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from filterpy.kalman import KalmanFilter
from filterpy.common import Q_discrete_white_noise
import tifffile

from time import perf_counter
from types import SimpleNamespace

CONFIG = dict(C=(2,2,15,3), D=(0.25,3,20,5), E=(0.25,3,20,3))

def predict(stack, snakes, out):
    root = Path(stack)
    a = SimpleNamespace(snakes=snakes, distance=5, coverage=.7)
    with tifffile.TiffFile(root) as f:
        n_frames, h, w = f.series[0].shape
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
            if t in by_frame or any(sid<=0 or len(p)<2 or sorted(x[0] for x in p)!=list(range(len(p))) for sid,p in buffer.items()):
                raise ValueError(f"Bad contour/frame {t}")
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
                raise
    if not (set(frames)==set(range(n_frames)) and not buffer): raise ValueError("Unexpected frame indexing")
    if not (all(len(row)==n_frames for row in rows)): raise ValueError("Unexpected track length")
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
            states[t,self.id] = self.kf.x.copy()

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




        # Convert both algorithms to frame -> {identity: polyline}.
        custom = defaultdict(dict)
        for tr in all_tracks:
            for t, pts in tr.history.items():
                custom[t][tr.id] = pts
        return custom


    states={}
    a.q,a.r,MAX_DISTANCE,MAX_MISSED=CONFIG['D']
    pred=run_tracker('D',0.)
    out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    lines=[];motion=[]
    for t,frame in sorted(pred.items()):
        for k,pts in frame.items():
            lines.extend((k,t,i,y,x,3) for i,(x,y) in enumerate(pts))
            if (t,k) in states:
                x,y,vx,vy=states[t,k]
                motion.append((k,t,x,y,vx,vy,x+vx,y+vy))
    pd.DataFrame(lines,columns='track_id frame point_index y x width'.split()).to_csv(out/'tracks.csv',index=False)
    pd.DataFrame(motion,columns='track_id frame x y vx vy next_x next_y'.split()).to_csv(out/'motion.csv',index=False)
if __name__=='__main__':
    import sys
    predict(*sys.argv[1:])
