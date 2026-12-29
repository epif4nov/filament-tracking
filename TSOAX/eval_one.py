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

def evaluate_one(gt, snakes):
    root = Path(gt)
    a = SimpleNamespace(snakes=snakes, distance=5, coverage=.7)
    with tifffile.TiffFile(root / 'stack.tif') as f:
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

    invalid = [(t,sid) for row in rows for t,sid in enumerate(row) if sid and sid not in by_frame.get(t,{})]
    refs = [(t,sid) for row in rows for t,sid in enumerate(row) if sid]
    duplicates = len(refs)-len(set(refs))
    baseline_ok = bool(refs) and not invalid and not duplicates
    if not baseline_ok:
        raise ValueError(f"TSOAX baseline skipped: {len(invalid)} invalid references, {duplicates} duplicate references, {len(refs)} total references.")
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


    if not gt or not set(gt)<=set(frames) or df.duplicated(['frame','track_id','point_index']).any():
        raise ValueError('Bad GT indices')
    for data in (gt,by_frame):
        if any(not np.isfinite(p).all() for f in data.values() for p in f.values()):
            raise ValueError('Non-finite coordinates')
    centers = {(t,k):p.mean(0) for t,g in gt.items() for k,p in g.items()}
    cache = {}
    results=[]
    for name in 'ABCDE':
        states={}
        elapsed=None
        if name in CONFIG:
            a.q,a.r,MAX_DISTANCE,MAX_MISSED=CONFIG[name]
            start=perf_counter()
            pred=run_tracker(name,0.)
            elapsed=perf_counter()-start
        else:
            pred=baseline if name=='A' else fair
        errors=defaultdict(list)
        angles=[]
        gaps=set()
        fragments=0
        feasible=Counter()
        pairs = Counter(); last = {}; tp=fp=fn=sw=0
        for t in range(n_frames):
            g=gt[t]; q=pred[t]; gi=list(g); qi=list(q)
            cost=np.full((len(gi),len(qi)),1e6)
            for i,k in enumerate(gi):
                for j,l in enumerate(qi):
                    key=t,k,id(q[l])
                    if key not in cache:
                        p,r=g[k],q[l]
                        cache[key]=1e6
                        if np.all(p.min(0)<=r.max(0)+5) and np.all(r.min(0)<=p.max(0)+5):
                            d=cdist(p,r)
                            u,v=d.min(0),d.min(1)
                            if min((u<=5).mean(),(v<=5).mean())>=.7:
                                cache[key]=(u.mean()+v.mean())/2
                    cost[i,j]=cache[key]
                    if cost[i,j]<1e6:
                        feasible[k,l]+=1
            matches=[]
            if cost.size:
                ii,jj=linear_sum_assignment(cost)
                matches=[(gi[i],qi[j]) for i,j in zip(ii,jj) if cost[i,j]<1e6]
            tp+=len(matches); fp+=len(q)-len(matches); fn+=len(g)-len(matches)
            gaps.update((set(g)&set(last))-{k for k,l in matches})
            for k,l in matches:
                fragments+=int(k in gaps)
                gaps.discard(k)
                if (t,l) in states and l in pred[t-1] and (t-1,k) in centers:
                    x=states[t,l]
                    v=centers[t,k]-centers[t-1,k]
                    errors['velocity'].append(np.linalg.norm(x[2:]-v))
                    den=np.linalg.norm(v)*np.linalg.norm(x[2:])
                    if den>1e-10:
                        angles.append(np.degrees(np.arccos(np.clip(v@x[2:]/den,-1,1))))
                    if (t+1,k) in centers:
                        target=centers[t+1,k]
                        z=q[l].mean(0)
                        errors['kalman'].append(np.linalg.norm(x[:2]+x[2:]-target))
                        errors['static'].append(np.linalg.norm(z-target))
                        errors['linear'].append(np.linalg.norm(2*z-pred[t-1][l].mean(0)-target))
                pairs[k,l]+=1
                sw+=int(k in last and last[k]!=l)
                last[k]=l
        ng=tp+fn; npred=tp+fp
        gids=sorted({k for g in gt.values() for k in g}); pids=sorted({k for q in pred.values() for k in q})
        # Global identity assignment using framewise accepted matches (proxy IDF1).
        m=np.array([[pairs[k,l] for l in pids] for k in gids]).reshape(len(gids),len(pids))
        ii,jj=linear_sum_assignment(-m)
        idtp=m[ii,jj].sum()

        m=np.array([[feasible[k,l] for l in pids] for k in gids])
        res=dict(algorithm=name,TP=tp,FP=fp,FN=fn,Precision=tp/max(npred,1),
                 Recall=tp/ng,F1=2*tp/(ng+npred),IDF1_proxy=2*idtp/(ng+npred),
                 IDF1_polyline=2*m[linear_sum_assignment(-m)].sum()/(ng+npred),
                 ID_switches=sw,MOTA_proxy=1-(fp+fn+sw)/ng,tracks=len(pids),
                 fragments=fragments,seconds=elapsed,n_velocity=len(errors['velocity']),
                 n_prediction=len(errors['kalman']),direction_deg=np.mean(angles) if angles else None,
                 n_direction=len(angles))
        for key in ('velocity','kalman','static','linear'):
            vals=errors[key]
            res[key+'_MAE']=np.mean(vals) if vals else None
            res[key+'_RMSE']=np.sqrt(np.mean(np.square(vals))) if vals else None
        results.append(res)
    return results

if __name__=='__main__':
    import sys
    print(pd.DataFrame(evaluate_one(*sys.argv[1:])).to_string(index=False))
