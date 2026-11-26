"""View selection shared with the measured early acquisition simulator."""
import math
import numpy as np
from core import wrap

ACTIVE_TURN_RATE = .65
DRIVE_SPEED = .22


def action_time(origin, target):
    shift = target[:2] - origin[:2]
    d = float(np.linalg.norm(shift))
    if d < .001:
        return abs(float(wrap(target[2]-origin[2]))) / ACTIVE_TURN_RATE
    bearing = math.atan2(shift[1], shift[0])
    return (abs(float(wrap(bearing-origin[2]))) + abs(float(wrap(target[2]-bearing)))) / ACTIVE_TURN_RATE + d/DRIVE_SPEED


class ViewPlanner:
    def __init__(self, reference):
        self.gallery = reference.poses_array()

    def proposals(self, position, seen, regions, evidence):
        if evidence:
            anchor = evidence[-1]
            guesses = [(anchor, 1.)]
        else:
            guesses = [((p["x"], p["y"], p["yaw"]), .86**i) for i,p in enumerate(regions)]
        shifts = [[0.,0.]]
        for distance in (.14, .28):
            for yaw in position[2]+np.arange(6)*math.pi/3:
                shifts.append([distance*math.cos(yaw),distance*math.sin(yaw)])
        angles = np.radians(np.array([-68,-45,-28,-16,-12,0,12,16,28,45,68]))+position[2]
        targets = np.array([[position[0]+dx,position[1]+dy,angle]
                            for dx,dy in shifts for angle in angles])
        history = np.asarray(seen)
        dx = targets[:,None,:2]-history[None,:,:2]
        dyaw = np.abs(wrap(targets[:,None,2]-history[None,:,2]))
        novel = ~((np.linalg.norm(dx,axis=2)<.09)&(dyaw<math.radians(11))).any(axis=1)
        targets = targets[novel & (np.linalg.norm(targets[:,:2],axis=1)<=1.)]
        if not len(targets):
            return []
        scores = np.zeros(len(targets))
        for (x,y,heading), weight in guesses:
            c,s=math.cos(heading),math.sin(heading)
            wx=x+c*targets[:,0]-s*targets[:,1]
            wy=y+s*targets[:,0]+c*targets[:,1]
            da=np.abs(wrap(targets[:,None,2]+heading-self.gallery[None,:,2]))
            dp=np.hypot(wx[:,None]-self.gallery[None,:,0],wy[:,None]-self.gallery[None,:,1])
            likelihood=np.exp(-.5*((dp/(.27 if evidence else .62))**2+(da/.39)**2)).max(axis=1)
            scores=np.maximum(scores,weight*likelihood)
        duration=np.array([action_time(position,target) for target in targets])
        if evidence:
            scores -= .12*duration
        else:
            # Prefer a new projection when a coarse hypothesis alone guides a probe.
            scores += .065*(np.linalg.norm(targets[:,:2]-position[:2],axis=1) > .09)
            scores -= .048*duration
        order=np.argsort(-scores,kind="stable")
        return [targets[i] for i in order]


def near_confirmations(pose, position, seen):
    for change in (12, -12, 24, -24):
        probe = pose.copy()
        probe[2] += math.radians(change)
        if abs(wrap(probe[2]-position[2])) > math.radians(52):
            continue
        if not any(np.linalg.norm(probe[:2]-view[:2]) < .09
                   and abs(wrap(probe[2]-view[2])) < math.radians(11) for view in seen):
            yield probe


def scan_step(current, seen):
    target=current.copy()
    for _ in range(24):
        target[2]+=math.radians(15)
        if not any(np.linalg.norm(target[:2]-p[:2])<.09 and abs(wrap(target[2]-p[2]))<math.radians(11)
                   for p in seen):
            return target
    return target
