import cv2
import numpy as np
from scipy.spatial import distance
from collections import OrderedDict

class CentroidTracker:
    def __init__(self, max_disappeared=15):
        self.next_id = 0
        self.objects = OrderedDict()
        self.trajectories = OrderedDict()
        self.disappeared = OrderedDict()
        self.max_disappeared = max_disappeared

    def register(self, centroid):
        self.objects[self.next_id] = centroid
        self.trajectories[self.next_id] = [centroid]
        self.disappeared[self.next_id] = 0
        self.next_id += 1

    def deregister(self, object_id):
        del self.objects[object_id]
        del self.trajectories[object_id]
        del self.disappeared[object_id]

    def update(self, centroids):
        if len(centroids) == 0:
            for obj_id in list(self.disappeared.keys()):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self.deregister(obj_id)
            return self.objects

        if len(self.objects) == 0:
            for c in centroids:
                self.register(c)
            return self.objects

        obj_ids = list(self.objects.keys())
        obj_centroids = list(self.objects.values())

        D = distance.cdist(obj_centroids, centroids)
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows, used_cols = set(), set()

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue

            obj_id = obj_ids[row]
            self.objects[obj_id] = centroids[col]
            self.trajectories[obj_id].append(centroids[col])
            self.disappeared[obj_id] = 0

            used_rows.add(row)
            used_cols.add(col)

        unused_rows = set(range(D.shape[0])) - used_rows
        unused_cols = set(range(D.shape[1])) - used_cols

        for row in unused_rows:
            obj_id = obj_ids[row]
            self.disappeared[obj_id] += 1
            if self.disappeared[obj_id] > self.max_disappeared:
                self.deregister(obj_id)

        for col in unused_cols:
            self.register(centroids[col])

        return self.objects

class MotionSegmenter:
    def __init__(self):
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=50, detectShadows=True
        )

    def get_foreground(self, frame):
        fg = self.bg_subtractor.apply(frame)
        _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
        return fg

class VehicleBlobExtractor:
    def __init__(self, min_area=500, max_area=15000):
        self.min_area = min_area
        self.max_area = max_area

    def extract(self, fg_mask):
        contours, _ = cv2.findContours(
            fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        centroids = []
        boxes = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if self.min_area < area < self.max_area:
                x, y, w, h = cv2.boundingRect(cnt)
                aspect_ratio = w / float(h)
                if 0.5 < aspect_ratio < 3.0:
                    cx, cy = x + w // 2, y + h // 2
                    centroids.append((cx, cy))
                    boxes.append((x, y, w, h))
        return centroids, boxes

class RouteClassifier:
    def __init__(self, exit_zones):
        """
        exit_zones: dict
        {
            "north": (x1, y1, x2, y2),
            "east":  (...),
            ...
        }
        """
        self.exit_zones = exit_zones
        self.route_counts = {k: 0 for k in exit_zones}

    def classify(self, trajectory):
        if len(trajectory) < 5:
            return None

        end_x, end_y = trajectory[-1]

        for route, (x1, y1, x2, y2) in self.exit_zones.items():
            if x1 <= end_x <= x2 and y1 <= end_y <= y2:
                return route
        return None

    def update_counts(self, tracker):
        for obj_id, traj in tracker.trajectories.items():
            route = self.classify(traj)
            if route:
                self.route_counts[route] += 1
                tracker.trajectories[obj_id] = []  # avoid recount

def run(video_path):
    cap = cv2.VideoCapture(video_path)

    segmenter = MotionSegmenter()
    extractor = VehicleBlobExtractor()
    tracker = CentroidTracker()

    exit_zones = {
        "north": (200, 0, 400, 100),
        "south": (200, 400, 400, 500),
        "east":  (400, 200, 500, 400),
        "west":  (0, 200, 100, 400)
    }

    route_classifier = RouteClassifier(exit_zones)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        fg = segmenter.get_foreground(frame)
        centroids, boxes = extractor.extract(fg)
        objects = tracker.update(centroids)

        route_classifier.update_counts(tracker)

        for obj_id, centroid in objects.items():
            cv2.circle(frame, centroid, 4, (0, 255, 0), -1)
            cv2.putText(frame, str(obj_id), centroid,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        cv2.imshow("Vehicle Count", frame)
        if cv2.waitKey(30) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    print("Final Route Counts:")
    for k, v in route_classifier.route_counts.items():
        print(f"{k}: {v}")

if __name__ == "__main__":
    video_path = "video.mp4"
    run(video_path)
