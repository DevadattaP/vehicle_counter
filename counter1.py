import cv2
import numpy as np

class Config:
    """Configuration parameters for the challenge."""
    # Background Subtraction
    BS_HISTORY = 500
    BS_THRESHOLD = 50
    BS_SHADOWS = True
    
    # Classification Thresholds (Geometric)
    MIN_CONTOUR_AREA = 800  # Area in pixels to filter out noise/pedestrians
    MIN_ASPECT_RATIO = 0.5   # Ratio of Width/Height
    
    # Counting & Tracking
    MAX_DISAPPEARED_FRAMES = 10
    MAX_CENTROID_DISTANCE = 50 # Max pixels a vehicle moves between frames
    
    # Junction Tripwires (Example coordinates: [x1, y1, x2, y2])
    # For a junction, define lines at entry/exit points
    COUNTING_LINES = {
        "Route_A": [200, 500, 1000, 500],  # Horizontal line for Route A
        "Route_B": [400, 400, 900, 400],  # Horizontal line for Route B
        "Route_C": [1000, 270, 1000, 320],  # Vertical line for Route C
    }
    
    # Region of Interest for Density Calculation (Polygon coordinates)
    ROI_POLYGON = np.array([(200, 600), (1000, 600), (800, 200), (400, 200)])

class CentroidTracker:
    def __init__(self, max_disappeared=10):
        self.next_id = 0
        self.objects = {} # {id: (x, y)}
        self.disappeared = {}
        self.paths = {} # {id: [history of centroids]}
        self.max_disappeared = max_disappeared

    def register(self, centroid):
        self.objects[self.next_id] = centroid
        self.disappeared[self.next_id] = 0
        self.paths[self.next_id] = [centroid]
        self.next_id += 1

    def deregister(self, object_id):
        del self.objects[object_id]
        del self.disappeared[object_id]
        # Paths are kept slightly longer for intersection checks if needed

    def update(self, rects):
        if len(rects) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        input_centroids = np.zeros((len(rects), 2), dtype="int")
        for (i, (x, y, w, h)) in enumerate(rects):
            input_centroids[i] = (int(x + w / 2), int(y + h / 2))

        if len(self.objects) == 0:
            for i in range(len(input_centroids)):
                self.register(input_centroids[i])
        else:
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())

            # Distance-based matching
            D = np.linalg.norm(np.array(object_centroids)[:, np.newaxis] - input_centroids, axis=2)
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows = set()
            used_cols = set()

            for (row, col) in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                if D[row, col] > Config.MAX_CENTROID_DISTANCE:
                    continue

                object_id = object_ids[row]
                self.objects[object_id] = input_centroids[col]
                self.paths[object_id].append(tuple(input_centroids[col]))
                self.disappeared[object_id] = 0
                used_rows.add(row)
                used_cols.add(col)

            unused_rows = set(range(len(object_centroids))).difference(used_rows)
            unused_cols = set(range(len(input_centroids))).difference(used_cols)

            for row in unused_rows:
                object_id = object_ids[row]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

            for col in unused_cols:
                self.register(input_centroids[col])

        return self.objects

class TrafficAnalyzer:
    def __init__(self):
        self.fgbg = cv2.createBackgroundSubtractorMOG2(
            history=Config.BS_HISTORY, 
            varThreshold=Config.BS_THRESHOLD, 
            detectShadows=Config.BS_SHADOWS
        )
        self.tracker = CentroidTracker(max_disappeared=Config.MAX_DISAPPEARED_FRAMES)
        self.counts = {route: 0 for route in Config.COUNTING_LINES}
        self.counted_ids = set()

    def estimate_density(self, mask, roi):
        """Calculates area occupancy (vehicle pixels / total ROI area)."""
        roi_mask = np.zeros_like(mask)
        cv2.fillPoly(roi_mask, [roi], 255)
        roi_fg = cv2.bitwise_and(mask, roi_mask)
        
        occupied_pixels = cv2.countNonZero(roi_fg)
        total_roi_pixels = cv2.countNonZero(roi_mask)
        
        return (occupied_pixels / total_roi_pixels) * 100 if total_roi_pixels > 0 else 0

    def check_line_crossing(self, path, line_coords):
        if len(path) < 2:
            return False

        p1 = np.array(path[-2])
        p2 = np.array(path[-1])

        l1 = np.array(line_coords[:2])
        l2 = np.array(line_coords[2:])

        def ccw(A, B, C):
            return (B[0] - A[0]) * (C[1] - A[1]) - (B[1] - A[1]) * (C[0] - A[0]) > 0

        return (
            ccw(p1, l1, l2) != ccw(p2, l1, l2)
            and
            ccw(p1, p2, l1) != ccw(p1, p2, l2)
        )


    def process_frame(self, frame):
        # 1. Preprocessing
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (7, 7), 0)
        
        # 2. Background Subtraction
        fg_mask = self.fgbg.apply(blur)
        
        # 3. Mask Cleaning (Morphological ops)
        _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        dilated = cv2.dilate(thresh, kernel, iterations=2)
        closing = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # 4. Blob Analysis
        contours, _ = cv2.findContours(closing, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_rects = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > Config.MIN_CONTOUR_AREA:
                x, y, w, h = cv2.boundingRect(cnt)
                aspect_ratio = float(w) / h
                # Filter noise/pedestrians based on geometry
                if aspect_ratio > Config.MIN_ASPECT_RATIO:
                    valid_rects.append((x, y, w, h))
        
        # 5. Tracking & Directional Counting
        self.tracker.update(valid_rects)
        for obj_id, path in self.tracker.paths.items():
            if obj_id in self.counted_ids: continue
            
            for route, coords in Config.COUNTING_LINES.items():
                if self.check_line_crossing(path, coords):
                    self.counts[route] += 1
                    self.counted_ids.add(obj_id)

        # 6. Density Estimation
        density = self.estimate_density(closing, Config.ROI_POLYGON)
        
        return closing, self.counts, density

def main(video_path):
    cap = cv2.VideoCapture(video_path)
    analyzer = TrafficAnalyzer()
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        processed_mask, counts, density = analyzer.process_frame(frame)
        
        # Visualization
        for route, coords in Config.COUNTING_LINES.items():
            cv2.line(frame, (coords[0], coords[1]), (coords[2], coords[3]), (0, 255, 0), 2)
            cv2.putText(frame, f"{route}: {counts[route]}", (coords[0], coords[1]-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        cv2.putText(frame, f"Area Density: {density:.2f}%", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        cv2.imshow("Vehicle Count Challenge", frame)
        if cv2.waitKey(30) & 0xFF == ord('q'): break
        
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main("video.mp4")