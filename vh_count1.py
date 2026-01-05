import cv2
import os
import numpy as np
from scipy import ndimage
from sklearn.cluster import DBSCAN
from collections import defaultdict, deque
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Any, Optional
import warnings
warnings.filterwarnings('ignore')
from scipy.optimize import linear_sum_assignment

class VideoProcessor:
    """Handles video loading and preprocessing"""
    
    def __init__(self, video_path: str):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Video loaded: {self.width}x{self.height}, {self.fps} FPS, {self.total_frames} frames")
        
    def get_frame(self, frame_num: int = None):
        """Get specific frame or next frame"""
        if frame_num is not None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        
        ret, frame = self.cap.read()
        if ret:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return None
    
    def get_frame_gray(self, frame_num: int = None):
        """Get grayscale frame"""
        frame = self.get_frame(frame_num)
        if frame is not None:
            return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        return None
    
    def release(self):
        self.cap.release()

class MotionAnalyzer:
    """Analyzes motion using optical flow and background subtraction"""
    
    def __init__(self):
        self.prev_gray = None
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=25, detectShadows=True
        )
        
    def calculate_optical_flow(self, current_gray):
        """Calculate dense optical flow"""
        if self.prev_gray is None:
            self.prev_gray = current_gray
            return None
            
        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray, current_gray, None,
            0.5, 3, 15, 3, 5, 1.2, 0
        )
        
        self.prev_gray = current_gray.copy()
        return flow
    
    def get_motion_mask(self, frame):
        """Get foreground mask using background subtraction"""
        # Convert to BGR for OpenCV
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        fg_mask = self.background_subtractor.apply(frame_bgr)
        
        # Remove shadows (value=127 in MOG2)
        fg_mask[fg_mask == 127] = 0
        
        # Apply morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        
        return fg_mask
    
    def extract_motion_vectors(self, flow, mask=None, step=8):
        """Extract motion vectors from optical flow"""
        if mask is not None and cv2.countNonZero(mask) < 50:
            return np.empty((0, 3), dtype=np.float32), np.empty((0, 2), dtype=np.float32)

        if flow is None:
            return np.array([]), np.array([])
            
        h, w = flow.shape[:2]
        vectors = []
        positions = []
        
        for y in range(0, h, step):
            for x in range(0, w, step):
                if mask is not None and mask[y, x] == 0:
                    continue
                    
                dx, dy = flow[y, x]
                magnitude = np.sqrt(dx*dx + dy*dy)
                
                if magnitude > 0.5:  # Threshold to filter noise
                    vectors.append([dx, dy, magnitude])
                    positions.append([x, y])
        
        if len(vectors) == 0:
            return np.array([]), np.array([])
        
        return np.array(vectors), np.array(positions)

class VehicleSegmenter:
    """Segments vehicles using motion and appearance features"""
    
    def __init__(self, min_area=100, max_area=5000):
        self.min_area = min_area
        self.max_area = max_area
        
    def cluster_vehicles(self, motion_vectors, positions, eps=15, min_samples=5):
        """Cluster moving objects using DBSCAN"""
        if len(positions) < min_samples:
            return []
            
        # Combine position and motion features
        features = np.hstack([positions, motion_vectors[:, 2:3]])
        
        # Normalize features
        features_norm = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-8)
        
        # Apply DBSCAN clustering
        try:
            clustering = DBSCAN(eps=eps, min_samples=min_samples)
            labels = clustering.fit_predict(features_norm)
            
            # Group points by cluster
            clusters = {}
            for idx, label in enumerate(labels):
                if label != -1:  # Ignore noise
                    if label not in clusters:
                        clusters[label] = []
                    clusters[label].append(idx)
            
            return clusters
        except:
            return []
    
    def extract_blobs_from_mask(self, mask):
        """Extract connected components from motion mask"""
        # Find contours
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        blobs = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.min_area < area < self.max_area:
                x, y, w, h = cv2.boundingRect(contour)
                centroid = np.array([x + w//2, y + h//2])
                aspect_ratio = w / (h + 1e-8)
                
                blobs.append({
                    'contour': contour,
                    'bbox': (x, y, w, h),
                    'centroid': centroid,
                    'area': area,
                    'aspect_ratio': aspect_ratio
                })
        
        return blobs
    
    def filter_vehicle_blobs(self, blobs):
        """Filter blobs to keep only vehicle-like ones"""
        vehicle_blobs = []
        
        for blob in blobs:
            # Filter by aspect ratio (vehicles are typically longer than tall)
            if 1.2 < blob['aspect_ratio'] < 5.0:
                # Filter by area consistency
                if 200 < blob['area'] < 3000:
                    vehicle_blobs.append(blob)
        
        return vehicle_blobs

class VehicleTracker:
    """Tracks vehicles across frames"""
    
    def __init__(self, max_disappeared=10):
        self.next_id = 0
        self.vehicles = {}  # vehicle_id -> centroid (numpy array)
        self.disappeared = {}
        self.max_disappeared = max_disappeared
        self.tracks_history = defaultdict(list)
        
    def update(self, detections):
        """Update tracker with new detections"""
        # Convert detections to numpy array if they aren't already
        if len(detections) > 0 and isinstance(detections[0], (tuple, list)):
            detections = [np.array(det) for det in detections]
        
        # Initialize with empty detections
        if len(detections) == 0:
            # Mark all vehicles as disappeared
            for vehicle_id in list(self.disappeared.keys()):
                self.disappeared[vehicle_id] += 1
                if self.disappeared[vehicle_id] > self.max_disappeared:
                    self.remove_vehicle(vehicle_id)
            return self.vehicles
        
        # If no current vehicles, register all detections
        if len(self.vehicles) == 0:
            for centroid in detections:
                self.register_vehicle(centroid)
        else:
            # Calculate distances between existing vehicles and new detections
            vehicle_ids = list(self.vehicles.keys())
            vehicle_centroids = list(self.vehicles.values())
            
            D = np.zeros((len(vehicle_centroids), len(detections)), dtype=np.float32)
            
            for i, centroid1 in enumerate(vehicle_centroids):
                for j, centroid2 in enumerate(detections):
                    D[i, j] = np.linalg.norm(centroid1 - centroid2)
            
            # Hungarian algorithm for optimal assignment
            row_ind, col_ind = linear_sum_assignment(D)
            
            matched_vehicles = set()
            matched_detections = set()
            
            # Update matched vehicles
            for i, j in zip(row_ind, col_ind):
                if D[i, j] < 50:  # Maximum distance threshold
                    vehicle_id = vehicle_ids[i]
                    self.vehicles[vehicle_id] = detections[j]
                    self.tracks_history[vehicle_id].append(detections[j])
                    if len(self.tracks_history[vehicle_id]) > 25:   # cap history
                        self.tracks_history[vehicle_id].pop(0)
                    self.disappeared[vehicle_id] = 0
                    matched_vehicles.add(vehicle_id)
                    matched_detections.add(j)
            
            # Handle disappeared vehicles
            for i, vehicle_id in enumerate(vehicle_ids):
                if vehicle_id not in matched_vehicles:
                    self.disappeared[vehicle_id] += 1
                    if self.disappeared[vehicle_id] > self.max_disappeared:
                        self.remove_vehicle(vehicle_id)
            
            # Register new detections
            for j, centroid in enumerate(detections):
                if j not in matched_detections:
                    self.register_vehicle(centroid)
        
        return self.vehicles
    
    def register_vehicle(self, centroid):
        """Register a new vehicle"""
        if isinstance(centroid, (tuple, list)):
            centroid = np.array(centroid)
        
        self.vehicles[self.next_id] = centroid
        self.tracks_history[self.next_id].append(centroid)
        self.disappeared[self.next_id] = 0
        self.next_id += 1
    
    def remove_vehicle(self, vehicle_id):
        if vehicle_id in self.vehicles:
            del self.vehicles[vehicle_id]
        if vehicle_id in self.disappeared:
            del self.disappeared[vehicle_id]
        if vehicle_id in self.tracks_history:
            del self.tracks_history[vehicle_id]
    
    def get_active_count(self):
        """Get count of currently active vehicles"""
        return len(self.vehicles)

class RouteAnalyzer:
    """Analyzes vehicle routes and directions"""
    
    def __init__(self, counting_lines=None):
        self.counting_lines = counting_lines or []
        self.vehicle_routes = defaultdict(list)
        self.counts = defaultdict(int)
        
    def add_counting_line(self, line, route_name):
        """Add a virtual counting line"""
        self.counting_lines.append({
            'line': line,
            'name': route_name,
            'count': 0
        })
    
    def check_line_crossing(self, track_history, line):
        """Check if a vehicle crossed a counting line"""
        if len(track_history) < 2:
            return False
            
        (x1, y1), (x2, y2) = line
        line_vec = np.array([x2 - x1, y2 - y1])
        line_len = np.linalg.norm(line_vec)
        if line_len == 0:
            return False
        line_vec = line_vec / line_len
        
        for i in range(1, len(track_history)):
            p1 = track_history[i-1]
            p2 = track_history[i]
            
            seg_vec = np.array([p2[0] - p1[0], p2[1] - p1[1]])
            
            # Check intersection
            denom = -seg_vec[1] * line_vec[0] + seg_vec[0] * line_vec[1]
            if abs(denom) < 1e-8:
                continue
                
            t = (-(p1[0] - x1) * line_vec[1] + (p1[1] - y1) * line_vec[0]) / denom
            u = ( seg_vec[1] * (p1[0] - x1) - seg_vec[0] * (p1[1] - y1)) / denom
            
            if 0 <= t <= 1 and 0 <= u <= 1:
                return True
        
        return False
    
    def analyze_routes(self, tracks_history):
        """Analyze which routes vehicles took"""
        route_assignments = {}
        
        for vehicle_id, track in tracks_history.items():
            if len(track) < 10:  # Need sufficient track history
                continue
                
            # Check counting lines
            for line_info in self.counting_lines:
                if self.check_line_crossing(track, line_info['line']):
                    route_assignments[vehicle_id] = line_info['name']
                    line_info['count'] += 1
                    break
        
        return route_assignments

class DensityEstimator:
    """Estimates vehicle density"""
    
    def __init__(self, frame_shape):
        self.frame_shape = frame_shape
        self.density_map = np.zeros(frame_shape[:2], dtype=np.float32)
        
    def update_density_map(self, vehicles_positions):
        """Update density map with current vehicle positions"""
        current_density = np.zeros(self.frame_shape[:2], dtype=np.float32)
        
        for centroid in vehicles_positions:
            if centroid is None:
                continue
            x, y = int(centroid[0]), int(centroid[1])
            if 0 <= x < self.frame_shape[1] and 0 <= y < self.frame_shape[0]:
                # Add Gaussian blob at vehicle position
                size = 15
                yy, xx = np.ogrid[-size:size+1, -size:size+1]
                mask = xx**2 + yy**2 <= size**2
                
                y_start = max(0, y - size)
                y_end = min(self.frame_shape[0], y + size + 1)
                x_start = max(0, x - size)
                x_end = min(self.frame_shape[1], x + size + 1)
                
                mask_y_start = max(0, size - y)
                mask_y_end = mask.shape[0] - max(0, y + size + 1 - self.frame_shape[0])
                mask_x_start = max(0, size - x)
                mask_x_end = mask.shape[1] - max(0, x + size + 1 - self.frame_shape[1])
                
                if y_start < y_end and x_start < x_end:
                    current_density[y_start:y_end, x_start:x_end] += \
                        mask[mask_y_start:mask_y_end, mask_x_start:mask_x_end].astype(float)
        
        # Update cumulative density map
        self.density_map = 0.9 * self.density_map + 0.1 * current_density
        
        return current_density
    
    def get_density_metrics(self, roi_mask=None):
        """Calculate density metrics"""
        if roi_mask is None:
            roi_mask = np.ones(self.density_map.shape, dtype=bool)
        
        density_in_roi = self.density_map[roi_mask]
        
        if len(density_in_roi) == 0:
            return {
                'mean_density': 0,
                'max_density': 0,
                'density_percentage': 0
            }
        
        metrics = {
            'mean_density': np.mean(density_in_roi),
            'max_density': np.max(density_in_roi),
            'density_percentage': np.sum(density_in_roi > 0.1) / np.sum(roi_mask) * 100
        }
        
        return metrics

class VehicleCounter:
    """Main class coordinating all components"""
    
    def __init__(self, video_path, config=None):
        self.config = config or {}
        self.video_processor = VideoProcessor(video_path)
        self.motion_analyzer = MotionAnalyzer()
        self.segmenter = VehicleSegmenter()
        self.tracker = VehicleTracker()
        self.route_analyzer = RouteAnalyzer()
        self.density_estimator = DensityEstimator(
            (self.video_processor.height, self.video_processor.width)
        )
        
        self.frame_count = 0
        self.vehicle_counts = []
        self.density_metrics_history = []
        
    def setup_routes(self, routes_config):
        """Setup counting lines for different routes"""
        for route_name, line in routes_config.items():
            self.route_analyzer.add_counting_line(line, route_name)
    
    def process_frame(self, frame):
        """Process a single frame"""
        self.frame_count += 1
        
        # Skip frames for efficiency (process every 3rd frame)
        if self.frame_count % 3 != 0:
            return None
            
        # Convert to grayscale for optical flow
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        
        # Get motion information
        flow = self.motion_analyzer.calculate_optical_flow(gray)
        motion_mask = self.motion_analyzer.get_motion_mask(frame)
        
        all_detections = []
        
        # Extract motion vectors and cluster
        if flow is not None:
            vectors, positions = self.motion_analyzer.extract_motion_vectors(
                flow, motion_mask, step=10
            )
            
            # Cluster moving objects
            if len(positions) > 0:
                clusters = self.segmenter.cluster_vehicles(vectors, positions)
                
                # Get cluster centroids as vehicle detections
                values = clusters.values() if isinstance(clusters, dict) else clusters
                for cluster_indices in values:
                    cluster_positions = positions[cluster_indices]
                    centroid = np.mean(cluster_positions, axis=0)
                    all_detections.append(centroid)
        
        # Also use blob detection from motion mask
        blobs = self.segmenter.extract_blobs_from_mask(motion_mask)
        vehicle_blobs = self.segmenter.filter_vehicle_blobs(blobs)
        
        for blob in vehicle_blobs:
            all_detections.append(blob['centroid'])
        
        # Remove duplicates (nearby detections)
        unique_detections = []
        for det in all_detections:
            det = np.array(det)
            if len(unique_detections) == 0:
                unique_detections.append(det)
            else:
                # Convert to numpy for distance calculation
                distances = [np.linalg.norm(det - ud) for ud in unique_detections]
                if min(distances) > 20:  # Minimum distance threshold
                    unique_detections.append(det)
        
        # Update tracker
        self.tracker.update(unique_detections)
        
        # Update density estimator
        current_density = self.density_estimator.update_density_map(
            list(self.tracker.vehicles.values())
        )
        
        # Get density metrics
        density_metrics = self.density_estimator.get_density_metrics()
        self.density_metrics_history.append(density_metrics)
        
        # Store count
        self.vehicle_counts.append(len(self.tracker.vehicles))
        
        # Analyze routes
        route_assignments = self.route_analyzer.analyze_routes(
            self.tracker.tracks_history
        )
        
        return {
            'frame': frame,
            'vehicle_count': len(self.tracker.vehicles),
            'detections': unique_detections,
            'tracks': dict(self.tracker.vehicles),
            'density_map': current_density,
            'density_metrics': density_metrics,
            'route_assignments': route_assignments,
            'motion_mask': motion_mask
        }

    def process_video(self, max_frames=None, visualize=False, ret_result=True):
        """Process entire video"""
        frame_num = 0
        results = []
        
        while True:
            if max_frames and frame_num >= max_frames:
                break
                
            frame = self.video_processor.get_frame()
            if frame is None:
                break
            
            result = self.process_frame(frame)
            if result is not None:
                if ret_result:
                    results.append(result)
                
                if visualize:
                    self.visualize_frame(result)
            
            frame_num += 1
            
            # Print progress
            if frame_num % 30 == 0:
                print(f"Processed {frame_num} frames...")

        if ret_result:
            return results

    def visualize_frame(self, result):
        """Visualize processing results"""
        frame = result['frame'].copy()
        
        # Draw vehicle detections
        for det in result['detections']:
            x, y = int(det[0]), int(det[1])
            cv2.circle(frame, (x, y), 10, (0, 255, 0), 2)
        
        # Draw tracks
        for vehicle_id, centroid in result['tracks'].items():
            x, y = int(centroid[0]), int(centroid[1])
            cv2.circle(frame, (x, y), 5, (255, 0, 0), -1)
            cv2.putText(frame, str(vehicle_id), (x-10, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Draw counting lines
        for line_info in self.route_analyzer.counting_lines:
            (x1, y1), (x2, y2) = line_info['line']
            cv2.line(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, line_info['name'], (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Display counts
        cv2.putText(frame, f"Vehicles: {result['vehicle_count']}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, 
                   f"Density: {result['density_metrics']['mean_density']:.2f}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Show frame
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        cv2.imshow('Vehicle Counting', frame_bgr)
        
        # Show motion mask
        mask_resized = cv2.resize(result['motion_mask'], (frame.shape[1]//2, frame.shape[0]//2))
        cv2.imshow('Motion Mask', mask_resized)
        
        # Show density map
        density_display = cv2.applyColorMap(
            (result['density_map'] * 255).astype(np.uint8), 
            cv2.COLORMAP_JET
        )
        density_display = cv2.resize(density_display, (frame.shape[1]//2, frame.shape[0]//2))
        cv2.imshow('Density Map', density_display)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            return False
        
        return True
    
    def get_final_report(self):
        """Generate final report"""
        if not self.vehicle_counts:
            return {}
        
        # Calculate statistics
        vehicle_counts_array = np.array(self.vehicle_counts)
        
        # Route counts
        route_counts = {}
        for line_info in self.route_analyzer.counting_lines:
            route_counts[line_info['name']] = line_info['count']
        
        report = {
            'total_unique_vehicles': self.tracker.next_id,
            'average_vehicles_per_frame': np.mean(vehicle_counts_array),
            'max_vehicles_per_frame': np.max(vehicle_counts_array),
            'min_vehicles_per_frame': np.min(vehicle_counts_array),
            'route_counts': route_counts,
            'total_vehicle_presence': np.sum(vehicle_counts_array),
            'density_metrics': {
                'average_density': np.mean([m['mean_density'] for m in self.density_metrics_history]),
                'peak_density': np.max([m['max_density'] for m in self.density_metrics_history]),
                'average_percentage': np.mean([m['density_percentage'] for m in self.density_metrics_history])
            } if self.density_metrics_history else {}
        }
        
        return report
    
    def cleanup(self):
        """Cleanup resources"""
        self.video_processor.release()
        cv2.destroyAllWindows()

def run_demo_with_sample():
    """Run a demo with a sample video or create a test video"""
    import os
    
    # Check if we have a video file
    test_video = "traffic_video.mp4"
    
    if not os.path.exists(test_video):
        print(f"Warning: {test_video} not found. Creating a synthetic test video...")
        create_test_video(test_video)
    
    # Example configuration
    config = {
        'min_area': 100,
        'max_area': 5000,
        'tracking_max_disappeared': 10
    }
    
    # Define counting lines for routes (adjust based on your video)
    # These are example coordinates - adjust them for your actual video
    routes_config = {
        'Northbound': ((400, 0), (400, 720)),
        'Southbound': ((600, 0), (600, 720)),
        'Eastbound': ((0, 300), (1280, 300)),
        'Westbound': ((0, 400), (1280, 400))
    }
    
    try:
        # Initialize counter
        counter = VehicleCounter(test_video, config)
        counter.setup_routes(routes_config)
        
        # Process video (limit to 150 frames for demo)
        print("Processing video...")
        results = counter.process_video(max_frames=150, visualize=True)
        
        if not results:
            print("No frames processed. Check video file.")
            return
        
        # Generate report
        report = counter.get_final_report()
        
        print("\n" + "="*50)
        print("VEHICLE COUNTING REPORT")
        print("="*50)
        print(f"\n📊 Detection Statistics:")
        print(f"   Total unique vehicles detected: {report['total_unique_vehicles']}")
        print(f"   Average vehicles per frame: {report['average_vehicles_per_frame']:.2f}")
        print(f"   Maximum vehicles in a frame: {report['max_vehicles_per_frame']}")
        print(f"   Minimum vehicles in a frame: {report['min_vehicles_per_frame']}")
        print(f"   Total vehicle presence: {report['total_vehicle_presence']}")
        
        print(f"\n🛣️  Route-wise Counts:")
        if report['route_counts']:
            for route, count in report['route_counts'].items():
                print(f"   {route}: {count} vehicles")
        else:
            print("   No route counting lines defined or no vehicles crossed them")
        
        print(f"\n📈 Density Analysis:")
        if 'density_metrics' in report and report['density_metrics']:
            print(f"   Average density: {report['density_metrics']['average_density']:.2f}")
            print(f"   Peak density: {report['density_metrics']['peak_density']:.2f}")
            print(f"   Area coverage: {report['density_metrics']['average_percentage']:.1f}%")
        else:
            print("   No density metrics available")
        
        # Plot results
        plot_results(counter)
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Cleanup
        if 'counter' in locals():
            counter.cleanup()

def create_test_video(filename, duration=10, fps=30):
    """Create a synthetic test video with moving rectangles as vehicles"""
    width, height = 800, 600
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filename, fourcc, fps, (width, height))
    
    np.random.seed(42)
    
    for frame_num in range(duration * fps):
        # Create background
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.rectangle(frame, (0, 0), (width, height), (100, 100, 100), -1)
        
        # Draw road
        cv2.rectangle(frame, (100, 0), (700, height), (50, 50, 50), -1)
        cv2.line(frame, (400, 0), (400, height), (255, 255, 255), 2)
        
        # Add lane markings
        for y in range(0, height, 40):
            cv2.rectangle(frame, (395, y), (405, y+20), (255, 255, 255), -1)
        
        # Add moving vehicles
        n_vehicles = np.random.randint(3, 8)
        
        for i in range(n_vehicles):
            # Simulate vehicle movement
            x = (frame_num * 5 + i * 100) % width
            y = 200 + (i * 50) % 200
            w, h = 60, 30
            
            # Draw vehicle
            color = (0, 0, 255) if i % 2 == 0 else (255, 0, 0)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, -1)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 255, 255), 2)
        
        out.write(frame)
    
    out.release()
    print(f"Created test video: {filename}")

def plot_results(counter):
    """Plot analysis results"""
    if not counter.vehicle_counts:
        print("No data to plot")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot vehicle count over time
    axes[0, 0].plot(counter.vehicle_counts)
    axes[0, 0].set_title('Vehicle Count Over Time')
    axes[0, 0].set_xlabel('Frame Number')
    axes[0, 0].set_ylabel('Vehicle Count')
    axes[0, 0].grid(True)
    
    # Plot density metrics
    if counter.density_metrics_history:
        densities = [m['mean_density'] for m in counter.density_metrics_history]
        percentages = [m['density_percentage'] for m in counter.density_metrics_history]
        
        axes[0, 1].plot(densities)
        axes[0, 1].set_title('Density Over Time')
        axes[0, 1].set_xlabel('Frame Number')
        axes[0, 1].set_ylabel('Mean Density')
        axes[0, 1].grid(True)
        
        axes[1, 0].plot(percentages)
        axes[1, 0].set_title('Area Coverage Over Time')
        axes[1, 0].set_xlabel('Frame Number')
        axes[1, 0].set_ylabel('Coverage Percentage')
        axes[1, 0].grid(True)
    
    # Show density map
    if hasattr(counter, 'density_estimator'):
        axes[1, 1].imshow(counter.density_estimator.density_map, cmap='hot')
        axes[1, 1].set_title('Cumulative Density Map')
        axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig('vehicle_analysis_results.png', dpi=150, bbox_inches='tight')
    print("Results plot saved as 'vehicle_analysis_results.png'")
    plt.show()
    plt.close('all')

def main():
    """Main function with user options"""
    print("="*60)
    print("VEHICLE COUNTING SYSTEM (No Object Detection)")
    print("="*60)
    print("\nOptions:")
    print("1. Run with existing video file")
    print("2. Create and run with synthetic test video")
    print("3. Exit")
    
    choice = input("\nEnter your choice (1-3): ").strip()
    
    if choice == '1':
        video_path = input("Enter video file path: ").strip()
        if not os.path.exists(video_path):
            print(f"Error: File '{video_path}' not found!")
            return
        run_with_video(video_path)
    elif choice == '2':
        run_demo_with_sample()
    elif choice == '3':
        print("Exiting...")
    else:
        print("Invalid choice!")

def run_with_video(video_path):
    """Run counter with specified video file"""
    config = {
        'min_area': 100,
        'max_area': 5000,
        'tracking_max_disappeared': 10
    }
    
    # Initialize counter
    counter = VehicleCounter(video_path, config)
    
    # Ask user about routes
    setup_routes = input("Do you want to setup counting lines? (y/n): ").lower().strip()
    
    if setup_routes == 'y':
        print("\nSetup counting lines for routes.")
        print("Enter coordinates as 'x1,y1,x2,y2' for each line.")
        print("Enter 'done' when finished.")
        
        routes_config = {}
        route_num = 1
        
        while True:
            coord_input = input(f"Route {route_num} coordinates (or 'done'): ").strip()
            if coord_input.lower() == 'done':
                break
            
            try:
                x1, y1, x2, y2 = map(int, coord_input.split(','))
                route_name = input(f"Route {route_num} name: ").strip()
                routes_config[route_name] = ((x1, y1), (x2, y2))
                route_num += 1
            except:
                print("Invalid input. Use format: x1,y1,x2,y2")
        
        if routes_config:
            counter.setup_routes(routes_config)
    
    # Process video
    max_frames = input("Maximum frames to process (press Enter for all): ").strip()
    max_frames = int(max_frames) if max_frames else None
    
    visualize = input("Show visualization? (y/n): ").lower().strip() == 'y'
    
    print("\nProcessing video...")
    counter.process_video(max_frames=max_frames, visualize=visualize, ret_result=False)
    
    # Generate report
    report = counter.get_final_report()
    
    print("\n" + "="*50)
    print("VEHICLE COUNTING REPORT")
    print("="*50)
    print(f"\n📊 Detection Statistics:")
    print(f"   Total unique vehicles detected: {report['total_unique_vehicles']}")
    print(f"   Average vehicles per frame: {report['average_vehicles_per_frame']:.2f}")
    print(f"   Maximum vehicles in a frame: {report['max_vehicles_per_frame']}")
    print(f"   Minimum vehicles in a frame: {report['min_vehicles_per_frame']}")
    
    if 'route_counts' in report and report['route_counts']:
        print(f"\n🛣️  Route-wise Counts:")
        for route, count in report['route_counts'].items():
            print(f"   {route}: {count} vehicles")
    
    if 'density_metrics' in report and report['density_metrics']:
        print(f"\n📈 Density Analysis:")
        print(f"   Average density: {report['density_metrics']['average_density']:.2f}")
        print(f"   Area coverage: {report['density_metrics']['average_percentage']:.1f}%")
    
    # Save report to file
    save_report = input("\nSave report to file? (y/n): ").lower().strip() == 'y'
    if save_report:
        with open('vehicle_count_report.txt', 'w') as f:
            f.write("="*50 + "\n")
            f.write("VEHICLE COUNTING REPORT\n")
            f.write("="*50 + "\n\n")
            f.write(f"Video: {video_path}\n")
            f.write(f"Total unique vehicles: {report['total_unique_vehicles']}\n")
            f.write(f"Average per frame: {report['average_vehicles_per_frame']:.2f}\n")
            f.write(f"Max per frame: {report['max_vehicles_per_frame']}\n")
            f.write(f"Min per frame: {report['min_vehicles_per_frame']}\n")
        
        print("Report saved to 'vehicle_count_report.txt'")
    
    # Plot results
    plot = input("Generate plots? (y/n): ").lower().strip() == 'y'
    if plot:
        plot_results(counter)
    
    counter.cleanup()

if __name__ == "__main__":
    main()