import cv2          #I/O video and drawing frames
import torch       #Device management using GPU
import numpy as np  #Array to draw Polygon
from ultralytics.solutions.solutions import BaseSolution, SolutionAnnotator, SolutionResults        #Provide annotaitions, results and base solution
import supervision as sv           #Draw filled Polygons(The Region to be Count)
from shapely.geometry import Point, Polygon     #Determine the regions to be counted

region_colors = [
    (255, 0, 255),
    (0, 255, 255),
    (86, 0, 254),
    (0,128, 255),
    (235, 183, 0),
    (255,34, 134),
]

vehicle_colors = [
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 128),
]

class MultipleObjectCounter(BaseSolution):
    def __init__(self, **kwargs): #All the attributes of the class
        super().__init__(**kwargs)
        # grab raw regions and optional base resolution from CFG
        cfg_regions = self.CFG.get("regions", self.CFG.get("region", []))
        self.base_resolution = self.CFG.get("base_resolution", None)
        # store un‐scaled regions
        self.regions = cfg_regions
        
        self.in_counts       = [0]*len(self.regions)
        self.out_counts      = [0]*len(self.regions)
        self.counted_ids     = [set() for _ in self.regions]
        self.region_initalized = False
        self.show_in  = self.CFG["show_in"]
        self.show_out = self.CFG["show_out"]
        
        # NEW: Initialize per-vehicle counts.
        self.vehicle_in_counts = {cls: 0 for cls in self.CFG.get("classes", [])}
        self.vehicle_out_counts = {cls: 0 for cls in self.CFG.get("classes", [])}
        # NEW: Create a status dictionary per region: track_id -> status ("in" or "out")
        self.track_status = [ {} for _ in self.regions ]
    
    def initialize_region_geometry(self):   #Checker if a point is inside a polygon
        self.Point = Point
        self.Polygon = Polygon
        
    def count_obj_in_regions(self, region_idx, region_points, current_centroid, track_id, prev_postion, cls):
        # Skip counting if there's no previous position.
        if prev_postion is None:
            return

        # Create polygon for the region.
        polygon = self.Polygon(region_points)
        # Get current status for this track in the region (if any)
        status = self.track_status[region_idx].get(track_id, None)

        # If the vehicle is currently inside the polygon:
        if polygon.contains(self.Point(current_centroid)):
            # If not already counted as "in", check the directional condition.
            if status is None:
                going_in = False
                # For left regions (first three), count as IN if going from up to down.
                if region_idx < 3:
                    if current_centroid[1] > prev_postion[1]:
                        going_in = True
                # For right regions (remaining), count as IN if going from down to up.
                else:
                    if current_centroid[1] < prev_postion[1]:
                        going_in = True
                if going_in:
                    self.in_counts[region_idx] += 1
                    if cls in self.vehicle_in_counts:
                        self.vehicle_in_counts[cls] += 1
                    # Mark this track as inside.
                    self.track_status[region_idx][track_id] = "in"
        else:
            # If the vehicle is not in the polygon and was previously counted as "in",
            # then count it as "out".
            if status == "in":
                self.out_counts[region_idx] += 0
                if cls in self.vehicle_out_counts:
                    self.vehicle_out_counts[cls] += 1
                # Update the status to avoid multiple out counts.
                self.track_status[region_idx][track_id] = "out"
            
    def display_counts(self, plot_im):
        # Display region-specific total count in the center of each region
        for i, region_points in enumerate(self.regions):
            xs = [pt[0] for pt in region_points]
            ys = [pt[1] for pt in region_points]
            cx = int(sum(xs) / len(xs))
            cy = int(sum(ys) / len(ys))
            
            text_str = f"{self.in_counts[i] + self.out_counts[i]}"
            cv2.putText(
                plot_im,
                text_str,
                org=(cx, cy),
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=1.5,
                color=(255, 255, 255),
                thickness=5,
            )
    
    def display_vehicle_counts(self, plot_im):
        # Display per-vehicle counts in the top left of the frame.
        y0, dy = 60, 60
        idx = 0
        for cls in self.vehicle_in_counts:
            # Use self.names if available, otherwise fallback to "Class {cls}"
            label = self.names[cls] if hasattr(self, "names") and cls < len(self.names) else f"Class {cls}"
            text = f"{label}: IN {self.vehicle_in_counts[cls]} OUT {self.vehicle_out_counts[cls]}".upper()
            cv2.putText(
                plot_im,
                text,
                org=(10, y0 + idx * dy),
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=1.5,
                color=(255, 255, 255),
                thickness=2,
            )
            idx += 1
            
    def process(self, frame):
        if not self.region_initalized:
            # 1) Scale regions to this frame if needed
            if self.base_resolution:
                bw, bh = self.base_resolution
                fh, fw = frame.shape[:2]
                sx, sy = fw / bw, fh / bh
                self.regions = [
                    [[int(x * sx), int(y * sy)] for x, y in region]
                    for region in self.regions
                ]
            # Initialize geometry just once.
            self.initialize_region_geometry()
            self.region_initalized = True

        # Always reinitialize annotator with the current frame.
        self.annotator = SolutionAnnotator(frame, line_width=self.line_width)
        for idx, pts in enumerate(self.regions):
            color = region_colors[idx]
            self.annotator.draw_region(reg_pts=pts, color=color, thickness=self.line_width * 2)
            b, g, r = color
            frame = sv.draw_filled_polygon(
                scene=frame,
                polygon=np.array(pts),
                color=sv.Color(r=r, g=g, b=b),
                opacity=0.25,
            )
        # Call extract_tracks every frame.
        self.extract_tracks(frame)

        for box, track_id, cls in zip(self.boxes, self.track_ids, self.clss):
            # Draw bounding box.
            self.annotator.box_label(
                box,
                label=self.names[cls],
                color=vehicle_colors[object_classes.index(cls)],
            )
            # Update track history.
            self.store_tracking_history(track_id, box)

            current_centroid = (
                (box[0] + box[2]) / 2,
                (box[1] + box[3]) / 2,
            )

            # Get previous position from the last frame.
            prev_postion = None
            if len(self.track_history[track_id]) > 1:
                prev_postion = self.track_history[track_id][-2]

            # Attempt to count crossing for each region.
            for r_idx, region_points in enumerate(self.regions):
                self.count_obj_in_regions(
                    region_idx=r_idx,
                    region_points=region_points,
                    current_centroid=current_centroid,
                    track_id=track_id,
                    prev_postion=prev_postion,
                    cls=cls,
                )

        plot_im = self.annotator.result()

        # Display region counts.
        self.display_counts(plot_im)
        # NEW: Display vehicle counters (e.g., "Car: IN 2 OUT 1").
        self.display_vehicle_counts(plot_im)

        # Display output with base class function.
        self.display_output(plot_im)

        # Return results.
        return SolutionResults(
            plot_im=plot_im,
            total_tracks=len(self.track_ids),
        )

if __name__ == '__main__':
    object_classes = [2, 7]
    cap = cv2.VideoCapture("5.mp4")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
    video_writer = cv2.VideoWriter("output22.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert cap.isOpened(), "Error reading video file"
    
    region_points = [
        [[251, 184], [520, 188], [170, 817], [12, 820], [5, 479]],
        [[525, 195], [739, 191], [530, 810], [184, 806]],
        [[742, 191], [959, 193], [894, 834], [537, 815]],
        [[1066, 200], [1292, 203], [1462, 827], [1090, 829]],
        [[1292, 203], [1521, 207], [1817, 813], [1464, 825]],
        [[1526, 203], [1757, 205], [1912, 434], [1917, 803], [1817, 813]],
    ]
    
    counter = MultipleObjectCounter(
        show=False,
        region=region_points,
        base_resolution=(1920, 1080),
        model="yolo11n.pt",
        classes=object_classes,
    )
    
    # Create a resizable window and set size.
    cv2.namedWindow("Region Counting", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Region Counting", 1280, 720)
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
        
        results = counter(frame)
        frame = results.plot_im
        video_writer.write(frame)
        cv2.imshow("Region Counting", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    video_writer.release()
    cv2.destroyAllWindows()