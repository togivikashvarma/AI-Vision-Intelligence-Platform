
import cv2
import csv
import time

from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO

from app.vision.zone_detector import ZoneDetector
from app.vision.intrusion_detector import IntrusionDetector
from app.vision.heatmap import HeatmapGenerator


class VideoProcessor:

    VEHICLE_CLASSES = {
        "car",
        "truck",
        "bus",
        "motorcycle",
        "bicycle"
    }

    PERSON_CLASS = "person"

    def __init__(self, model_path="yolo11n.pt"):
        self.model_path = model_path

    def process_video(
        self,
        input_path,
        output_path,
        confidence=0.35,
        frame_skip=1,
        imgsz=416,
        zones=None
    ):

        input_path = Path(input_path)
        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if not input_path.exists():
            raise FileNotFoundError(
                f"Input video not found: {input_path}"
            )

        if frame_skip < 1:
            raise ValueError("frame_skip must be at least 1")

        model = YOLO(self.model_path)

        cap = cv2.VideoCapture(str(input_path))

        if not cap.isOpened():
            raise ValueError("Unable to open input video")

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if fps <= 0 or width <= 0 or height <= 0:
            cap.release()
            raise ValueError("Invalid video properties")

        # =============================================
        # PHASE 5: INITIALIZE HEATMAP ENGINE
        # =============================================

        heatmap_generator = HeatmapGenerator(
            width=width,
            height=height
        )

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            str(output_path),
            fourcc,
            fps,
            (width, height)
        )

        if not writer.isOpened():
            cap.release()
            raise RuntimeError(
                "Unable to create output video"
            )

        # =============================================
        # PHASE 3: TRACKING ANALYTICS
        # =============================================

        unique_objects = defaultdict(set)
        track_history = {}

        entry_ids = set()
        exit_ids = set()

        class_counts = defaultdict(int)

        line_y = int(height * 0.60)

        frame_number = 0
        processed_frames = 0
        total_detections = 0

        started_at = time.time()

        last_annotated_frame = None
        tracking_records = []

        # =============================================
        # PHASE 4: ZONE INTELLIGENCE
        # =============================================

        zone_detector = ZoneDetector()
        intrusion_detector = IntrusionDetector()

        if zones is None:
            zones = {
                "Restricted Area": [
                    (int(width * 0.25), int(height * 0.25)),
                    (int(width * 0.75), int(height * 0.25)),
                    (int(width * 0.75), int(height * 0.75)),
                    (int(width * 0.25), int(height * 0.75))
                ]
            }

        for zone_name, points in zones.items():
            zone_detector.add_zone(zone_name, points)

        try:

            while True:

                success, frame = cap.read()

                if not success:
                    break

                frame_number += 1

                should_process = (
                    (frame_number - 1) % frame_skip == 0
                )

                current_alerts = []

                # =====================================
                # YOLO + BYTETRACK
                # =====================================

                if should_process:

                    results = model.track(
                        source=frame,
                        persist=True,
                        tracker="bytetrack.yaml",
                        conf=confidence,
                        imgsz=imgsz,
                        device="cpu",
                        verbose=False
                    )

                    result = results[0]
                    annotated_frame = result.plot()

                    processed_frames += 1

                    if (
                        result.boxes is not None
                        and result.boxes.id is not None
                    ):

                        boxes = result.boxes

                        ids = boxes.id.int().cpu().tolist()
                        classes = boxes.cls.int().cpu().tolist()
                        coordinates = boxes.xyxy.cpu().tolist()
                        scores = boxes.conf.cpu().tolist()

                        for track_id, class_id, box, score in zip(
                            ids,
                            classes,
                            coordinates,
                            scores
                        ):

                            class_name = model.names[class_id]

                            if (
                                class_name != self.PERSON_CLASS
                                and class_name not in self.VEHICLE_CLASSES
                            ):
                                continue

                            total_detections += 1

                            unique_objects[class_name].add(track_id)

                            x1, y1, x2, y2 = box

                            center_x = int((x1 + x2) / 2)
                            center_y = int((y1 + y2) / 2)

                            # =================================
                            # PHASE 5: RECORD MOVEMENT
                            # =================================

                            heatmap_generator.add_point(
                                center=(center_x, center_y),
                                class_name=class_name
                            )

                            # =================================
                            # FIRST TRACK APPEARANCE
                            # =================================

                            if track_id not in track_history:

                                track_history[track_id] = {
                                    "track_id": track_id,
                                    "class": class_name,
                                    "first_frame": frame_number,
                                    "last_frame": frame_number,
                                    "previous_y": center_y,
                                    "crossing": "None"
                                }

                                class_counts[class_name] += 1

                                tracking_records.append({
                                    "track_id": track_id,
                                    "class": class_name,
                                    "first_frame": frame_number,
                                    "last_frame": frame_number,
                                    "confidence": round(
                                        float(score), 4
                                    ),
                                    "crossing": "None"
                                })

                            else:

                                track_history[track_id][
                                    "last_frame"
                                ] = frame_number

                            # =================================
                            # ENTRY / EXIT LINE DETECTION
                            # =================================

                            previous_y = track_history[
                                track_id
                            ]["previous_y"]

                            if previous_y < line_y <= center_y:

                                if track_id not in entry_ids:
                                    entry_ids.add(track_id)
                                    track_history[track_id][
                                        "crossing"
                                    ] = "ENTRY"

                            elif previous_y >= line_y > center_y:

                                if track_id not in exit_ids:
                                    exit_ids.add(track_id)
                                    track_history[track_id][
                                        "crossing"
                                    ] = "EXIT"

                            track_history[track_id][
                                "previous_y"
                            ] = center_y

                            # =================================
                            # PHASE 4: INTRUSION DETECTION
                            # =================================

                            events = intrusion_detector.process_detection(
                                track_id=track_id,
                                class_name=class_name,
                                center=(center_x, center_y),
                                zone_detector=zone_detector,
                                frame_number=frame_number,
                                fps=fps
                            )

                            current_alerts.extend(events)

                else:

                    if last_annotated_frame is not None:
                        annotated_frame = last_annotated_frame.copy()
                    else:
                        annotated_frame = frame.copy()

                if should_process:
                    last_annotated_frame = annotated_frame.copy()

                # =====================================
                # DRAW RESTRICTED ZONES
                # =====================================

                annotated_frame = zone_detector.draw_zones(
                    annotated_frame
                )

                # =====================================
                # DRAW ENTRY / EXIT LINE
                # =====================================

                cv2.line(
                    annotated_frame,
                    (0, line_y),
                    (width, line_y),
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    annotated_frame,
                    "ENTRY / EXIT LINE",
                    (20, max(25, line_y - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

                # =====================================
                # TRACKING COUNTERS
                # =====================================

                person_count = len(
                    unique_objects[self.PERSON_CLASS]
                )

                vehicle_count = sum(
                    len(unique_objects[name])
                    for name in self.VEHICLE_CLASSES
                )

                cv2.putText(
                    annotated_frame,
                    f"Unique People: {person_count}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    annotated_frame,
                    f"Unique Vehicles: {vehicle_count}",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 150, 0),
                    2
                )

                cv2.putText(
                    annotated_frame,
                    f"Entries: {len(entry_ids)}",
                    (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    annotated_frame,
                    f"Exits: {len(exit_ids)}",
                    (20, 140),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

                # =====================================
                # PHASE 4: ZONE ALERT DISPLAY
                # =====================================

                active_count = sum(
                    intrusion_detector.get_active_count(zone_name)
                    for zone_name in zones
                )

                cv2.putText(
                    annotated_frame,
                    f"Objects in zones: {active_count}",
                    (20, 175),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

                if current_alerts:

                    latest_alert = current_alerts[-1]

                    alert_text = (
                        f"INTRUSION: ID {latest_alert['track_id']} "
                        f"{latest_alert['event_type']}"
                    )

                    cv2.rectangle(
                        annotated_frame,
                        (10, height - 55),
                        (min(width - 10, 650), height - 10),
                        (0, 0, 255),
                        -1
                    )

                    cv2.putText(
                        annotated_frame,
                        alert_text,
                        (20, height - 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (255, 255, 255),
                        2
                    )

                writer.write(annotated_frame)

        finally:

            cap.release()
            writer.release()

        # =============================================
        # PHASE 5: EXPORT MOVEMENT HEATMAPS
        # =============================================

        all_heatmap_path = output_path.with_name(
            output_path.stem + "_all_movement_heatmap.jpg"
        )

        person_heatmap_path = output_path.with_name(
            output_path.stem + "_person_movement_heatmap.jpg"
        )

        vehicle_heatmap_path = output_path.with_name(
            output_path.stem + "_vehicle_movement_heatmap.jpg"
        )

        heatmap_generator.save_heatmap(
            all_heatmap_path,
            object_type="all"
        )

        heatmap_generator.save_heatmap(
            person_heatmap_path,
            object_type="person"
        )

        heatmap_generator.save_heatmap(
            vehicle_heatmap_path,
            object_type="vehicle"
        )

        heatmap_statistics = heatmap_generator.get_statistics()

        # =============================================
        # FINAL ANALYTICS
        # =============================================

        elapsed_time = round(
            time.time() - started_at, 2
        )

        for record in tracking_records:

            track_id = record["track_id"]

            record["last_frame"] = (
                track_history[track_id]["last_frame"]
            )

            record["crossing"] = (
                track_history[track_id]["crossing"]
            )

        # =============================================
        # EXPORT TRACKING CSV
        # =============================================

        csv_path = output_path.with_suffix(".csv")

        tracking_fields = [
            "track_id",
            "class",
            "first_frame",
            "last_frame",
            "confidence",
            "crossing"
        ]

        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as csv_file:

            csv_writer = csv.DictWriter(
                csv_file,
                fieldnames=tracking_fields
            )

            csv_writer.writeheader()
            csv_writer.writerows(tracking_records)

        # =============================================
        # EXPORT ZONE EVENT CSV
        # =============================================

        zone_event_csv_path = output_path.with_name(
            output_path.stem + "_zone_events.csv"
        )

        zone_events = intrusion_detector.get_events()

        event_fields = [
            "track_id",
            "class_name",
            "zone",
            "event",
            "event_type",
            "timestamp_seconds",
            "dwell_time_seconds"
        ]

        with open(
            zone_event_csv_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as event_file:

            event_writer = csv.DictWriter(
                event_file,
                fieldnames=event_fields
            )

            event_writer.writeheader()
            event_writer.writerows(zone_events)

        # =============================================
        # FINAL COUNTS
        # =============================================

        person_count = len(
            unique_objects[self.PERSON_CLASS]
        )

        vehicle_count = sum(
            len(unique_objects[name])
            for name in self.VEHICLE_CLASSES
        )

        total_unique_objects = sum(
            len(ids)
            for ids in unique_objects.values()
        )

        zone_counts = {
            zone_name: intrusion_detector.get_active_count(
                zone_name
            )
            for zone_name in zones
        }

        # =============================================
        # RETURN ALL RESULTS
        # =============================================

        return {

            "total_frames": frame_number,
            "processed_frames": processed_frames,
            "total_detections": total_detections,

            "unique_people": person_count,
            "unique_vehicles": vehicle_count,
            "total_unique_objects": total_unique_objects,

            "entry_count": len(entry_ids),
            "exit_count": len(exit_ids),

            "class_counts": dict(class_counts),

            "entry_ids": sorted(entry_ids),
            "exit_ids": sorted(exit_ids),

            "tracking_records": tracking_records,

            "zone_events": zone_events,
            "zone_event_count": len(zone_events),

            "zone_intrusion_count": sum(
                1 for event in zone_events
                if event["event_type"] == "ENTER"
            ),

            "zone_counts": zone_counts,
            "zones": zones,

            # Phase 5: Heatmap results
            "heatmap_statistics": heatmap_statistics,

            "all_heatmap_path": str(all_heatmap_path),
            "person_heatmap_path": str(person_heatmap_path),
            "vehicle_heatmap_path": str(vehicle_heatmap_path),

            "output_path": str(output_path),
            "csv_path": str(csv_path),
            "zone_event_csv_path": str(zone_event_csv_path),

            "fps": round(fps, 2),
            "processing_time": elapsed_time,

            "processing_fps": round(
                processed_frames / elapsed_time, 2
            ) if elapsed_time > 0 else 0

        }
