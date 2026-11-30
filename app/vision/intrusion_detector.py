
class IntrusionDetector:

    def __init__(self):
        # Stores objects currently inside each zone
        self.active_tracks = {}

        # Stores generated intrusion events
        self.events = []

    def process_detection(
        self,
        track_id,
        class_name,
        center,
        zone_detector,
        frame_number,
        fps
    ):
        """
        Process one tracked object's position.
        Generate ENTER and EXIT events.
        """

        if fps <= 0:
            raise ValueError("FPS must be greater than zero")

        current_time = frame_number / fps

        current_zones = set(
            zone_detector.check_object(center)
        )

        previous_zones = {
            zone_name
            for (tid, zone_name) in self.active_tracks
            if tid == track_id
        }

        new_events = []

        # Detect zone entry
        for zone_name in current_zones - previous_zones:

            self.active_tracks[(track_id, zone_name)] = {
                "class_name": class_name,
                "entry_time": current_time
            }

            event = {
                "track_id": track_id,
                "class_name": class_name,
                "zone": zone_name,
                "event": "INTRUSION",
                "event_type": "ENTER",
                "timestamp_seconds": round(current_time, 2),
                "dwell_time_seconds": 0
            }

            self.events.append(event)
            new_events.append(event)

        # Detect zone exit
        for zone_name in previous_zones - current_zones:

            state = self.active_tracks.pop(
                (track_id, zone_name)
            )

            dwell_time = current_time - state["entry_time"]

            event = {
                "track_id": track_id,
                "class_name": class_name,
                "zone": zone_name,
                "event": "ZONE_EXIT",
                "event_type": "EXIT",
                "timestamp_seconds": round(current_time, 2),
                "dwell_time_seconds": round(dwell_time, 2)
            }

            self.events.append(event)
            new_events.append(event)

        return new_events

    def get_events(self):
        return self.events

    def get_active_count(self, zone_name):
        return sum(
            1 for (_, zone) in self.active_tracks
            if zone == zone_name
        )
