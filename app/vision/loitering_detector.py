
from collections import defaultdict


class LoiteringDetector:
    """
    Detects objects that remain inside a zone
    longer than a configured duration.
    """

    def __init__(self, threshold_seconds=30):

        if threshold_seconds <= 0:
            raise ValueError(
                "Threshold must be greater than zero."
            )

        self.threshold_seconds = float(threshold_seconds)

        # Active object-zone tracking states
        self.active_objects = {}

        # Historical loitering alerts
        self.events = []

    def update(
        self,
        track_id,
        class_name,
        zone_name,
        is_inside,
        timestamp_seconds
    ):
        """
        Update an object's zone presence.

        Returns:
            dict: New loitering event if threshold is reached.
            None: If no new alert is generated.
        """

        key = (track_id, zone_name)

        timestamp_seconds = float(timestamp_seconds)

        # Object enters or remains inside zone
        if is_inside:

            if key not in self.active_objects:

                self.active_objects[key] = {
                    "track_id": track_id,
                    "class_name": class_name,
                    "zone": zone_name,
                    "entry_time": timestamp_seconds,
                    "alert_generated": False
                }

            state = self.active_objects[key]

            dwell_time = max(
                0.0,
                timestamp_seconds - state["entry_time"]
            )

            # Generate alert only once per zone visit
            if (
                dwell_time >= self.threshold_seconds
                and not state["alert_generated"]
            ):

                state["alert_generated"] = True

                event = {
                    "track_id": track_id,
                    "class_name": class_name,
                    "zone": zone_name,
                    "event_type": "LOITERING",
                    "entry_time": state["entry_time"],
                    "timestamp_seconds": timestamp_seconds,
                    "dwell_time_seconds": round(
                        dwell_time, 2
                    ),
                    "threshold_seconds": self.threshold_seconds
                }

                self.events.append(event)

                return event

        # Object leaves the zone
        else:

            if key in self.active_objects:
                del self.active_objects[key]

        return None

    def get_active_objects(self, current_time=None):
        """
        Return currently monitored objects and their dwell times.
        """

        active = []

        for state in self.active_objects.values():

            dwell_time = 0.0

            if current_time is not None:

                dwell_time = max(
                    0.0,
                    float(current_time) - state["entry_time"]
                )

            active.append({
                "track_id": state["track_id"],
                "class_name": state["class_name"],
                "zone": state["zone"],
                "entry_time": state["entry_time"],
                "dwell_time_seconds": round(
                    dwell_time, 2
                ),
                "loitering": state["alert_generated"]
            })

        return active

    def get_events(self):
        """
        Return all generated loitering alerts.
        """

        return self.events.copy()

    def get_statistics(self):

        return {
            "total_loitering_events": len(self.events),
            "active_objects": len(self.active_objects),
            "threshold_seconds": self.threshold_seconds
        }

    def reset(self):

        self.active_objects.clear()
        self.events.clear()
