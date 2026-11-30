
import cv2
import numpy as np


class ZoneDetector:

    def __init__(self):
        self.zones = {}

    def add_zone(self, zone_name, points):
        """
        Add a polygon monitoring zone.

        points = [
            (100, 100),
            (400, 100),
            (400, 300),
            (100, 300)
        ]
        """

        self.zones[zone_name] = np.array(
            points, dtype=np.int32
        )

    def check_object(self, center):
        """
        Check whether an object center
        is inside a monitoring zone.
        """

        results = []

        for zone_name, polygon in self.zones.items():

            result = cv2.pointPolygonTest(
                polygon,
                (float(center[0]), float(center[1])),
                False
            )

            if result >= 0:
                results.append(zone_name)

        return results

    def draw_zones(self, frame):

        for zone_name, polygon in self.zones.items():

            cv2.polylines(
                frame,
                [polygon],
                True,
                (0, 0, 255),
                2
            )

            x, y = polygon[0]

            cv2.putText(
                frame,
                zone_name,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        return frame
