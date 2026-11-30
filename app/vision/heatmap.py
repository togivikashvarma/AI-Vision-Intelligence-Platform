
import cv2
import numpy as np

from pathlib import Path


class HeatmapGenerator:
    """
    Generates movement-density heatmaps for tracked objects.

    Supported categories:
        - all
        - person
        - vehicle
    """

    def __init__(self, width, height, blur_size=31):

        if width <= 0 or height <= 0:
            raise ValueError("Frame width and height must be positive")

        if blur_size <= 0 or blur_size % 2 == 0:
            raise ValueError("blur_size must be a positive odd number")

        self.width = width
        self.height = height
        self.blur_size = blur_size

        self.heatmaps = {
            "all": np.zeros((height, width), dtype=np.float32),
            "person": np.zeros((height, width), dtype=np.float32),
            "vehicle": np.zeros((height, width), dtype=np.float32)
        }

        self.total_points = {
            "all": 0,
            "person": 0,
            "vehicle": 0
        }

    def add_point(self, center, class_name):

        x, y = map(int, center)

        # Ignore coordinates outside the video frame
        if not (0 <= x < self.width and 0 <= y < self.height):
            return

        class_name = str(class_name).lower()

        # Add every detected object's position
        cv2.circle(
            self.heatmaps["all"],
            (x, y),
            15,
            1.0,
            thickness=-1
        )

        self.total_points["all"] += 1

        # Person-specific movement
        if class_name == "person":

            cv2.circle(
                self.heatmaps["person"],
                (x, y),
                15,
                1.0,
                thickness=-1
            )

            self.total_points["person"] += 1

        # Vehicle-specific movement
        elif class_name in {
            "car",
            "truck",
            "bus",
            "motorcycle",
            "motorbike"
        }:

            cv2.circle(
                self.heatmaps["vehicle"],
                (x, y),
                15,
                1.0,
                thickness=-1
            )

            self.total_points["vehicle"] += 1

    def generate_heatmap(self, object_type="all"):

        if object_type not in self.heatmaps:
            raise ValueError(
                "object_type must be all, person, or vehicle"
            )

        movement_map = self.heatmaps[object_type]

        # Smooth movement points into density regions
        blurred = cv2.GaussianBlur(
            movement_map,
            (self.blur_size, self.blur_size),
            0
        )

        # Normalize movement density
        normalized = cv2.normalize(
            blurred,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        )

        normalized = normalized.astype(np.uint8)

        # Convert density map into colors
        colored_heatmap = cv2.applyColorMap(
            normalized,
            cv2.COLORMAP_JET
        )

        return colored_heatmap

    def create_overlay(
        self,
        frame,
        object_type="all",
        alpha=0.45
    ):

        if frame.shape[:2] != (self.height, self.width):
            raise ValueError(
                "Frame dimensions do not match heatmap dimensions"
            )

        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")

        heatmap = self.generate_heatmap(object_type)

        movement_map = self.heatmaps[object_type]

        blurred = cv2.GaussianBlur(
            movement_map,
            (self.blur_size, self.blur_size),
            0
        )

        # Blend only where movement has been recorded
        mask = blurred > 0

        output = frame.copy()

        blended = cv2.addWeighted(
            frame,
            1 - alpha,
            heatmap,
            alpha,
            0
        )

        output[mask] = blended[mask]

        return output

    def save_heatmap(
        self,
        output_path,
        object_type="all"
    ):

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        heatmap = self.generate_heatmap(object_type)

        success = cv2.imwrite(
            str(output_path),
            heatmap
        )

        if not success:
            raise IOError(
                f"Could not save heatmap: {output_path}"
            )

        return str(output_path)

    def get_statistics(self):

        return {
            "total_movement_points": self.total_points["all"],
            "person_movement_points": self.total_points["person"],
            "vehicle_movement_points": self.total_points["vehicle"]
        }
