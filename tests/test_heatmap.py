
import cv2
import numpy as np

from app.vision.heatmap import HeatmapGenerator


def test_heatmap():

    width = 640
    height = 480

    heatmap = HeatmapGenerator(
        width=width,
        height=height
    )

    # Simulate person movement
    heatmap.add_point((100, 100), "person")
    heatmap.add_point((120, 120), "person")
    heatmap.add_point((150, 150), "person")

    # Simulate vehicle movement
    heatmap.add_point((300, 200), "car")
    heatmap.add_point((320, 220), "car")

    # Generate heatmaps
    all_heatmap = heatmap.generate_heatmap("all")
    person_heatmap = heatmap.generate_heatmap("person")
    vehicle_heatmap = heatmap.generate_heatmap("vehicle")

    assert all_heatmap.shape == (height, width, 3)
    assert person_heatmap.shape == (height, width, 3)
    assert vehicle_heatmap.shape == (height, width, 3)

    # Test overlay
    frame = np.zeros((height, width, 3), dtype=np.uint8)

    overlay = heatmap.create_overlay(
        frame,
        object_type="all"
    )

    assert overlay.shape == frame.shape

    # Save sample heatmaps
    heatmap.save_heatmap(
        "outputs/all_movement_heatmap.jpg",
        "all"
    )

    heatmap.save_heatmap(
        "outputs/person_movement_heatmap.jpg",
        "person"
    )

    heatmap.save_heatmap(
        "outputs/vehicle_movement_heatmap.jpg",
        "vehicle"
    )

    print("Heatmap Statistics:")
    print(heatmap.get_statistics())

    print("Heatmap test passed!")


if __name__ == "__main__":
    test_heatmap()
