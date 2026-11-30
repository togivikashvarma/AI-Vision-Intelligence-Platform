
import cv2
import numpy as np
from pathlib import Path

output_dir = Path("outputs")

heatmap_files = [
    "tracked_c94eef132e6f4529a97ed88af3b3e908_all_movement_heatmap.jpg",
    "tracked_c94eef132e6f4529a97ed88af3b3e908_person_movement_heatmap.jpg",
    "tracked_c94eef132e6f4529a97ed88af3b3e908_vehicle_movement_heatmap.jpg"
]

print("\nHEATMAP IMAGE VERIFICATION")
print("=" * 55)

for filename in heatmap_files:

    image_path = output_dir / filename

    print(f"\nFile: {filename}")

    if not image_path.exists():
        print("STATUS: FAILED - File not found")
        continue

    image = cv2.imread(str(image_path))

    if image is None:
        print("STATUS: FAILED - Cannot read image")
        continue

    height, width = image.shape[:2]

    unique_colors = len(
        np.unique(
            image.reshape(-1, 3),
            axis=0
        )
    )

    print("STATUS: PASSED")
    print(f"Dimensions: {width} x {height}")
    print(f"File size: {image_path.stat().st_size} bytes")
    print(f"Unique colors: {unique_colors}")

    if unique_colors > 10:
        print("IMAGE QUALITY: Color variation detected")
    else:
        print("IMAGE QUALITY: Low color variation")

print("\nVerification completed.")
