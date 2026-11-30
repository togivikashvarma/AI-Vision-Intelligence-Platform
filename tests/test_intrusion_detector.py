
from app.vision.zone_detector import ZoneDetector
from app.vision.intrusion_detector import IntrusionDetector

# Create restricted zone
zone = ZoneDetector()

zone.add_zone(
    "Restricted Area",
    [
        (100, 100),
        (400, 100),
        (400, 300),
        (100, 300)
    ]
)

# Create intrusion engine
intrusion = IntrusionDetector()

# Object enters restricted zone at frame 30
entry_events = intrusion.process_detection(
    track_id=1,
    class_name="person",
    center=(200, 200),
    zone_detector=zone,
    frame_number=30,
    fps=30
)

print("Entry:", entry_events)

# Object stays inside at frame 90
intrusion.process_detection(
    track_id=1,
    class_name="person",
    center=(250, 200),
    zone_detector=zone,
    frame_number=90,
    fps=30
)

# Object exits at frame 150
exit_events = intrusion.process_detection(
    track_id=1,
    class_name="person",
    center=(500, 500),
    zone_detector=zone,
    frame_number=150,
    fps=30
)

print("Exit:", exit_events)

print("Total events:", len(intrusion.get_events()))

assert len(entry_events) == 1
assert entry_events[0]["event_type"] == "ENTER"

assert len(exit_events) == 1
assert exit_events[0]["event_type"] == "EXIT"

assert exit_events[0]["dwell_time_seconds"] == 4.0

print("Intrusion detection test passed!")
