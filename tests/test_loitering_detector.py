
from app.vision.loitering_detector import LoiteringDetector


def test_loitering_detection():

    detector = LoiteringDetector(
        threshold_seconds=30
    )

    print("\nLOITERING DETECTION TEST")
    print("=" * 45)

    # Person enters restricted zone at 0 seconds
    event = detector.update(
        track_id=1,
        class_name="person",
        zone_name="Restricted Area",
        is_inside=True,
        timestamp_seconds=0
    )

    assert event is None

    print("0 seconds: Object entered zone")

    # Person remains inside for 15 seconds
    event = detector.update(
        track_id=1,
        class_name="person",
        zone_name="Restricted Area",
        is_inside=True,
        timestamp_seconds=15
    )

    assert event is None

    print("15 seconds: No loitering alert")

    # Person reaches 30 seconds
    event = detector.update(
        track_id=1,
        class_name="person",
        zone_name="Restricted Area",
        is_inside=True,
        timestamp_seconds=30
    )

    assert event is not None
    assert event["event_type"] == "LOITERING"

    print("30 seconds: LOITERING ALERT GENERATED")

    print("\nAlert Details:")
    print(event)

    # Ensure duplicate alerts are not generated
    event = detector.update(
        track_id=1,
        class_name="person",
        zone_name="Restricted Area",
        is_inside=True,
        timestamp_seconds=45
    )

    assert event is None

    print("\n45 seconds: No duplicate alert")

    # Person exits zone
    detector.update(
        track_id=1,
        class_name="person",
        zone_name="Restricted Area",
        is_inside=False,
        timestamp_seconds=50
    )

    print("50 seconds: Object exited zone")

    # Verify statistics
    statistics = detector.get_statistics()

    print("\nStatistics:")
    print(statistics)

    assert statistics["total_loitering_events"] == 1
    assert statistics["active_objects"] == 0

    print("\nLOITERING DETECTION TEST PASSED!")


if __name__ == "__main__":
    test_loitering_detection()
