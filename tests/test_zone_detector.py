
from app.vision.zone_detector import ZoneDetector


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

# Object inside the zone
inside = zone.check_object((200, 200))

# Object outside the zone
outside = zone.check_object((500, 500))

print("Inside:", inside)
print("Outside:", outside)

assert "Restricted Area" in inside
assert outside == []

print("Zone detection test passed!")
