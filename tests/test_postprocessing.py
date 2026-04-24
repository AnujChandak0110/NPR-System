from datetime import datetime, timedelta

from src.postprocessing.dedup import PlateEvent, remove_near_duplicates


def test_remove_near_duplicates_merges_similar_plates():
    now = datetime.utcnow()
    events = [
        PlateEvent(plate="MH12AB1234", timestamp=now, zone="A"),
        PlateEvent(plate="MH12AB1235", timestamp=now + timedelta(seconds=5), zone="A"),
        PlateEvent(plate="DL01CD2222", timestamp=now + timedelta(seconds=30), zone="B"),
    ]

    out = remove_near_duplicates(events, seconds=20, max_edit_distance=1)
    assert len(out) == 2
