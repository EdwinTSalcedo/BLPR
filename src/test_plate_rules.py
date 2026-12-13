import unittest
from types import SimpleNamespace

import numpy as np

from blpr_pipeline import ordered_plate_characters, vehicle_and_plate_boxes


def box(class_id, coords):
    return SimpleNamespace(cls=np.array([class_id]), xyxy=np.array([coords]))


def character(label, x, y):
    return {"char": label, "cx": x, "cy": y, "h": 10}


class PlateRulesTest(unittest.TestCase):
    def test_plates_are_independent_of_vehicle_detections(self):
        names = {0: "car", 1: "plate"}
        plates = [box(1, coords) for coords in (
            [20, 20, 40, 30], [90, 20, 110, 30], [120, 20, 140, 30]
        )]
        for vehicles in ([], [box(0, [0, 0, 100, 100])]):
            with self.subTest(vehicle_count=len(vehicles)):
                result = SimpleNamespace(boxes=plates + vehicles)
                detected_vehicles, detected_plates = vehicle_and_plate_boxes(result, names)
                self.assertEqual(len(detected_vehicles), len(vehicles))
                self.assertEqual(detected_plates, plates)

    def test_plate_box_must_have_positive_area(self):
        result = SimpleNamespace(boxes=[box(1, [50, 20, 50, 30])])
        self.assertEqual(vehicle_and_plate_boxes(result, {1: "plate"})[1], [])

    def test_department_letter_and_serial_letter_are_distinct(self):
        serial = [character(c, x * 15, 35) for x, c in enumerate("1234ABL")]
        marker = character("L", 90, 10)
        ordered = ordered_plate_characters([marker, *reversed(serial)])
        self.assertEqual(ordered, serial)

    def test_preserves_upper_left_letter_and_multicharacter_top_line(self):
        bottom = [character("1", 10, 35), character("2", 30, 35)]
        for top in ([character("L", 5, 10)],
                    [character("B", 10, 10), character("L", 40, 10)]):
            with self.subTest(top=top):
                self.assertEqual(ordered_plate_characters(bottom + top), top + bottom)
