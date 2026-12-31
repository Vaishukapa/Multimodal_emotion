"""Assign detections to a fixed set of temporary participant labels."""

Box = tuple[int, int, int, int]


def center_distance(first: Box, second: Box) -> float:
    x, y, width, height = first
    other_x, other_y, other_width, other_height = second
    dx = (x + width / 2) - (other_x + other_width / 2)
    dy = (y + height / 2) - (other_y + other_height / 2)
    return dx * dx + dy * dy


class FaceTracks:
    def __init__(self, participant_count: int):
        self.participant_count = participant_count
        self.last_seen: dict[int, Box] = {}

    def update(self, boxes: list[Box]) -> list[int | None]:
        assignments = [None] * len(boxes)
        available_people = set(range(1, self.participant_count + 1))
        available_boxes = set(range(len(boxes)))

        # Keep the last position through missed detections. Minimize total
        # movement across the whole group so one close pair cannot force a swap.
        plans = {0: (0.0, ())}
        for index, box in enumerate(boxes):
            next_plans = plans.copy()
            distances = {
                person: center_distance(box, previous)
                for person, previous in self.last_seen.items()
            }
            for mask, (cost, pairs) in plans.items():
                for person, distance in distances.items():
                    bit = 1 << (person - 1)
                    if mask & bit:
                        continue
                    updated = mask | bit
                    total = cost + distance
                    if updated not in next_plans or total < next_plans[updated][0]:
                        next_plans[updated] = (total, (*pairs, (person, index)))
            plans = next_plans
        _, pairs = min(plans.values(), key=lambda plan: (-len(plan[1]), plan[0]))
        for person, index in pairs:
            assignments[index] = person
            available_people.remove(person)
            available_boxes.remove(index)

        # Fill unused slots with the largest detections, ordered left to right.
        largest = sorted(available_boxes, key=lambda i: (-boxes[i][2] * boxes[i][3], i))
        selected = sorted(largest[:len(available_people)], key=lambda i: boxes[i][0])
        for person, index in zip(sorted(available_people), selected):
            assignments[index] = person

        for person, box in zip(assignments, boxes, strict=True):
            if person is not None:
                self.last_seen[person] = box
        return assignments
