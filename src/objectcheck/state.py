from dataclasses import dataclass


@dataclass
class State:
    confirmed: str = "UNCHANGED"
    pending: str = ""
    count: int = 0

    def observe(self, observation, confirmation, missing):
        """Return display state and transition, if any. Unknowns interrupt streaks."""
        if observation in {"UNCERTAIN", "OCCLUDED", "CAMERA_CHANGED"}:
            self.pending, self.count = "", 0
            return observation, None
        if observation == self.confirmed:
            self.pending, self.count = "", 0
            return observation, None
        if observation != self.pending:
            self.pending, self.count = observation, 1
        else:
            self.count += 1
        required = missing if observation == "MISSING" else confirmation
        if self.count < required:
            return "UNCERTAIN", None
        previous = self.confirmed
        self.confirmed = observation
        self.pending, self.count = "", 0
        event = "REAPPEARED" if previous == "MISSING" and observation != "MISSING" else observation
        return observation, event
