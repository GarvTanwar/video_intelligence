import time
from collections import Counter, deque


class ActivityReasoner:
    def __init__(self, history_size=8, min_persist_frames=3):
        self.history_size = history_size
        self.min_persist_frames = min_persist_frames

        self.class_history = deque(maxlen=history_size)
        self.current_activity = "No clear activity"

        self.person_present_start = None
        self.no_person_start = None
        self.phone_detect_start = None
        self.session_start = time.time()

    def update(self, detected_classes):
        now = time.time()

        current_set = set(detected_classes)
        self.class_history.append(current_set)

        stable_objects = self.get_stable_objects()
        object_counts = self.get_object_counts()

        activity = self.infer_activity(stable_objects)
        alert, severity = self.generate_alert(stable_objects, now)
        presence_text = self.get_presence_text(now, stable_objects)
        session_duration = int(now - self.session_start)

        return {
            "activity": activity,
            "alert": alert,
            "severity": severity,
            "presence_text": presence_text,
            "stable_objects": stable_objects,
            "object_counts": object_counts,
            "session_duration": session_duration,
        }

    def get_stable_objects(self):
        counter = Counter()

        for frame_objects in self.class_history:
            for obj in frame_objects:
                counter[obj] += 1

        return {
            obj for obj, count in counter.items()
            if count >= self.min_persist_frames
        }

    def get_object_counts(self):
        if not self.class_history:
            return {}

        latest = self.class_history[-1]
        counts = Counter(latest)
        return dict(counts)

    def infer_activity(self, stable_objects):
        if "person" in stable_objects and "laptop" in stable_objects and "chair" in stable_objects:
            self.current_activity = "Person is likely sitting and working/studying"
        elif "person" in stable_objects and "laptop" in stable_objects:
            self.current_activity = "Person is working on laptop"
        elif "person" in stable_objects and "cell phone" in stable_objects:
            self.current_activity = "Person is using phone"
        elif "person" in stable_objects and "chair" in stable_objects:
            self.current_activity = "Person is likely sitting"
        elif "person" in stable_objects:
            self.current_activity = "Person present"
        else:
            self.current_activity = "No person detected"

        return self.current_activity

    def generate_alert(self, stable_objects, now):
        if "person" in stable_objects:
            if self.person_present_start is None:
                self.person_present_start = now
            self.no_person_start = None
        else:
            if self.no_person_start is None:
                self.no_person_start = now
            self.person_present_start = None

        if "cell phone" in stable_objects:
            if self.phone_detect_start is None:
                self.phone_detect_start = now
        else:
            self.phone_detect_start = None

        if self.phone_detect_start is not None:
            phone_duration = int(now - self.phone_detect_start)
            if phone_duration >= 5:
                return f"Phone usage detected for {phone_duration}s", "critical"
            if phone_duration >= 3:
                return f"Phone usage detected for {phone_duration}s", "warning"

        if self.no_person_start is not None:
            absent_for = int(now - self.no_person_start)
            if absent_for >= 8:
                return f"No person in frame for {absent_for}s", "critical"
            if absent_for >= 3:
                return f"No person in frame for {absent_for}s", "warning"

        return "Normal activity", "normal"

    def get_presence_text(self, now, stable_objects):
        if "person" in stable_objects:
            if self.person_present_start is None:
                self.person_present_start = now
            duration = int(now - self.person_present_start)
            return f"Person present for {duration}s"

        if self.no_person_start is not None:
            duration = int(now - self.no_person_start)
            return f"No person for {duration}s"

        return "Presence status not available"