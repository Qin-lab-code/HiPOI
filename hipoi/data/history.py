from collections import Counter, defaultdict
import csv
from datetime import datetime
import math

import torch


class CandidateHistory:
    feature_count = 4

    def __init__(self, train_csv, poi_ids, sessions):
        poi_index = {poi: index for index, poi in enumerate(poi_ids)}
        self.num_pois = len(poi_ids)
        self.features = {}
        trajectories = defaultdict(list)
        with train_csv.open(encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                trajectory_id = row["traj_id"]
                user_id = row.get("user_id", trajectory_id.split("_")[0])
                trajectories[trajectory_id].append(
                    (datetime.fromisoformat(row["local_time"]), user_id, poi_index.get(row["POI_id"]))
                )

        events = []
        for visits in trajectories.values():
            visits.sort(key=lambda visit: visit[0])
            previous_poi, previous_user = None, None
            for stamp, user, poi in visits:
                if poi is not None:
                    origin = previous_poi if user == previous_user else None
                    events.append((stamp, user, poi, origin))
                previous_poi, previous_user = poi, user
        events.sort(key=lambda event: event[0])

        user_visits = defaultdict(Counter)
        user_daypart = defaultdict(Counter)
        user_moves = defaultdict(Counter)
        global_moves = defaultdict(Counter)
        cursor = 0
        for session in sorted(sessions, key=lambda sample: sample.observed_start):
            while cursor < len(events) and events[cursor][0] < session.observed_start:
                timestamp, user, poi, origin = events[cursor]
                user_visits[user][poi] += 1
                user_daypart[user, timestamp.hour // 6][poi] += 1
                if origin is not None:
                    user_moves[user, origin][poi] += 1
                    global_moves[origin][poi] += 1
                cursor += 1

            user, last_poi = session.user_id, session.pois[-1]
            daypart = session.observed_end.hour // 6
            counters = (user_visits[user], user_daypart[user, daypart],
                        user_moves[user, last_poi], global_moves[last_poi])
            index, values = [], []
            for channel, counts in enumerate(counters):
                for poi, count in counts.items():
                    index.append(poi * self.feature_count + channel)
                    values.append(math.log1p(count))
            self.features[self.key(session)] = (
                torch.tensor(index, dtype=torch.long), torch.tensor(values, dtype=torch.float32)
            )

    @staticmethod
    def key(session):
        return session.user_id, session.trajectory_id, session.observed_start

    def batch(self, sessions, device):
        stride = self.num_pois * self.feature_count
        rows = [self.features[self.key(session)] for session in sessions]
        indices = torch.cat([indices + row * stride for row, (indices, _) in enumerate(rows)])
        values = torch.cat([values for _, values in rows])
        packed = torch.zeros(len(rows) * stride)
        packed.index_copy_(0, indices, values)
        return packed.view(len(rows), self.num_pois, self.feature_count).to(device)
