"""Charging waiting-time accounting."""

class ChargingWaitTracker:

    def __init__(self, fleet_size, fine_slots):
        if int(fleet_size) <= 0 or int(fine_slots) <= 0:
            raise ValueError('fixed fleet size and fine-slot count must be positive')
        (self.N, self.K) = (int(fleet_size), int(fine_slots))
        self.slots = {}

    def begin_fine(self, sub, unadmitted):
        sub = int(sub)
        if not 0 <= sub < self.K or sub in self.slots:
            raise ValueError('invalid or repeated fine slot')
        self.slots[sub] = {'off': set(map(int, unadmitted)), 'stations': {}}

    def record_station(self, sub, station_id, arrived_queue, port_holders):
        row = self.slots[int(sub)]
        sid = int(station_id)
        if sid in row['stations']:
            raise ValueError('station sampled twice in one fine slot')
        queue = set(map(int, arrived_queue))
        ports = set(map(int, port_holders))
        if not ports <= queue:
            raise ValueError('port holder outside admitted queue')
        row['stations'][sid] = (queue, ports)

    def mark_empty_terminal(self):
        for sub in range(self.K):
            self.begin_fine(sub, [])

    def summary(self):
        if set(self.slots) != set(range(self.K)):
            raise ValueError('incomplete fine-slot accounting, not a zero waiting cost')
        admitted = unadmitted = 0
        for row in self.slots.values():
            q = set()
            p = set()
            for (queue, ports) in row['stations'].values():
                q |= queue
                p |= ports
            if q & row['off']:
                raise ValueError('admitted and unadmitted waiting identities overlap')
            a = q - p
            b = row['off']
            if len(a | b) > self.N:
                raise ValueError('waiting population exceeds fixed fleet size')
            admitted += len(a)
            unadmitted += len(b)
        den = self.K * self.N
        return {'admitted': admitted / den, 'unadmitted': unadmitted / den, 'total': (admitted + unadmitted) / den, 'admitted_vehicle_slots': admitted, 'unadmitted_vehicle_slots': unadmitted, 'denominator_vehicle_slots': den}
