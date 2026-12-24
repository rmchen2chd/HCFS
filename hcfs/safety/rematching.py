"""Resolve duplicate service choices while preserving the first claimant."""

def resolve_conflicts(agent_order, pending, now, actions, trace):
    """Keep the native first claimant and rematch only its duplicate claimants."""
    claimed = set()
    losers = []
    for vid in agent_order:
        choice = actions[vid]
        if choice['type'] != 'order':
            continue
        order_id = choice['order_id']
        if order_id in claimed:
            losers.append(vid)
        claimed.add(order_id)
    if not losers:
        return (0, {})
    candidates = {row['vehicle_id']: row['candidates'] for row in trace}
    released = {o['id']: o for o in pending if o['request_time'] <= now and o['id'] not in claimed}
    edges = {}
    for vid in losers:
        approved = [a for a in candidates[vid] if a['type'] == 'order' and a.get('_shield_status') == 'accepted' and (a['order_id'] in released)]
        approved.sort(key=lambda a: (released[a['order_id']]['pickup_deadline'], a['_slot_idx'], a['order_id']))
        edges[vid] = {a['order_id']: a for a in approved}
    owner = {}

    def assign(vid, visited):
        for oid in edges[vid]:
            if oid in visited:
                continue
            visited.add(oid)
            if oid not in owner or assign(owner[oid], visited):
                owner[oid] = vid
                return True
        return False
    for vid in losers:
        assign(vid, set())
    return (len(losers), {vid: edges[vid][oid] for (oid, vid) in owner.items()})
