


def haversine(first, second):
    lat1, lon1 = first.deg2rad().unbind(dim=-1)
    lat2, lon2 = second.deg2rad().unbind(dim=-1)
    a = ((lat2 - lat1) / 2).sin().square()
    a = a + lat1.cos() * lat2.cos() * ((lon2 - lon1) / 2).sin().square()
    return 2 * 6371.0 * a.clamp(0, 1).sqrt().asin()
