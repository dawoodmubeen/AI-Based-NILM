"""Conservative exact-label registry. Review the inventory before approving mappings."""
import re

# Unknown labels remain excluded. Mixed/circuit labels are never aliased to appliances.
LABELS = {
    'ac': ('ac_unlocalized_channel', 'dedicated'),
    'refrigerator': ('refrigerator', 'dedicated'),
    'ref': ('refrigerator', 'dedicated'),
    'fridge': ('refrigerator', 'dedicated'),
    'ups': ('ups', 'circuit'),
    'wp': ('water_pump', 'dedicated'),
    'water_pump': ('water_pump', 'dedicated'),
    'kitchen': ('kitchen_circuit', 'circuit'),
    'freezer': ('freezer', 'dedicated'),
    'wd': ('washing_machine', 'ambiguous'),
    'ref_wm': ('ref_wm_combined', 'combined'),
    'ac_ups': ('ac_ups_combined', 'combined'),
    'br': ('bedroom_circuit', 'circuit'),
    'lr': ('living_room_circuit', 'circuit'),
    'servant': ('servant_circuit', 'circuit'),
    'laundary': ('laundry_circuit', 'circuit'),
    'non_ups_load': ('non_ups_circuit', 'circuit'),
}


def classify(column):
    name = re.sub(r'_kw$', '', column.strip(), flags=re.I).lower()
    if name == 'usage':
        return 'aggregate', 'aggregate'
    if name in LABELS:
        return LABELS[name]
    # Individual AC channels remain distinct: no unverified Total AC sums.
    if re.fullmatch(r'ac(?:_[a-z0-9]+)+', name) and 'ups' not in name:
        return name, 'dedicated'
    return name, 'ambiguous'
