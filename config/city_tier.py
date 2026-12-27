"""City tier configuration and resolution helpers.

Categorizes Indian cities into Tier 1, Tier 2, and Tier 3 based on urbanization,
cost of living, and healthcare infrastructure density.
"""

from typing import Tuple, Dict, Set

# Tier 1 Metros
tier_1_cities = [
    "Mumbai", "Delhi", "Bangalore", "Chennai", "Kolkata", "Hyderabad", "Pune"
]

# Tier 2 Major Urban Centers
tier_2_cities = [
    "Jaipur", "Chandigarh", "Indore", "Lucknow", "Patna", "Ranchi", "Visakhapatnam", "Coimbatore",
    "Bhopal", "Nagpur", "Vadodara", "Surat", "Rajkot", "Jodhpur", "Raipur", "Amritsar", "Varanasi",
    "Agra", "Dehradun", "Mysore", "Jabalpur", "Guwahati", "Thiruvananthapuram", "Ludhiana", "Nashik",
    "Allahabad", "Udaipur", "Aurangabad", "Hubli", "Belgaum", "Salem", "Vijayawada", "Tiruchirappalli",
    "Bhavnagar", "Gwalior", "Dhanbad", "Bareilly", "Aligarh", "Gaya", "Kozhikode", "Warangal",
    "Kolhapur", "Bilaspur", "Jalandhar", "Noida", "Guntur", "Asansol", "Siliguri", "Kochi", "Gurugram",
    "Faridabad", "Ghaziabad"
]

# Common aliases and vernacular variations mapped to canonical representations
CITY_ALIASES: Dict[str, str] = {
    "bengaluru": "Bangalore",
    "bangalore": "Bangalore",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "calcutta": "Kolkata",
    "kolkata": "Kolkata",
    "madras": "Chennai",
    "chennai": "Chennai",
    "new delhi": "Delhi",
    "delhi ncr": "Delhi",
    "delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "pune": "Pune",
    "gurgaon": "Gurugram",
    "gurugram": "Gurugram",
    "noida": "Noida",
    "prayagraj": "Allahabad",
    "allahabad": "Allahabad",
    "varanasi": "Varanasi",
    "banaras": "Varanasi",
    "kashi": "Varanasi",
    "trivandrum": "Thiruvananthapuram",
    "thiruvananthapuram": "Thiruvananthapuram",
    "baroda": "Vadodara",
    "vadodara": "Vadodara",
    "mysuru": "Mysore",
    "mysore": "Mysore",
    "cochin": "Kochi",
    "kochi": "Kochi",
    "visakhapatnam": "Visakhapatnam",
    "vizag": "Visakhapatnam",
}

# Pre-computed lowercase sets for O(1) lookups
TIER_1_SET: Set[str] = {c.lower() for c in tier_1_cities}
TIER_2_SET: Set[str] = {c.lower() for c in tier_2_cities}


def resolve_city_name(raw_city: str) -> str:
    """Normalize raw user city string with alias resolution."""
    cleaned = raw_city.strip()
    if not cleaned:
        return "Unknown"
    lower_cleaned = cleaned.lower()
    if lower_cleaned in CITY_ALIASES:
        return CITY_ALIASES[lower_cleaned]
    return cleaned.title()


def get_city_tier(city: str) -> Tuple[int, str]:
    """Resolves city to its tier (1, 2, or 3) and returns canonical name.

    Returns:
        Tuple[int, str]: (tier_number, canonical_city_name)
    """
    canonical_name = resolve_city_name(city)
    lookup_key = canonical_name.lower()

    if lookup_key in TIER_1_SET:
        return 1, canonical_name
    if lookup_key in TIER_2_SET:
        return 2, canonical_name
    return 3, canonical_name
